"""
SpeechLM: the trainable wrapper that glues Whisper + Q-Former + Gemma into a
single forward pass for training and inference.

This is the *understanding* half of the system: speech in, text out.
The TTS / VITS half is separate and trained later.

Forward path:
    audio (raw waveform OR pre-extracted fbanks)
        -> WhisperAudioEncoder (frozen)
        -> audio features (B, T_audio_frames, D_audio)
        -> QFormerBridge (trainable)
        -> soft tokens (B, Q, D_gemma)
        -> concatenated with target text token embeddings (during training)
        -> Gemma (frozen base + LoRA)
        -> logits over Gemma vocab
        -> next-token cross entropy on target text positions only
"""
from typing import Optional, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.audio_encoder import WhisperAudioEncoder
from model.qformer import QFormerBridge
from model.gemma_backbone import GemmaBackbone


class SpeechLM(nn.Module):
    """Speech-aware Gemma. Trainable parts: Q-Former + Gemma LoRA."""

    def __init__(
        self,
        whisper_id: str = "openai/whisper-medium",
        gemma_id: str = "google/gemma-3-4b-it",
        num_queries: int = 64,
        qformer_hidden_size: int = 768,
        qformer_layers: int = 4,
        qformer_heads: int = 12,
        load_gemma_in_4bit: bool = True,
        lora_r: int = 16,
        lora_alpha: int = 32,
        freeze_audio_encoder: bool = True,
        freeze_gemma_base: bool = True,
        use_lora: bool = True,
        use_chat_template: bool = True,
    ):
        super().__init__()

        # 1. Audio encoder (ears)
        self.audio_encoder = WhisperAudioEncoder(
            model_id=whisper_id,
            freeze=freeze_audio_encoder,
        )

        # 2. Gemma backbone (brain). Load first so we can read its hidden_size.
        self.llm = GemmaBackbone(
            model_id=gemma_id,
            load_in_4bit=load_gemma_in_4bit,
            use_lora=use_lora,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            freeze_base=freeze_gemma_base,
        )
        d_gemma = self.llm.hidden_size

        # 3. Q-Former (bridge). Output dim must match Gemma hidden size.
        self.qformer = QFormerBridge(
            num_queries=num_queries,
            hidden_size=qformer_hidden_size,
            num_layers=qformer_layers,
            num_heads=qformer_heads,
            audio_feature_dim=self.audio_encoder.hidden_size,
            output_dim=d_gemma,
        )

        # Special "speech end" token learned alongside the Q-Former. Lets the model
        # know where the speech prefix ends and the text response begins.
        # Only used on the -pt fallback path (use_chat_template=False). With the
        # -it chat template the real <end_of_turn> marker does this job instead.
        self.speech_end = nn.Parameter(torch.zeros(1, 1, d_gemma))
        nn.init.normal_(self.speech_end, std=0.02)

        # Learned <audio_start> / <audio_end> markers that bracket the audio soft
        # tokens. They give the model a crisp, learnable boundary: everything
        # between them is speech, everything after <audio_end> is human-language
        # text (the instruction). Same idea as speech_end, just a matched pair.
        self.audio_start = nn.Parameter(torch.zeros(1, 1, d_gemma))
        self.audio_end = nn.Parameter(torch.zeros(1, 1, d_gemma))
        nn.init.normal_(self.audio_start, std=0.02)
        nn.init.normal_(self.audio_end, std=0.02)

        # Chat template setup for the Gemma -it (instruction-tuned) checkpoint.
        # The -it model was trained to always see this envelope, so we wrap the
        # audio soft tokens in it. The markers are ordinary tokens; we store
        # their IDs here and turn them into embeddings at forward time.
        self.use_chat_template = use_chat_template
        if use_chat_template:
            # add_special_tokens=True puts <bos> at the very front of the sequence.
            self.register_buffer(
                "prefix_ids",
                self.tokenizer(
                    "<start_of_turn>user\n",
                    return_tensors="pt", add_special_tokens=True,
                ).input_ids,
                persistent=False,
            )
            # add_special_tokens=False: do NOT add another <bos> in the middle.
            self.register_buffer(
                "suffix_ids",
                self.tokenizer(
                    "<end_of_turn>\n<start_of_turn>model\n",
                    return_tensors="pt", add_special_tokens=False,
                ).input_ids,
                persistent=False,
            )
            # The token the model emits to end its turn. Used as the stop token
            # during generation instead of the plain <eos>.
            self.end_of_turn_id = self.tokenizer.convert_tokens_to_ids("<end_of_turn>")

    @property
    def tokenizer(self):
        return self.llm.tokenizer

    def encode_speech(
        self,
        audio: Optional[torch.Tensor] = None,
        input_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run Whisper + Q-Former. Returns (B, Q, D_gemma) soft tokens."""
        audio_feats = self.audio_encoder(audio=audio, input_features=input_features)
        soft_tokens = self.qformer(audio_feats)
        return soft_tokens

    def _embed_instruction(self, instruction: str, B: int, device) -> torch.Tensor:
        """Turn an instruction string into Gemma input embeddings.

        add_special_tokens=False so no stray <bos> lands in the middle of the
        sequence. A leading newline keeps the instruction visually apart from
        the audio soft tokens that sit right before it.

        returns: (B, I, D_gemma)
        """
        instr_ids = self.tokenizer(
            "\n" + instruction,
            return_tensors="pt", add_special_tokens=False,
        ).input_ids.to(device)                                  # (1, I)
        emb = self.llm.get_input_embeddings()
        return emb(instr_ids).expand(B, -1, -1)                 # (B, I, D_gemma)

    def _build_speech_prefix(
        self, soft: torch.Tensor, instruction: Optional[str] = None,
    ) -> torch.Tensor:
        """Wrap the audio soft tokens into the sequence Gemma actually reads.

        With the Gemma -it chat template the sequence becomes:
            <bos><start_of_turn>user\\n <audio_start> [AUDIO] <audio_end> [INSTRUCTION] <end_of_turn>\\n<start_of_turn>model\\n
        so the instruction-tuned weights see the exact envelope they were
        trained on: the audio stands in for the user's typed message, the
        learned <audio_start>/<audio_end> markers bracket the speech, and the
        optional instruction tells the model what to do with it, e.g.
        "Transcribe the audio." vs "Answer the question in the audio."

        Without the template (the -pt fallback) it keeps the old layout, with
        the instruction (if any) between the bracketed audio and speech_end:
            <audio_start> [AUDIO] <audio_end> [INSTRUCTION] [speech_end]

        soft:        (B, Q, D_gemma) audio soft tokens from the Q-Former
        instruction: optional task prompt. When None the sequence carries audio
                     and markers only, so old callers still behave sensibly.
        returns:     (B, prefix_len, D_gemma)
        """
        B = soft.size(0)
        emb = self.llm.get_input_embeddings()
        # Embed the instruction once (if given). Same tensor on both paths below.
        instr = (
            self._embed_instruction(instruction, B, soft.device)
            if instruction else None
        )                                                       # (B, I, D_gemma) or None
        # Learned markers that bracket the audio block: <audio_start> soft <audio_end>.
        # They are stored as fp32 parameters for stable optimization, so cast them
        # to the audio tokens' dtype (bf16 under autocast) before concatenation;
        # every tensor handed to torch.cat must share one dtype.
        a_start = self.audio_start.expand(B, -1, -1).to(soft.device, soft.dtype)   # (B, 1, D_gemma)
        a_end = self.audio_end.expand(B, -1, -1).to(soft.device, soft.dtype)       # (B, 1, D_gemma)
        if self.use_chat_template:
            # The marker IDs are tiny constants; move them to the audio's device.
            prefix_ids = self.prefix_ids.to(soft.device)        # (1, P)
            suffix_ids = self.suffix_ids.to(soft.device)        # (1, S)
            prefix = emb(prefix_ids).expand(B, -1, -1)          # (B, P, D_gemma)
            suffix = emb(suffix_ids).expand(B, -1, -1)          # (B, S, D_gemma)
            parts = [prefix, a_start, soft, a_end]              # bracketed audio after the user marker
            if instr is not None:
                parts.append(instr)                            # instruction after the audio
            parts.append(suffix)
            return torch.cat(parts, dim=1)                      # (B, P+2+Q+I+S, D_gemma)
        speech_end = self.speech_end.expand(B, -1, -1).to(soft.dtype)  # (B, 1, D_gemma)
        parts = [a_start, soft, a_end]
        if instr is not None:
            parts.append(instr)
        parts.append(speech_end)
        return torch.cat(parts, dim=1)                          # (B, 2+Q+I+1, D_gemma)

    def forward(
        self,
        input_features: torch.Tensor,
        target_ids: torch.Tensor,
        target_mask: torch.Tensor,
        labels: torch.Tensor,
        instruction: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Training forward pass.

        input_features : (B, n_mels, T_mel) from Whisper feature extractor
        target_ids     : (B, T_tgt) Gemma token IDs for the target text response
        target_mask    : (B, T_tgt) 1 for real tokens
        labels         : (B, T_tgt) same as target_ids but with -100 at pad positions
        instruction    : optional text task prompt placed after the audio, e.g.
                         "Transcribe the audio." Train and inference must use the
                         same wording or the model will not learn to obey it.

        Returns dict with 'loss' and 'logits'.
        """
        B = input_features.size(0)
        device = input_features.device

        # 1. Speech encoding side. Wrap the audio soft tokens in the Gemma -it
        #    chat envelope so the instruction-tuned weights know how to behave.
        soft = self.encode_speech(input_features=input_features)  # (B, Q, D)
        speech_prefix = self._build_speech_prefix(
            soft, instruction=instruction,
        )                                                         # (B, prefix_len, D)
        prefix_len = speech_prefix.size(1)

        # 2. Embed target text tokens with Gemma's embedding layer
        text_embeds = self.llm.get_input_embeddings()(target_ids)  # (B, T_tgt, D)

        # 3. Concatenate speech prefix + text embeddings
        inputs_embeds = torch.cat([speech_prefix, text_embeds], dim=1)  # (B, Q+1+T_tgt, D)

        # 4. Build attention mask: all speech positions = 1, then text mask
        speech_attn = torch.ones(B, prefix_len, device=device, dtype=target_mask.dtype)
        attention_mask = torch.cat([speech_attn, target_mask], dim=1)

        # 5. Build labels with -100 over the speech prefix (no loss on those)
        prefix_labels = torch.full(
            (B, prefix_len), -100, device=device, dtype=labels.dtype,
        )
        full_labels = torch.cat([prefix_labels, labels], dim=1)

        # 6. Forward through Gemma with labels => CrossEntropy LM loss
        out = self.llm.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=full_labels,
            return_dict=True,
        )
        return {"loss": out.loss, "logits": out.logits}

    @torch.no_grad()
    def generate(
        self,
        input_features: torch.Tensor,
        max_new_tokens: int = 256,
        do_sample: bool = False,
        temperature: float = 0.7,
        top_p: float = 0.9,
        instruction: Optional[str] = None,
    ) -> torch.Tensor:
        """Inference. Speech in, text token IDs out.

        instruction: optional text task prompt (e.g. "Transcribe the audio.").
                     Use the same wording the model was trained with.
        """
        B = input_features.size(0)
        device = input_features.device

        soft = self.encode_speech(input_features=input_features)  # (B, Q, D)
        speech_prefix = self._build_speech_prefix(
            soft, instruction=instruction,
        )                                                         # (B, prefix_len, D)

        # With the chat template the model ends its turn with <end_of_turn>, so
        # we stop generation on that token rather than the plain <eos>.
        eos_id = self.end_of_turn_id if self.use_chat_template else self.tokenizer.eos_token_id

        out_ids = self.llm.model.generate(
            inputs_embeds=speech_prefix,
            attention_mask=torch.ones(B, speech_prefix.size(1), device=device),
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=eos_id,
        )
        return out_ids

    def trainable_parameters(self):
        """Yield only params we actually update. Used to build the optimizer."""
        for n, p in self.named_parameters():
            if p.requires_grad:
                yield n, p

    def report_trainable(self) -> Dict[str, int]:
        report = {}
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            top = n.split(".")[0]
            report[top] = report.get(top, 0) + p.numel()
        return report
