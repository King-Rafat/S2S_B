"""
Top level Bangla Speech to Speech model.

This stitches together:
    audio in -> WhisperAudioEncoder -> QFormerBridge -> Gemma -it chat envelope
             -> GemmaBackbone -> OutputProjector -> HeadlessVITS -> audio out

The audio soft tokens are wrapped in the SAME chat-template envelope that
SpeechLM trains with:
    <bos><start_of_turn>user\\n [AUDIO] [INSTRUCTION] <end_of_turn>\\n<start_of_turn>model\\n
so the Q-Former and LoRA weights see, at deployment, the exact input format
they learned on. The optional instruction tells the model what to do with the
audio, e.g. "Transcribe the audio." vs "Answer the question in the audio."

Two modes:
    - forward_train(audio, gt_spec, gt_lengths, instruction=None, ...):
        full pass for training. Returns the dict needed for VITS losses.
    - generate(audio, instruction=None, ...):
        inference. audio in, audio out.
"""
from typing import Optional
import torch
import torch.nn as nn

from .audio_encoder import WhisperAudioEncoder
from .qformer import QFormerBridge
from .gemma_backbone import GemmaBackbone
from .output_projector import OutputProjector
from .headless_vits import HeadlessVITS


class BanglaS2SModel(nn.Module):
    def __init__(self, cfg):
        """
        cfg: an S2SConfig instance from config.py
        """
        super().__init__()
        self.cfg = cfg

        # 1) Audio encoder (frozen Whisper)
        self.audio_encoder = WhisperAudioEncoder(
            model_id=cfg.audio_encoder.model_id,
            freeze=cfg.audio_encoder.freeze,
            sample_rate=cfg.audio_encoder.sample_rate,
        )

        # 2) Q-Former bridge
        self.qformer = QFormerBridge(
            num_queries=cfg.qformer.num_queries,
            hidden_size=cfg.qformer.hidden_size,
            num_layers=cfg.qformer.num_layers,
            num_heads=cfg.qformer.num_heads,
            intermediate_size=cfg.qformer.intermediate_size,
            audio_feature_dim=cfg.qformer.audio_feature_dim,
            output_dim=cfg.qformer.output_dim,
            dropout=cfg.qformer.dropout,
        )

        # 3) Gemma backbone with LoRA
        self.gemma = GemmaBackbone(
            model_id=cfg.gemma.model_id,
            load_in_4bit=cfg.gemma.load_in_4bit,
            use_lora=cfg.gemma.use_lora,
            lora_r=cfg.gemma.lora_r,
            lora_alpha=cfg.gemma.lora_alpha,
            lora_dropout=cfg.gemma.lora_dropout,
            lora_target_modules=cfg.gemma.lora_target_modules,
            freeze_base=cfg.gemma.freeze_base,
        )

        # 4) Output projector
        self.projector = OutputProjector(
            input_dim=cfg.projector.input_dim,
            hidden_dim=cfg.projector.hidden_dim,
            vits_text_dim=cfg.projector.vits_text_dim,
            num_layers=cfg.projector.num_layers,
            dropout=cfg.projector.dropout,
        )

        # 5) Headless VITS
        self.vits = HeadlessVITS(
            inter_channels=cfg.vits.inter_channels,
            hidden_channels=cfg.vits.hidden_channels,
            filter_channels=cfg.vits.filter_channels,
            n_heads=cfg.vits.n_heads,
            n_layers=cfg.vits.n_layers,
            kernel_size=cfg.vits.kernel_size,
            p_dropout=cfg.vits.p_dropout,
            resblock=cfg.vits.resblock,
            resblock_kernel_sizes=cfg.vits.resblock_kernel_sizes,
            resblock_dilation_sizes=cfg.vits.resblock_dilation_sizes,
            upsample_rates=cfg.vits.upsample_rates,
            upsample_initial_channel=cfg.vits.upsample_initial_channel,
            upsample_kernel_sizes=cfg.vits.upsample_kernel_sizes,
            n_speakers=cfg.vits.n_speakers,
            gin_channels=cfg.vits.gin_channels,
            use_sdp=cfg.vits.use_sdp,
        )
        if cfg.vits.pretrained_checkpoint:
            info = self.vits.load_pretrained(cfg.vits.pretrained_checkpoint)
            print(f"VITS warm start: missing={len(info['missing'])} unexpected={len(info['unexpected'])}")

        # Chat-template markers for the Gemma -it checkpoint. SpeechLM trains the
        # Q-Former and LoRA inside this exact envelope, so the deployed model has
        # to reproduce it byte for byte. add_special_tokens=True puts the single
        # <bos> at the very front; the suffix uses False so no stray <bos> lands
        # in the middle of the sequence. persistent=False keeps these constants
        # out of the saved state_dict.
        tok = self.gemma.tokenizer
        self.register_buffer(
            "prefix_ids",
            tok("<start_of_turn>user\n",
                return_tensors="pt", add_special_tokens=True).input_ids,
            persistent=False,
        )
        self.register_buffer(
            "suffix_ids",
            tok("<end_of_turn>\n<start_of_turn>model\n",
                return_tensors="pt", add_special_tokens=False).input_ids,
            persistent=False,
        )

        # Learned <audio_start> / <audio_end> markers that bracket the audio soft
        # tokens, matching SpeechLM. They are trained inside SpeechLM and load
        # into this model by name, so the deployed model brackets audio the same
        # way the trained weights expect.
        d_gemma = self.gemma.hidden_size
        self.audio_start = nn.Parameter(torch.zeros(1, 1, d_gemma))
        self.audio_end = nn.Parameter(torch.zeros(1, 1, d_gemma))
        nn.init.normal_(self.audio_start, std=0.02)
        nn.init.normal_(self.audio_end, std=0.02)

    def _build_inputs_embeds(
        self,
        audio: torch.Tensor,
        instruction: Optional[str] = None,
    ):
        """Build the sequence Gemma reads, wrapped in the Gemma -it chat envelope:

            <bos><start_of_turn>user\\n <audio_start> [AUDIO] <audio_end> [INSTRUCTION] <end_of_turn>\\n<start_of_turn>model\\n

        This is the exact envelope SpeechLM trains with, so the Q-Former, LoRA,
        and the <audio_start>/<audio_end> markers see the same input format at
        deployment that they learned on.

        returns: (inputs_embeds, attention_mask, audio_block_end) where
                 audio_block_end is the sequence index just past the
                 <audio_end> marker.
        """
        # Audio side: Whisper encoder then Q-Former bridge.
        with torch.set_grad_enabled(not self.cfg.audio_encoder.freeze):
            audio_features = self.audio_encoder(audio=audio)        # (B, T_a, D_a)
        soft_tokens = self.qformer(audio_features)                  # (B, Q, D_g)
        B = soft_tokens.size(0)
        device = soft_tokens.device

        # Chat-template markers, embedded with Gemma's input embedding table.
        emb = self.gemma.get_input_embeddings()
        prefix = emb(self.prefix_ids.to(device)).expand(B, -1, -1)  # (B, P, D_g)
        suffix = emb(self.suffix_ids.to(device)).expand(B, -1, -1)  # (B, S, D_g)
        # Everything handed to torch.cat must share one dtype. The embedding
        # table sets it; the Q-Former output and the fp32 marker parameters are
        # cast to match.
        cat_dtype = prefix.dtype
        soft_tokens = soft_tokens.to(cat_dtype)                     # (B, Q, D_g)
        a_start = self.audio_start.expand(B, -1, -1).to(cat_dtype)  # (B, 1, D_g)
        a_end = self.audio_end.expand(B, -1, -1).to(cat_dtype)      # (B, 1, D_g)

        parts = [prefix, a_start, soft_tokens, a_end]               # user marker, bracketed audio
        if instruction:
            # add_special_tokens=False so no stray <bos> lands mid-sequence; the
            # leading newline keeps the instruction apart from the audio tokens.
            instr_ids = self.gemma.tokenizer(
                "\n" + instruction,
                return_tensors="pt", add_special_tokens=False,
            ).input_ids.to(device)
            parts.append(emb(instr_ids).expand(B, -1, -1))          # (B, I, D_g)
        parts.append(suffix)
        inputs_embeds = torch.cat(parts, dim=1)                     # (B, P+2+Q+I+S, D_g)

        # Index just past the audio block, i.e. past the <audio_end> marker:
        # prefix length + <audio_start> + Q soft tokens + <audio_end>.
        audio_block_end = prefix.size(1) + 1 + soft_tokens.size(1) + 1

        attention_mask = torch.ones(
            inputs_embeds.size(0), inputs_embeds.size(1),
            device=inputs_embeds.device, dtype=torch.long,
        )
        return inputs_embeds, attention_mask, audio_block_end

    def forward_train(
        self,
        audio: torch.Tensor,                # (B, T_audio_in) input speech
        gt_spec: torch.Tensor,              # (B, n_fft//2+1, T_spec) ground truth spectrogram
        gt_spec_lengths: torch.Tensor,      # (B,)
        instruction: Optional[str] = None,
        speaker_ids: Optional[torch.Tensor] = None,
    ):
        inputs_embeds, attn_mask, audio_block_end = self._build_inputs_embeds(
            audio, instruction=instruction
        )
        gemma_hidden = self.gemma(inputs_embeds=inputs_embeds, attention_mask=attn_mask)

        # The 'response region' for VITS conditioning is everything after the
        # audio block. With no instruction we fall back to all positions.
        # NOTE: this conditions VITS on the hidden states of the prompt tokens,
        # not on a generated answer. It is a pre-existing design choice worth
        # revisiting; syncing the chat envelope did not change it.
        if instruction:
            response_hidden = gemma_hidden[:, audio_block_end:, :]
        else:
            response_hidden = gemma_hidden

        x, m_p, logs_p, x_mask = self.projector(response_hidden)

        out = self.vits.forward_train(
            x=x, m_p=m_p, logs_p=logs_p, x_mask=x_mask,
            spec=gt_spec, spec_lengths=gt_spec_lengths,
            speaker_ids=speaker_ids,
        )
        return out

    @torch.no_grad()
    def generate(
        self,
        audio: torch.Tensor,
        instruction: Optional[str] = None,
        speaker_ids: Optional[torch.Tensor] = None,
        noise_scale: float = 0.667,
        length_scale: float = 1.0,
    ) -> torch.Tensor:
        """audio in, audio out. returns (B, 1, T_audio_out)"""
        inputs_embeds, attn_mask, audio_block_end = self._build_inputs_embeds(
            audio, instruction=instruction
        )
        gemma_hidden = self.gemma(inputs_embeds=inputs_embeds, attention_mask=attn_mask)

        if instruction:
            response_hidden = gemma_hidden[:, audio_block_end:, :]
        else:
            response_hidden = gemma_hidden

        x, m_p, logs_p, x_mask = self.projector(response_hidden)
        wav = self.vits.infer(
            x=x, m_p=m_p, logs_p=logs_p, x_mask=x_mask,
            speaker_ids=speaker_ids,
            noise_scale=noise_scale,
            length_scale=length_scale,
        )
        return wav

    def trainable_param_summary(self) -> dict:
        return {
            "audio_encoder": self.audio_encoder.num_trainable_params(),
            "qformer": self.qformer.num_trainable_params(),
            "gemma": self.gemma.num_trainable_params(),
            "projector": self.projector.num_trainable_params(),
            "vits": self.vits.num_trainable_params(),
            "total": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }
