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
        gemma_id: str = "google/gemma-3-4b-pt",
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
        self.speech_end = nn.Parameter(torch.zeros(1, 1, d_gemma))
        nn.init.normal_(self.speech_end, std=0.02)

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

    def forward(
        self,
        input_features: torch.Tensor,
        target_ids: torch.Tensor,
        target_mask: torch.Tensor,
        labels: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Training forward pass.

        input_features : (B, n_mels, T_mel) from Whisper feature extractor
        target_ids     : (B, T_tgt) Gemma token IDs for the target text response
        target_mask    : (B, T_tgt) 1 for real tokens
        labels         : (B, T_tgt) same as target_ids but with -100 at pad positions

        Returns dict with 'loss' and 'logits'.
        """
        B = input_features.size(0)
        device = input_features.device

        # 1. Speech encoding side
        soft = self.encode_speech(input_features=input_features)
        speech_end = self.speech_end.expand(B, -1, -1)
        speech_prefix = torch.cat([soft, speech_end], dim=1)  # (B, Q+1, D)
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
    ) -> torch.Tensor:
        """Inference. Speech in, text token IDs out."""
        B = input_features.size(0)
        device = input_features.device

        soft = self.encode_speech(input_features=input_features)
        speech_end = self.speech_end.expand(B, -1, -1)
        speech_prefix = torch.cat([soft, speech_end], dim=1)

        out_ids = self.llm.model.generate(
            inputs_embeds=speech_prefix,
            attention_mask=torch.ones(B, speech_prefix.size(1), device=device),
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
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
