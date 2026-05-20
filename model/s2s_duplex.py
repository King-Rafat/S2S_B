"""
Top level Bangla Speech to Speech model.

This stitches together:
    audio in -> WhisperAudioEncoder -> QFormerBridge -> [+ optional text prompt embeds]
             -> GemmaBackbone -> OutputProjector -> HeadlessVITS -> audio out

Two modes:
    - forward_train(audio, gt_spec, gt_lengths, text_prompt=None, ...):
        full pass for training. Returns the dict needed for VITS losses.
    - generate(audio, text_prompt=None, ...):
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

    def _build_inputs_embeds(
        self,
        audio: torch.Tensor,
        text_prompt: Optional[str] = None,
    ):
        """Make the sequence Gemma will eat: [audio soft tokens] + [optional text]."""
        # Audio side
        with torch.set_grad_enabled(not self.cfg.audio_encoder.freeze):
            audio_features = self.audio_encoder(audio=audio)        # (B, T_a, D_a)
        soft_tokens = self.qformer(audio_features)                  # (B, Q, D_g)

        # Optional text prompt prepended/appended.
        if text_prompt is not None:
            text_embeds = self.gemma.embed_text(text_prompt, audio.device)
            text_embeds = text_embeds.expand(soft_tokens.size(0), -1, -1)
            inputs_embeds = torch.cat([soft_tokens, text_embeds], dim=1)
        else:
            inputs_embeds = soft_tokens

        attention_mask = torch.ones(
            inputs_embeds.size(0), inputs_embeds.size(1),
            device=inputs_embeds.device, dtype=torch.long,
        )
        return inputs_embeds, attention_mask, soft_tokens.size(1)

    def forward_train(
        self,
        audio: torch.Tensor,                # (B, T_audio_in) input speech
        gt_spec: torch.Tensor,              # (B, n_fft//2+1, T_spec) ground truth spectrogram
        gt_spec_lengths: torch.Tensor,      # (B,)
        text_prompt: Optional[str] = None,
        speaker_ids: Optional[torch.Tensor] = None,
    ):
        inputs_embeds, attn_mask, audio_token_count = self._build_inputs_embeds(
            audio, text_prompt=text_prompt
        )
        gemma_hidden = self.gemma(inputs_embeds=inputs_embeds, attention_mask=attn_mask)

        # The 'response region' for VITS conditioning is everything after the audio
        # tokens. If there is no text prompt, we use all positions.
        if text_prompt is not None:
            response_hidden = gemma_hidden[:, audio_token_count:, :]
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
        text_prompt: Optional[str] = None,
        speaker_ids: Optional[torch.Tensor] = None,
        noise_scale: float = 0.667,
        length_scale: float = 1.0,
    ) -> torch.Tensor:
        """audio in, audio out. returns (B, 1, T_audio_out)"""
        inputs_embeds, attn_mask, audio_token_count = self._build_inputs_embeds(
            audio, text_prompt=text_prompt
        )
        gemma_hidden = self.gemma(inputs_embeds=inputs_embeds, attention_mask=attn_mask)

        if text_prompt is not None:
            response_hidden = gemma_hidden[:, audio_token_count:, :]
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
