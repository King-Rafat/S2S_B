"""
Whisper audio encoder wrapper.

Whisper has two halves: an encoder that listens to audio and produces hidden states,
and a decoder that turns those hidden states into text. We only want the encoder.
The encoder is frozen by default. We treat it as a fancy ear.

Input:  raw audio waveform (B, T_audio) at 16 kHz
Output: encoder hidden states (B, T_frames, D_audio)
        T_frames is roughly audio_seconds * 50 for whisper-large-v3.
        D_audio is 768 (small), 1024 (medium), or 1280 (large-v3).
"""
from typing import Optional
import torch
import torch.nn as nn
from transformers import WhisperModel, WhisperFeatureExtractor


class WhisperAudioEncoder(nn.Module):
    def __init__(
        self,
        model_id: str = "openai/whisper-large-v3",
        freeze: bool = True,
        sample_rate: int = 16000,
    ):
        super().__init__()
        self.model_id = model_id
        self.sample_rate = sample_rate

        # We only need the encoder, not the decoder. Loading the full WhisperModel
        # then keeping only the encoder is the cleanest path on HF transformers.
        full_model = WhisperModel.from_pretrained(model_id)
        self.encoder = full_model.encoder
        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(model_id)

        self.hidden_size = self.encoder.config.d_model
        self.freeze = freeze
        if freeze:
            for p in self.encoder.parameters():
                p.requires_grad = False
            self.encoder.eval()

    @torch.no_grad()
    def _to_log_mel(self, audio: torch.Tensor) -> torch.Tensor:
        """Turn raw audio into log-mel spectrogram features.
        audio: (B, T_audio) float waveform at sample_rate.
        returns: (B, n_mels, T_mel)
        """
        # The HF feature extractor expects a list of numpy arrays or tensors.
        # We bypass it during real training by computing mels in a torch friendly way,
        # but for the skeleton we keep the readable path.
        device = audio.device
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        feats = self.feature_extractor(
            [a.cpu().numpy() for a in audio],
            sampling_rate=self.sample_rate,
            return_tensors="pt",
        )
        return feats.input_features.to(device)

    def forward(
        self,
        audio: Optional[torch.Tensor] = None,
        input_features: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Either pass raw audio or pre-computed log-mel input_features.

        audio: (B, T_audio) raw waveform
        input_features: (B, n_mels, T_mel) precomputed mel
        attention_mask: (B, T_mel) optional padding mask

        returns: encoder_hidden_states (B, T_frames, D_audio)
        """
        if input_features is None:
            assert audio is not None, "Pass either audio or input_features"
            input_features = self._to_log_mel(audio)

        # Keep gradients off when frozen for safety even if requires_grad=False elsewhere
        ctx = torch.no_grad() if self.freeze else torch.enable_grad()
        with ctx:
            encoder_out = self.encoder(
                input_features=input_features,
                attention_mask=attention_mask,
                return_dict=True,
            )
        # encoder_out.last_hidden_state: (B, T_frames, D_audio)
        return encoder_out.last_hidden_state

    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
