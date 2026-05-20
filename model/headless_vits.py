"""
Headless VITS.

Standard VITS has these big pieces:
    1. Text encoder       (we are REMOVING this)
    2. Posterior encoder  (only used during training, eats mel spectrograms)
    3. Flow               (invertible mapping between prior and posterior)
    4. Duration predictor (decides how long each input frame should last in audio)
    5. Decoder            (HiFi-GAN style, turns latent into waveform)

We chop off (1). Our OutputProjector now plays the role the text encoder used to.
Everything else stays the same. We can warm start (2)(3)(4)(5) from a pretrained
Bangla VITS checkpoint, which means our model can already make reasonable Bangla
sounds before we have trained anything.

This file is the SKELETON. The actual flow, decoder, and duration predictor
modules live in submodules that mirror the original VITS code (Jaehyeon Kim's
reference implementation). For the skeleton I import them by name and document
what shapes they expect; the full implementations are dropped in from the VITS
repo when you run the project.

Reference architecture: https://github.com/jaywalnut310/vits

Drop-in placement: copy modules.py, attentions.py, commons.py, transforms.py,
and the relevant pieces of models.py from the VITS repo into model/vits_core/
and the imports below will resolve.
"""
from typing import Optional, Tuple
import torch
import torch.nn as nn

# These imports come from the VITS reference repo. The skeleton uses light stand-ins
# so it imports cleanly even before you drop the VITS code in.
try:
    from .vits_core.models import (
        PosteriorEncoder,
        ResidualCouplingBlock,
        Generator,
        StochasticDurationPredictor,
        DurationPredictor,
    )
    from .vits_core.commons import sequence_mask, generate_path, rand_slice_segments
    VITS_CORE_AVAILABLE = True
except ImportError:
    VITS_CORE_AVAILABLE = False
    PosteriorEncoder = None
    ResidualCouplingBlock = None
    Generator = None
    StochasticDurationPredictor = None
    DurationPredictor = None

    def sequence_mask(length, max_length=None):
        if max_length is None:
            max_length = length.max()
        x = torch.arange(max_length, dtype=length.dtype, device=length.device)
        return x.unsqueeze(0) < length.unsqueeze(1)

    def generate_path(duration, mask):
        # Skeleton stub. The real one lives in vits_core/commons.py.
        raise NotImplementedError("Drop in vits_core from the VITS repo")

    def rand_slice_segments(x, x_lengths, segment_size):
        raise NotImplementedError("Drop in vits_core from the VITS repo")


class HeadlessVITS(nn.Module):
    """
    VITS with the text encoder removed. The conditioning x, m_p, logs_p, x_mask
    is now produced by the OutputProjector outside this module and passed in.
    """

    def __init__(
        self,
        # We keep the same names as VITS so swapping in checkpoint weights is easy.
        spec_channels: int = 513,           # n_fft // 2 + 1 for posterior encoder
        segment_size: int = 8192,
        inter_channels: int = 192,
        hidden_channels: int = 192,
        filter_channels: int = 768,
        n_heads: int = 2,
        n_layers: int = 6,
        kernel_size: int = 3,
        p_dropout: float = 0.1,
        resblock: str = "1",
        resblock_kernel_sizes: tuple = (3, 7, 11),
        resblock_dilation_sizes: tuple = ((1, 3, 5), (1, 3, 5), (1, 3, 5)),
        upsample_rates: tuple = (8, 8, 2, 2),
        upsample_initial_channel: int = 512,
        upsample_kernel_sizes: tuple = (16, 16, 4, 4),
        n_speakers: int = 0,
        gin_channels: int = 0,
        use_sdp: bool = True,
    ):
        super().__init__()
        self.segment_size = segment_size
        self.inter_channels = inter_channels
        self.hidden_channels = hidden_channels
        self.use_sdp = use_sdp
        self.n_speakers = n_speakers
        self.gin_channels = gin_channels

        if not VITS_CORE_AVAILABLE:
            # We construct light placeholder layers so the module can be instantiated
            # for shape testing. They will throw if you actually try to run inference,
            # which is what we want.
            self.posterior_encoder = None
            self.flow = None
            self.decoder = None
            self.dp = None
            return

        # Posterior encoder eats the spectrogram of the GROUND TRUTH audio during
        # training and gives us z (latent), m_q, logs_q.
        self.posterior_encoder = PosteriorEncoder(
            in_channels=spec_channels,
            out_channels=inter_channels,
            hidden_channels=hidden_channels,
            kernel_size=5,
            dilation_rate=1,
            n_layers=16,
            gin_channels=gin_channels,
        )

        # Flow maps between the posterior z and the prior space (where m_p, logs_p live).
        self.flow = ResidualCouplingBlock(
            inter_channels, hidden_channels, kernel_size=5,
            dilation_rate=1, n_layers=4, gin_channels=gin_channels,
        )

        # HiFi-GAN style waveform decoder.
        self.decoder = Generator(
            initial_channel=inter_channels,
            resblock=resblock,
            resblock_kernel_sizes=resblock_kernel_sizes,
            resblock_dilation_sizes=resblock_dilation_sizes,
            upsample_rates=upsample_rates,
            upsample_initial_channel=upsample_initial_channel,
            upsample_kernel_sizes=upsample_kernel_sizes,
            gin_channels=gin_channels,
        )

        # Duration predictor. Stochastic by default (more natural rhythm).
        if use_sdp:
            self.dp = StochasticDurationPredictor(
                hidden_channels, 192, 3, 0.5, 4,
                gin_channels=gin_channels,
            )
        else:
            self.dp = DurationPredictor(
                hidden_channels, 256, 3, 0.5, gin_channels=gin_channels,
            )

        # Optional speaker embedding (for multi speaker)
        self.speaker_embedding = (
            nn.Embedding(n_speakers, gin_channels) if n_speakers > 0 and gin_channels > 0 else None
        )

    def forward_train(
        self,
        x: torch.Tensor,            # (B, vits_text_dim, T_resp)   from projector
        m_p: torch.Tensor,          # (B, vits_text_dim, T_resp)
        logs_p: torch.Tensor,       # (B, vits_text_dim, T_resp)
        x_mask: torch.Tensor,       # (B, 1, T_resp)
        spec: torch.Tensor,         # (B, spec_channels, T_spec)   GT spectrogram
        spec_lengths: torch.Tensor, # (B,)
        speaker_ids: Optional[torch.Tensor] = None,
    ):
        """
        Training forward. Returns the pieces needed to compute VITS losses
        (reconstruction, KL, duration). We do NOT compute the losses here; that
        belongs in the training script.
        """
        if not VITS_CORE_AVAILABLE:
            raise RuntimeError(
                "vits_core not installed. Drop in the VITS reference modules into "
                "model/vits_core/ to use forward_train."
            )

        g = None
        if self.speaker_embedding is not None:
            g = self.speaker_embedding(speaker_ids).unsqueeze(-1)  # (B, gin, 1)

        # Posterior over GT audio
        z, m_q, logs_q, y_mask = self.posterior_encoder(spec, spec_lengths, g=g)

        # Map posterior z to the prior space via the flow (used in KL loss)
        z_p = self.flow(z, y_mask, g=g)

        # Sample a random window of z and decode it to waveform (saves compute)
        z_slice, ids_slice = rand_slice_segments(z, spec_lengths, self.segment_size)
        wav_pred = self.decoder(z_slice, g=g)

        return {
            "wav_pred": wav_pred,
            "ids_slice": ids_slice,
            "x": x, "x_mask": x_mask,
            "m_p": m_p, "logs_p": logs_p,
            "z": z, "z_p": z_p,
            "m_q": m_q, "logs_q": logs_q,
            "y_mask": y_mask,
            "g": g,
        }

    @torch.no_grad()
    def infer(
        self,
        x: torch.Tensor,
        m_p: torch.Tensor,
        logs_p: torch.Tensor,
        x_mask: torch.Tensor,
        speaker_ids: Optional[torch.Tensor] = None,
        noise_scale: float = 0.667,
        length_scale: float = 1.0,
        noise_scale_w: float = 0.8,
        max_len: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Inference forward. Takes Gemma-conditioned (x, m_p, logs_p, x_mask) and
        returns a synthesized waveform.

        returns: wav (B, 1, T_audio_out)
        """
        if not VITS_CORE_AVAILABLE:
            raise RuntimeError("Install vits_core first")

        g = None
        if self.speaker_embedding is not None:
            g = self.speaker_embedding(speaker_ids).unsqueeze(-1)

        # Predict per-frame durations
        if self.use_sdp:
            logw = self.dp(x, x_mask, g=g, reverse=True, noise_scale=noise_scale_w)
        else:
            logw = self.dp(x, x_mask, g=g)
        w = torch.exp(logw) * x_mask * length_scale
        w_ceil = torch.ceil(w)
        y_lengths = torch.clamp_min(torch.sum(w_ceil, [1, 2]), 1).long()
        y_max_length = None if max_len is None else max_len
        y_mask = sequence_mask(y_lengths, y_max_length).unsqueeze(1).to(x_mask.dtype)

        # Build alignment from durations and stretch (m_p, logs_p) to per-audio-frame
        attn_mask = torch.unsqueeze(x_mask, 2) * torch.unsqueeze(y_mask, -1)
        attn = generate_path(w_ceil, attn_mask)

        m_p_stretched = torch.matmul(attn.squeeze(1), m_p.transpose(1, 2)).transpose(1, 2)
        logs_p_stretched = torch.matmul(attn.squeeze(1), logs_p.transpose(1, 2)).transpose(1, 2)

        # Sample z_p from prior, invert flow, decode to wav
        z_p = m_p_stretched + torch.randn_like(m_p_stretched) * torch.exp(logs_p_stretched) * noise_scale
        z = self.flow(z_p, y_mask, g=g, reverse=True)
        wav = self.decoder(z * y_mask, g=g)
        return wav

    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def load_pretrained(self, ckpt_path: str, strict: bool = False):
        """Warm start from a Bangla VITS checkpoint. We skip the text encoder weights
        because we do not have one anymore. strict=False lets unmatched keys slide."""
        state = torch.load(ckpt_path, map_location="cpu")
        if "model" in state:
            state = state["model"]
        # Drop any keys that point at the original text encoder.
        state = {k: v for k, v in state.items() if not k.startswith("enc_p.")}
        missing, unexpected = self.load_state_dict(state, strict=False)
        return {"missing": missing, "unexpected": unexpected}
