"""
Configuration for Bangla Speech to Speech (Q-Former + Gemma + Headless VITS).

The big picture:
    audio in -> Whisper encoder (frozen) -> Q-Former (trainable) ->
    Gemma (LoRA) -> output projector (trainable) -> headless VITS (trainable) -> audio out

You pick a compute tier and the rest of the config scales itself.
Tiers go from 'tiny' (laptop / Colab free) up to 'cluster' (multi A100/H100).
"""
from dataclasses import dataclass, field
from typing import Optional


# Compute tier presets. Pick one and pass to build_config().
# Note: hidden_size for Gemma is auto-detected from the loaded model config at runtime.
# That way you can swap between gemma-3-1b / 4b / 12b / 27b without editing dims here.
TIER_PRESETS = {
    "tiny": {
        # Laptop, Colab free, Kaggle T4. Works but slow, mostly for debugging.
        "gemma_model_id": "google/gemma-3-1b-pt",
        "load_in_4bit": True,
        "lora_r": 8,
        "lora_alpha": 16,
        "qformer_num_queries": 32,
        "qformer_num_layers": 2,
        "batch_size": 1,
        "grad_accum_steps": 16,
        "audio_encoder_id": "openai/whisper-small",
        "freeze_audio_encoder": True,
        "freeze_gemma_base": True,
        "max_audio_seconds": 10,
    },
    "consumer": {
        # 3090, 4090, 24GB consumer card.
        "gemma_model_id": "google/gemma-3-4b-it",
        "load_in_4bit": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "qformer_num_queries": 64,
        "qformer_num_layers": 4,
        "batch_size": 2,
        "grad_accum_steps": 8,
        "audio_encoder_id": "openai/whisper-large-v3",
        "freeze_audio_encoder": True,
        "freeze_gemma_base": True,
        "max_audio_seconds": 30,
    },
    "single_a100": {
        # A100 40/80GB or H100.
        "gemma_model_id": "google/gemma-3-12b-pt",
        "load_in_4bit": True,
        "lora_r": 32,
        "lora_alpha": 64,
        "qformer_num_queries": 96,
        "qformer_num_layers": 6,
        "batch_size": 4,
        "grad_accum_steps": 4,
        "audio_encoder_id": "openai/whisper-large-v3",
        "freeze_audio_encoder": True,
        "freeze_gemma_base": True,
        "max_audio_seconds": 30,
    },
    "cluster": {
        # Multi-GPU. Can afford bigger Gemma and full finetuning.
        "gemma_model_id": "google/gemma-3-27b-pt",
        "load_in_4bit": False,
        "lora_r": 64,
        "lora_alpha": 128,
        "qformer_num_queries": 128,
        "qformer_num_layers": 8,
        "batch_size": 8,
        "grad_accum_steps": 2,
        "audio_encoder_id": "openai/whisper-large-v3",
        "freeze_audio_encoder": False,
        "freeze_gemma_base": False,
        "max_audio_seconds": 30,
    },
}


@dataclass
class AudioEncoderConfig:
    """Whisper encoder. Listens to your speech and produces frame level features."""
    model_id: str = "openai/whisper-large-v3"
    sample_rate: int = 16000
    n_mels: int = 128                # whisper-large-v3 uses 128 mel bins
    hidden_size: int = 1280          # whisper-large-v3 encoder dim
    freeze: bool = True
    max_audio_seconds: int = 30


@dataclass
class QFormerConfig:
    """Bridge module. Turns audio features into a small set of soft tokens for Gemma."""
    num_queries: int = 64           # how many soft tokens we hand to Gemma
    hidden_size: int = 768          # internal width
    num_layers: int = 4
    num_heads: int = 12
    intermediate_size: int = 3072
    dropout: float = 0.1
    audio_feature_dim: int = 1280   # must match audio encoder hidden size
    output_dim: int = 2304          # must match Gemma embed dim (gemma-2-2b: 2304, gemma-2-9b: 3584)


@dataclass
class GemmaConfig:
    """Gemma backbone. Reads soft tokens, thinks, returns hidden states.
    hidden_size is auto-detected from the loaded checkpoint at init time.
    Set to 0 here as a sentinel; the backbone will fill it in."""
    model_id: str = "google/gemma-3-4b-it"
    load_in_4bit: bool = True
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    # Gemma 3 adds gate_proj/up_proj/down_proj to the standard attention projections.
    lora_target_modules: tuple = (
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    )
    freeze_base: bool = True
    hidden_size: int = 0            # auto-detected at runtime


@dataclass
class OutputProjectorConfig:
    """Maps Gemma hidden states into the space VITS expects from its (removed) text encoder."""
    input_dim: int = 2304
    hidden_dim: int = 1024
    vits_text_dim: int = 192        # VITS text encoder output channels
    num_layers: int = 3
    dropout: float = 0.1


@dataclass
class HeadlessVITSConfig:
    """VITS with the text encoder ripped off. Everything else stays."""
    inter_channels: int = 192
    hidden_channels: int = 192
    filter_channels: int = 768
    n_heads: int = 2
    n_layers: int = 6
    kernel_size: int = 3
    p_dropout: float = 0.1
    resblock: str = "1"
    resblock_kernel_sizes: tuple = (3, 7, 11)
    resblock_dilation_sizes: tuple = ((1, 3, 5), (1, 3, 5), (1, 3, 5))
    upsample_rates: tuple = (8, 8, 2, 2)
    upsample_initial_channel: int = 512
    upsample_kernel_sizes: tuple = (16, 16, 4, 4)
    n_speakers: int = 0             # set > 0 for multi speaker
    gin_channels: int = 0
    use_sdp: bool = True            # stochastic duration predictor
    sample_rate: int = 22050
    pretrained_checkpoint: Optional[str] = None  # path to a Bangla VITS .pth to warm start


@dataclass
class TrainingConfig:
    batch_size: int = 2
    grad_accum_steps: int = 8
    learning_rate: float = 1e-4
    qformer_lr: float = 5e-4
    projector_lr: float = 5e-4
    vits_lr: float = 1e-4
    warmup_steps: int = 1000
    max_steps: int = 100000
    save_every: int = 2000
    log_every: int = 50
    grad_clip: float = 1.0
    mixed_precision: str = "bf16"   # "fp16" on older GPUs without bf16
    output_dir: str = "./checkpoints"


@dataclass
class S2SConfig:
    """Top level config. All submodules live here."""
    audio_encoder: AudioEncoderConfig = field(default_factory=AudioEncoderConfig)
    qformer: QFormerConfig = field(default_factory=QFormerConfig)
    gemma: GemmaConfig = field(default_factory=GemmaConfig)
    projector: OutputProjectorConfig = field(default_factory=OutputProjectorConfig)
    vits: HeadlessVITSConfig = field(default_factory=HeadlessVITSConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


def build_config(tier: str = "consumer") -> S2SConfig:
    """Build a full config from a tier preset. Use 'tiny', 'consumer', 'single_a100', or 'cluster'."""
    if tier not in TIER_PRESETS:
        raise ValueError(f"Unknown tier {tier}. Choose from {list(TIER_PRESETS.keys())}")

    p = TIER_PRESETS[tier]
    cfg = S2SConfig()

    # Audio encoder
    cfg.audio_encoder.model_id = p["audio_encoder_id"]
    cfg.audio_encoder.freeze = p["freeze_audio_encoder"]
    cfg.audio_encoder.max_audio_seconds = p["max_audio_seconds"]
    if "small" in p["audio_encoder_id"]:
        cfg.audio_encoder.hidden_size = 768
        cfg.qformer.audio_feature_dim = 768
        cfg.audio_encoder.n_mels = 80      # whisper small/medium use 80 mel bins
    elif "medium" in p["audio_encoder_id"]:
        cfg.audio_encoder.hidden_size = 1024
        cfg.qformer.audio_feature_dim = 1024
        cfg.audio_encoder.n_mels = 80
    else:  # large-v3
        cfg.audio_encoder.hidden_size = 1280
        cfg.qformer.audio_feature_dim = 1280
        cfg.audio_encoder.n_mels = 128     # whisper large-v3 uses 128 mel bins

    # Q-Former
    cfg.qformer.num_queries = p["qformer_num_queries"]
    cfg.qformer.num_layers = p["qformer_num_layers"]

    # Gemma. The TRUE hidden size is auto-detected at load time by GemmaBackbone
    # (it reads model.config.hidden_size). But offline tools, namely test_shapes.py
    # and s2s_duplex.BanglaS2SModel, build their dims straight from this config and
    # never load the model. So we seed a best-guess hidden size here and keep
    # qformer.output_dim and projector.input_dim locked to it. SpeechLM still
    # overrides with the real value at runtime, so a wrong guess would only ever
    # affect the offline shape checks, never the actual training.
    cfg.gemma.model_id = p["gemma_model_id"]
    cfg.gemma.load_in_4bit = p["load_in_4bit"]
    cfg.gemma.lora_r = p["lora_r"]
    cfg.gemma.lora_alpha = p["lora_alpha"]
    cfg.gemma.freeze_base = p["freeze_gemma_base"]

    gemma_hidden_sizes = {
        "gemma-3-1b": 1152,
        "gemma-3-4b": 2560,
        "gemma-3-12b": 3840,
        "gemma-3-27b": 5376,
    }
    gemma_hidden = 2560  # safe fallback (gemma-3-4b)
    for key, dim in gemma_hidden_sizes.items():
        if key in p["gemma_model_id"]:
            gemma_hidden = dim
            break
    cfg.gemma.hidden_size = gemma_hidden
    cfg.qformer.output_dim = gemma_hidden     # soft tokens must match Gemma embed dim
    cfg.projector.input_dim = gemma_hidden    # projector reads Gemma hidden states

    # Training
    cfg.training.batch_size = p["batch_size"]
    cfg.training.grad_accum_steps = p["grad_accum_steps"]

    return cfg


if __name__ == "__main__":
    # Quick sanity print
    for tier in TIER_PRESETS:
        cfg = build_config(tier)
        print(f"--- {tier} ---")
        print(f"  Gemma: {cfg.gemma.model_id} (4bit={cfg.gemma.load_in_4bit})")
        print(f"  Audio: {cfg.audio_encoder.model_id}")
        print(f"  LoRA r={cfg.gemma.lora_r}, Q-Former queries={cfg.qformer.num_queries}")
        print(f"  Gemma hidden={cfg.gemma.hidden_size}, projector input={cfg.projector.input_dim}")
        print(f"  Effective batch: {cfg.training.batch_size * cfg.training.grad_accum_steps}")
