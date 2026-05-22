"""
Inspect the SpeechLM before training.

Loads the model for a compute tier and shows you what you are about to train:
    - the trainable parameter breakdown (Q-Former, Gemma LoRA, speech_end)
    - the Gemma hidden size, auto-detected from the real checkpoint
    - optionally, the full nn.Module tree (--show_modules)
    - a real forward + backward pass on a dummy batch, so you see a finite loss
      and confirm gradients reach the trainable parts
    - a real generation pass, so you see speech-to-text actually emit tokens

This is step 3 of the run guide. Unlike config.py and test_shapes.py, it
downloads and loads the real Whisper + Gemma weights, so run it on the GPU
machine you will train on.

Run:
    python inspect_model.py --tier tiny       # fast first check (small models)
    python inspect_model.py --tier consumer   # the 4B model you will train
"""
import argparse
import numpy as np
import torch

from config import build_config
from training.speech_lm import SpeechLM


def human(n: int) -> str:
    """Render a big parameter count compactly, e.g. '3.88B' or '41.21M'."""
    for unit, size in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if n >= size:
            return f"{n / size:.2f}{unit}"
    return str(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="consumer",
                    choices=["tiny", "consumer", "single_a100", "cluster"])
    ap.add_argument("--show_modules", action="store_true",
                    help="Print the full nn.Module tree.")
    ap.add_argument("--skip_forward", action="store_true",
                    help="Skip the dummy forward + backward pass.")
    ap.add_argument("--skip_generate", action="store_true",
                    help="Skip the dummy generation pass.")
    args = ap.parse_args()

    cfg = build_config(args.tier)
    has_cuda = torch.cuda.is_available()
    device = "cuda" if has_cuda else "cpu"

    print(f"=== Inspecting SpeechLM | tier '{args.tier}' | device '{device}' ===")
    print(f"  Whisper: {cfg.audio_encoder.model_id}")
    print(f"  Gemma:   {cfg.gemma.model_id}  (4bit={cfg.gemma.load_in_4bit})")
    print(f"  Q-Former queries: {cfg.qformer.num_queries}, layers: {cfg.qformer.num_layers}")

    # 4-bit quantization needs a CUDA GPU. Fail early with a clear message.
    if cfg.gemma.load_in_4bit and not has_cuda:
        print("\nThis tier loads Gemma in 4-bit, which requires a CUDA GPU.")
        print("Run this on your training machine.")
        return

    # 1. Build the model. The first run downloads Whisper + Gemma.
    print("\nBuilding model (the first run downloads the checkpoints) ...")
    model = SpeechLM(
        whisper_id=cfg.audio_encoder.model_id,
        gemma_id=cfg.gemma.model_id,
        num_queries=cfg.qformer.num_queries,
        qformer_hidden_size=cfg.qformer.hidden_size,
        qformer_layers=cfg.qformer.num_layers,
        qformer_heads=cfg.qformer.num_heads,
        load_gemma_in_4bit=cfg.gemma.load_in_4bit,
        lora_r=cfg.gemma.lora_r,
        lora_alpha=cfg.gemma.lora_alpha,
        freeze_audio_encoder=cfg.audio_encoder.freeze,
        freeze_gemma_base=cfg.gemma.freeze_base,
        use_lora=cfg.gemma.use_lora,
    )

    # 2. Parameter counts: what is frozen, what you will actually train.
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("\n=== Parameters ===")
    print(f"  total:     {total:>15,}  ({human(total)})")
    print(f"  trainable: {trainable:>15,}  ({human(trainable)}, "
          f"{100 * trainable / max(total, 1):.3f}% of total)")
    print(f"  frozen:    {total - trainable:>15,}")
    print("\n  Trainable by component:")
    for name, count in model.report_trainable().items():
        print(f"    {name:18s}: {count:>13,}  ({human(count)})")
    print(f"\n  Gemma hidden size, auto-detected from the checkpoint: {model.llm.hidden_size}")
    print(f"  (config's offline guess was: {cfg.gemma.hidden_size})")

    if args.show_modules:
        print("\n=== Module tree ===")
        print(model)

    # Place the non-quantized parts. Gemma is already placed by device_map="auto".
    model.audio_encoder.to(device)
    model.qformer.to(device)
    model.speech_end.data = model.speech_end.data.to(device)

    # Build one dummy batch and reuse it for both the forward and generate checks.
    B = 2
    fake_audio = [np.random.randn(16000 * 4).astype(np.float32) for _ in range(B)]
    feats = model.audio_encoder.feature_extractor(
        fake_audio, sampling_rate=16000, return_tensors="pt",
    )
    fake_feats = feats.input_features.to(device)          # (B, n_mels, T_mel)
    print("\n=== Dummy batch ===")
    print(f"  input_features: {tuple(fake_feats.shape)}  (random 4s clips)")

    # 3. Dummy forward + backward: confirms the training path runs end to end,
    #    the loss is finite, and gradients reach the trainable modules.
    if not args.skip_forward:
        print("\n=== Dummy forward + backward (training path) ===")
        T_tgt = 8
        fake_target = torch.randint(0, model.llm.vocab_size, (B, T_tgt), device=device)
        fake_mask = torch.ones(B, T_tgt, dtype=torch.long, device=device)
        fake_labels = fake_target.clone()
        # Training runs under accelerate's bf16 autocast. Mimic it here so the
        # fp16 Whisper weights and the bf16 Gemma weights do not clash.
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            out = model(
                input_features=fake_feats,
                target_ids=fake_target,
                target_mask=fake_mask,
                labels=fake_labels,
            )
        loss = out["loss"]
        loss.backward()
        # Did a trainable Q-Former parameter actually receive a gradient?
        qf_has_grad = any(
            p.grad is not None
            for n, p in model.named_parameters()
            if p.requires_grad and "qformer" in n
        )
        print(f"  loss:         {loss.item():.4f}")
        print(f"  logits shape: {tuple(out['logits'].shape)}")
        print(f"  loss finite:  {np.isfinite(loss.item())}")
        print(f"  Q-Former received gradients: {qf_has_grad}")
        model.zero_grad()
        print("  -> training path is wired correctly"
              if np.isfinite(loss.item()) and qf_has_grad
              else "  -> SOMETHING IS WRONG, check the output above")

    # 4. Dummy generation: confirms the inference path emits tokens end to end.
    if not args.skip_generate:
        print("\n=== Dummy generation (inference path) ===")
        model.eval()
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            out_ids = model.generate(input_features=fake_feats, max_new_tokens=20)
        print(f"  generated ids shape: {tuple(out_ids.shape)}")
        text = model.tokenizer.batch_decode(out_ids, skip_special_tokens=True)
        for i, t in enumerate(text):
            print(f"  sample {i}: {t!r}")
        print("  (random audio in, so the text is gibberish. It only proves "
              "generate() runs.)")

    print("\nDone. If the loss was finite, gradients reached the Q-Former, and "
          "generate() produced tokens, the model is ready for training.")


if __name__ == "__main__":
    main()
