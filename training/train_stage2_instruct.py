"""
Stage 2: speech instruction tuning on VoiceAssistant-400K.

After Stage 1 the Q-Former already speaks Gemma's language. Now we teach the
model to answer rather than transcribe. The dataset is GPT-generated text
question / answer pairs where the question has been TTSed to audio.

Loads the Stage 1 checkpoint, keeps the same Whisper + Q-Former + Gemma stack,
keeps Whisper frozen, keeps Gemma base frozen, and continues training the
Q-Former and Gemma LoRA on the SFT objective.

Run:
    accelerate launch training/train_stage2_instruct.py \\
        --tier consumer --stage1_ckpt ./checkpoints/stage1/final
"""
import argparse
import os
import sys
import time
import math
import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LambdaLR
from accelerate import Accelerator
from accelerate.utils import set_seed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import build_config
from training.speech_lm import SpeechLM
from data.voiceassistant import VoiceAssistantDataset, SpeechSFTCollator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="consumer",
                    choices=["tiny", "consumer", "single_a100", "cluster"])
    ap.add_argument("--stage1_ckpt", required=True,
                    help="Path to the Stage 1 final checkpoint dir")
    ap.add_argument("--max_steps", type=int, default=40000)
    ap.add_argument("--save_every", type=int, default=2000)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--lr_qformer", type=float, default=2e-4)
    ap.add_argument("--lr_lora", type=float, default=2e-4)
    ap.add_argument("--warmup_steps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output_dir", default="./checkpoints/stage2")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--max_target_len", type=int, default=512)
    args = ap.parse_args()

    set_seed(args.seed)
    cfg = build_config(args.tier)
    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.training.grad_accum_steps,
        mixed_precision=cfg.training.mixed_precision,
    )

    # 1. Model. Build fresh, then load Stage 1 weights on top.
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

    # 2. Data: VoiceAssistant-400K
    ds = VoiceAssistantDataset(
        split="train",
        sample_rate=cfg.audio_encoder.sample_rate,
        max_audio_seconds=cfg.audio_encoder.max_audio_seconds,
    )
    collator = SpeechSFTCollator(
        whisper_feature_extractor=model.audio_encoder.feature_extractor,
        gemma_tokenizer=model.tokenizer,
        max_target_len=args.max_target_len,
    )
    loader = DataLoader(
        ds,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collator,
        pin_memory=True,
    )

    # 3. Optimizer (split learning rates)
    qformer_params = [p for n, p in model.named_parameters()
                      if p.requires_grad and ("qformer" in n or "speech_end" in n
                                              or "audio_start" in n or "audio_end" in n)]
    lora_params = [p for n, p in model.named_parameters()
                   if p.requires_grad and "lora" in n.lower()]
    optimizer = torch.optim.AdamW(
        [
            {"params": qformer_params, "lr": args.lr_qformer},
            {"params": lora_params,   "lr": args.lr_lora},
        ],
        betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01,
    )

    def lr_lambda(step):
        if step < args.warmup_steps:
            return step / max(1, args.warmup_steps)
        progress = (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    scheduler = LambdaLR(optimizer, lr_lambda)

    model, optimizer, loader, scheduler = accelerator.prepare(
        model, optimizer, loader, scheduler
    )

    # 4. Load Stage 1 weights AFTER prepare so it works with the wrapped model.
    accelerator.load_state(args.stage1_ckpt)
    accelerator.print(f"Loaded Stage 1 weights from {args.stage1_ckpt}")

    # 5. Train
    os.makedirs(args.output_dir, exist_ok=True)
    global_step = 0
    t0 = time.time()
    model.train()
    while global_step < args.max_steps:
        for batch in loader:
            with accelerator.accumulate(model):
                out = model(
                    input_features=batch["input_features"],
                    target_ids=batch["target_ids"],
                    target_mask=batch["target_mask"],
                    labels=batch["labels"],
                    instruction=batch.get("instruction"),
                )
                loss = out["loss"]
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(
                        [p for _, p in model.trainable_parameters()],
                        cfg.training.grad_clip,
                    )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                global_step += 1
                if global_step % args.log_every == 0 and accelerator.is_main_process:
                    dt = time.time() - t0
                    accelerator.print(
                        f"step {global_step}  loss {loss.item():.4f}  "
                        f"({dt:.1f}s)"
                    )
                if global_step % args.save_every == 0 and accelerator.is_main_process:
                    save_path = os.path.join(args.output_dir, f"step_{global_step}")
                    accelerator.save_state(save_path)
                    accelerator.print(f"Saved {save_path}")
                if global_step >= args.max_steps:
                    break

    if accelerator.is_main_process:
        final = os.path.join(args.output_dir, "final")
        accelerator.save_state(final)
        accelerator.print(f"Training done. Final checkpoint at {final}")


if __name__ == "__main__":
    main()
