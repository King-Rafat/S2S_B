"""
Stage 1: speech-text alignment.

Goal: teach the Q-Former (and a small LoRA on Gemma) to translate Whisper audio
features into something Gemma can 'read'. We do this with a pure ASR objective.
The model hears English speech and writes the transcript. No instruction following,
no conversation. Just hear and transcribe.

Why this stage exists: if you skip it and go straight to instruction tuning on
VoiceAssistant-400K, the Q-Former is random, and most of Gemma's gradient signal
gets eaten by an unstable bridge. With alignment first, Gemma already understands
the soft tokens as speech, and Stage 2 just teaches it to answer rather than
transcribe.

Run:
    accelerate launch training/train_stage1_alignment.py --tier consumer
"""
import argparse
import os
import sys
import time
import torch
from torch.utils.data import DataLoader
from accelerate import Accelerator
from accelerate.utils import set_seed

# Make project root importable when launching from the project root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import build_config
from training.speech_lm import SpeechLM
from data.librispeech_asr import LibriSpeechASRDataset, ASRAlignmentCollator
from training.eval_utils import ASREvalCollator, evaluate_wer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="consumer",
                    choices=["tiny", "consumer", "single_a100", "cluster"])
    ap.add_argument("--librispeech_split", default="train.100",
                    help="train.100, train.360, or train.500")
    ap.add_argument("--max_steps", type=int, default=20000)
    ap.add_argument("--save_every", type=int, default=2000)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--lr_qformer", type=float, default=5e-4)
    ap.add_argument("--lr_lora", type=float, default=1e-4)
    ap.add_argument("--warmup_steps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output_dir", default="./checkpoints/stage1")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--eval_every", type=int, default=0,
                    help="WER eval cadence on LibriSpeech test-clean. 0 (the default) "
                         "runs a WER eval at EVERY checkpoint save, i.e. every "
                         "--save_every steps. A positive N runs the eval every N "
                         "steps instead, decoupled from saving. A negative value "
                         "disables the in-loop eval entirely.")
    ap.add_argument("--eval_samples", type=int, default=200,
                    help="How many test-clean utterances to score during the in-loop eval. "
                         "Kept small so eval does not dominate training time. The standalone "
                         "training/eval_stage1.py scores the full split.")
    args = ap.parse_args()

    set_seed(args.seed)

    # Accelerator handles mixed precision, multi-GPU, gradient accumulation.
    cfg = build_config(args.tier)
    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.training.grad_accum_steps,
        mixed_precision=cfg.training.mixed_precision,
    )

    # 1. Model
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

    if accelerator.is_main_process:
        report = model.report_trainable()
        total = sum(report.values())
        accelerator.print(f"Trainable params by component:")
        for k, v in report.items():
            accelerator.print(f"  {k:20s}: {v:>12,}")
        accelerator.print(f"  {'TOTAL':20s}: {total:>12,}")

    # 2. Data
    ds = LibriSpeechASRDataset(
        config="clean",
        split=args.librispeech_split,
        max_audio_seconds=cfg.audio_encoder.max_audio_seconds,
    )
    collator = ASRAlignmentCollator(
        whisper_feature_extractor=model.audio_encoder.feature_extractor,
        gemma_tokenizer=model.tokenizer,
        max_target_len=256,
    )
    loader = DataLoader(
        ds,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collator,
        pin_memory=True,
    )

    # 2b. Eval data: LibriSpeech test-clean. This loader is deliberately NOT
    # passed through accelerator.prepare, so it is not split across GPUs. We run
    # the periodic WER eval on the main process only, which keeps it simple and
    # avoids gathering decoded strings across processes.
    #
    # Eval cadence. The default (--eval_every 0) ties the WER eval to the
    # checkpoint cadence: every time a checkpoint is written, we score it. A
    # positive --eval_every overrides that with its own step interval; a
    # negative value turns the in-loop eval off.
    eval_interval = args.save_every if args.eval_every == 0 else args.eval_every
    eval_enabled = args.eval_every >= 0 and eval_interval > 0
    eval_loader = None
    if eval_enabled:
        eval_ds = LibriSpeechASRDataset(
            config="clean",
            split="test",                       # 'test' with the clean config is test-clean
            max_audio_seconds=cfg.audio_encoder.max_audio_seconds,
        )
        eval_collator = ASREvalCollator(
            whisper_feature_extractor=model.audio_encoder.feature_extractor,
        )
        eval_loader = DataLoader(
            eval_ds,
            batch_size=cfg.training.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=eval_collator,
            pin_memory=True,
        )

    # 3. Optimizer. Different learning rates for Q-Former vs LoRA params.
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

    # 4. Scheduler: linear warmup, cosine decay
    from torch.optim.lr_scheduler import LambdaLR
    import math
    def lr_lambda(step):
        if step < args.warmup_steps:
            return step / max(1, args.warmup_steps)
        progress = (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    scheduler = LambdaLR(optimizer, lr_lambda)

    # 5. Accelerator wrap
    model, optimizer, loader, scheduler = accelerator.prepare(
        model, optimizer, loader, scheduler
    )

    # 6. Train loop
    os.makedirs(args.output_dir, exist_ok=True)

    def run_wer_eval(step):
        """Score WER on LibriSpeech test-clean. Main process only.

        Unwraps the (possibly DDP-wrapped) model, runs evaluate_wer on a small
        slice of test-clean, prints the number, and puts the model back into
        train mode. Called right after every checkpoint save.
        """
        eval_model = accelerator.unwrap_model(model)
        max_b = math.ceil(args.eval_samples / cfg.training.batch_size)
        res = evaluate_wer(
            eval_model,
            eval_loader,
            device=accelerator.device,
            tokenizer=eval_model.tokenizer,
            max_batches=max_b,
        )
        accelerator.print(
            f"[eval] step {step}  "
            f"WER {res['wer'] * 100:.2f}%  "
            f"({res['num_utterances']} utts)"
        )
        # evaluate_wer restores the unwrapped model's mode; make sure the
        # (possibly DDP-wrapped) model is back in train mode too.
        model.train()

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
                        f"lr_qf {scheduler.get_last_lr()[0]:.2e}  "
                        f"lr_lora {scheduler.get_last_lr()[1]:.2e}  "
                        f"({dt:.1f}s)"
                    )

                if global_step % args.save_every == 0 and accelerator.is_main_process:
                    save_path = os.path.join(args.output_dir, f"step_{global_step}")
                    accelerator.save_state(save_path)
                    accelerator.print(f"Saved checkpoint to {save_path}")

                # WER eval on LibriSpeech test-clean, main process only. With the
                # default --eval_every 0, eval_interval == save_every, so this
                # fires on exactly the steps a checkpoint was just written above.
                if (eval_enabled and global_step % eval_interval == 0
                        and accelerator.is_main_process):
                    run_wer_eval(global_step)

                if global_step >= args.max_steps:
                    break

    if accelerator.is_main_process:
        final = os.path.join(args.output_dir, "final")
        accelerator.save_state(final)
        accelerator.print(f"Training done. Final checkpoint at {final}")
        # Score the final checkpoint too, unless the loop already evaluated on
        # this exact step (avoids running the same eval twice in a row).
        if eval_enabled and global_step % eval_interval != 0:
            run_wer_eval(global_step)


if __name__ == "__main__":
    main()
