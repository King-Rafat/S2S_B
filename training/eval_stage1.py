"""
Standalone Stage 1 WER evaluation.

Loads a Stage 1 checkpoint and scores Word Error Rate on LibriSpeech test-clean.
This is the number you report in a paper or README. It does not touch any
training state, so you can run it on any checkpoint, any time.

LibriSpeech test-clean is reached with config "clean" and split "test".

Run:
    python training/eval_stage1.py --tier consumer --ckpt ./checkpoints/stage1/final

Score the untrained model as a baseline (omit --ckpt):
    python training/eval_stage1.py --tier consumer --max_batches 20
"""
import argparse
import os
import sys
import torch
from torch.utils.data import DataLoader

# Make project root importable when launching from the project root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import build_config
from training.speech_lm import SpeechLM
from training.eval_utils import ASREvalCollator, evaluate_wer
from data.librispeech_asr import LibriSpeechASRDataset


def find_model_weights(ckpt_dir: str) -> str:
    """accelerator.save_state writes the model under one of these names.

    We do not know in advance whether the run used safetensors or a plain
    .bin, so we look for each in turn.
    """
    candidates = ["model.safetensors", "pytorch_model.bin", "model.bin"]
    for name in candidates:
        path = os.path.join(ckpt_dir, name)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        f"No model weights found in {ckpt_dir}. Looked for: {candidates}. "
        f"Pass the directory that accelerator.save_state wrote, e.g. "
        f"./checkpoints/stage1/final"
    )


def load_checkpoint(model: SpeechLM, ckpt_dir: str) -> SpeechLM:
    """Load saved weights into a freshly built SpeechLM.

    strict=False on purpose: the checkpoint also contains the frozen base Gemma
    weights, and a few quantization buffers may not round-trip perfectly. That
    is fine, because the base is frozen and identical to the from_pretrained
    weights anyway. The parts that actually changed during training (Q-Former,
    LoRA adapters, the speech_end token) are plain tensors and load cleanly.
    """
    path = find_model_weights(ckpt_dir)
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        state = load_file(path)
    else:
        state = torch.load(path, map_location="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"Loaded weights from {path}")
    print(f"  missing keys:    {len(missing)}")
    print(f"  unexpected keys: {len(unexpected)}")
    return model


def place_aux_modules(model: SpeechLM, device: str) -> None:
    """Move the non-quantized parts of the model onto `device`.

    Gemma is loaded with device_map="auto", so it is already placed and must
    NOT be moved with .to() (bitsandbytes 4-bit weights break if you do). The
    audio encoder, the Q-Former, and the speech_end token are ordinary modules
    and need to be sent to the GPU by hand.
    """
    model.audio_encoder.to(device)
    model.qformer.to(device)
    model.speech_end.data = model.speech_end.data.to(device)
    model.audio_start.data = model.audio_start.data.to(device)
    model.audio_end.data = model.audio_end.data.to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="consumer",
                    choices=["tiny", "consumer", "single_a100", "cluster"])
    ap.add_argument("--ckpt", default=None,
                    help="Path to a Stage 1 checkpoint dir, e.g. ./checkpoints/stage1/final. "
                         "Omit it to score the untrained model as a pre-training baseline.")
    ap.add_argument("--split", default="test",
                    help="LibriSpeech split. 'test' with the clean config is test-clean.")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--max_batches", type=int, default=None,
                    help="Cap the number of eval batches. Default: score the full split.")
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--instruction", default="Transcribe the audio.",
                    help="Task prompt placed after the audio. Use the wording "
                         "the model was trained with. Try 'Answer the question "
                         "in the audio.' to test the assistant behaviour.")
    args = ap.parse_args()

    cfg = build_config(args.tier)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Build the model skeleton (this also downloads / loads Whisper + Gemma).
    print(f"Building SpeechLM for tier '{args.tier}' ...")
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

    # 2. Load the trained weights (or skip, to score the untrained baseline),
    #    then place the non-quantized modules.
    if args.ckpt:
        load_checkpoint(model, args.ckpt)
    else:
        print("No --ckpt given: scoring the UNTRAINED model. Expect a very high "
              "WER. This is your baseline before training.")
    place_aux_modules(model, device)
    model.eval()

    # 3. Data: LibriSpeech test-clean.
    ds = LibriSpeechASRDataset(
        config="clean",
        split=args.split,
        max_audio_seconds=cfg.audio_encoder.max_audio_seconds,
    )
    collator = ASREvalCollator(
        whisper_feature_extractor=model.audio_encoder.feature_extractor,
        instruction=args.instruction,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collator,
        pin_memory=True,
    )

    # 4. Evaluate.
    ckpt_label = args.ckpt if args.ckpt else "UNTRAINED model"
    print(f"\nEvaluating {ckpt_label} on LibriSpeech {args.split} ...")
    result = evaluate_wer(
        model,
        loader,
        device=device,
        tokenizer=model.tokenizer,
        max_batches=args.max_batches,
        max_new_tokens=args.max_new_tokens,
        num_samples_to_log=6,
    )

    print("\n=== Stage 1 WER ===")
    print(f"  split:       LibriSpeech {args.split}")
    print(f"  utterances:  {result['num_utterances']}")
    print(f"  WER:         {result['wer']:.4f}  ({result['wer'] * 100:.2f}%)")
    print("\nSample predictions (REF = ground truth, HYP = model output):")
    for ref, hyp in result["samples"]:
        print(f"  REF: {ref}")
        print(f"  HYP: {hyp}")
        print()


if __name__ == "__main__":
    main()
