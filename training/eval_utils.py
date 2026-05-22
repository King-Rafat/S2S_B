"""
Shared evaluation utilities for the speech-to-text stages.

Provides:
    - normalize_text : light text cleanup so WER is computed fairly
    - compute_wer    : thin wrapper over jiwer
    - ASREvalCollator: batches audio into Whisper features, keeps the reference
                       transcript as a plain string (no label tensors needed)
    - evaluate_wer   : runs the model over an ASR eval set, returns WER + samples

What WER means:
    Word Error Rate is the standard ASR score. It is the number of word mistakes
    (substitutions + insertions + deletions) divided by the number of words in
    the reference transcript. Lower is better. 0.0 is a perfect transcript,
    1.0 means every word was wrong. Researchers usually report it as a percent.

This module is imported by both training/eval_stage1.py (the standalone script)
and training/train_stage1_alignment.py (the in-loop periodic eval), so the WER
logic lives in exactly one place.
"""
import re
import torch

try:
    import jiwer
    JIWER_AVAILABLE = True
except ImportError:
    JIWER_AVAILABLE = False


# Strip anything that is not a word character or whitespace, then squeeze spaces.
_PUNCT = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WS = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Lowercase, drop punctuation, collapse whitespace.

    Why: WER should measure real word mistakes, not punctuation or casing.
    LibriSpeech references have no punctuation, but Gemma might add a comma or
    a capital letter. Normalizing both sides keeps the comparison honest.
    """
    text = text.lower().strip()
    text = _PUNCT.sub(" ", text)
    text = _WS.sub(" ", text).strip()
    return text


def compute_wer(references, hypotheses) -> float:
    """references, hypotheses: lists of strings (already normalized).

    Returns one float: the aggregate WER over the whole list.
    """
    if not JIWER_AVAILABLE:
        raise ImportError(
            "jiwer is required to compute WER. Install it with:  pip install jiwer"
        )
    # jiwer raises on an empty reference, so swap any empty string for a space.
    refs = [r if r else " " for r in references]
    return jiwer.wer(refs, hypotheses)


class ASREvalCollator:
    """Collates a batch for evaluation.

    Unlike ASRAlignmentCollator (used for training), we do not tokenize the
    target text into label tensors. We keep the reference transcript as a raw
    string, because after the model generates text we score WER on strings.

    Returns:
        input_features : (B, n_mels, T_mel) log-mel features for Whisper
        references     : list[str] ground-truth transcripts
        instruction    : str task prompt, passed straight to model.generate
    """

    def __init__(self, whisper_feature_extractor,
                 instruction: str = "Transcribe the audio."):
        self.fx = whisper_feature_extractor
        # Task prompt fed to model.generate. Must match what the model was
        # trained with, otherwise the instruction is just noise to it.
        self.instruction = instruction

    def __call__(self, batch):
        audios = [b["audio_array"] for b in batch]
        feats = self.fx(
            audios,
            sampling_rate=16000,
            return_tensors="pt",
            return_attention_mask=False,
        )
        return {
            "input_features": feats.input_features,            # (B, n_mels, T_mel)
            "references": [b["target_text"] for b in batch],   # list[str]
            "instruction": self.instruction,
        }


@torch.no_grad()
def evaluate_wer(
    model,
    dataloader,
    device,
    tokenizer,
    max_batches=None,
    max_new_tokens=256,
    num_samples_to_log=4,
):
    """Run the model over an ASR eval set and score WER.

    Args:
        model      : a SpeechLM, already unwrapped from any DDP wrapper.
        dataloader : yields {"input_features": (B, n_mels, T_mel),
                             "references": list[str]}.
        device     : where to place the input tensors.
        tokenizer  : Gemma tokenizer, used to turn generated IDs back into text.
        max_batches: cap on eval batches. None means run the whole dataloader.
        max_new_tokens: generation length cap per utterance.
        num_samples_to_log: how many (ref, hyp) pairs to return for inspection.

    Returns dict:
        {"wer": float, "num_utterances": int, "samples": [(ref, hyp), ...]}
    """
    was_training = model.training
    model.eval()

    # The model mixes fp16 Whisper weights with bf16 Gemma weights, so generation
    # must run under bf16 autocast (the same context accelerate uses for training)
    # or the dtypes clash inside the Whisper conv layers.
    device_type = torch.device(device).type

    all_refs, all_hyps = [], []

    for i, batch in enumerate(dataloader):
        if max_batches is not None and i >= max_batches:
            break
        input_features = batch["input_features"].to(device)   # (B, n_mels, T_mel)

        # Speech in, text token IDs out. Greedy decoding (do_sample=False) so the
        # WER number is stable and repeatable between runs.
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
            out_ids = model.generate(
                input_features=input_features,                 # (B, n_mels, T_mel)
                max_new_tokens=max_new_tokens,
                do_sample=False,
                instruction=batch.get("instruction"),
            )                                                  # (B, T_gen)

        # Generation was fed inputs_embeds, so out_ids holds ONLY the new tokens.
        hyps = tokenizer.batch_decode(out_ids, skip_special_tokens=True)
        refs = batch["references"]
        for ref, hyp in zip(refs, hyps):
            all_refs.append(normalize_text(ref))
            all_hyps.append(normalize_text(hyp))

    wer = compute_wer(all_refs, all_hyps) if all_refs else float("nan")
    samples = list(zip(all_refs, all_hyps))[:num_samples_to_log]

    if was_training:
        model.train()

    return {"wer": wer, "num_utterances": len(all_refs), "samples": samples}
