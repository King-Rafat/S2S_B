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


# ===========================================================================
# Stage 2 evaluation.
#
# In Stage 2 the model ANSWERS a spoken question instead of transcribing it.
# Answers are free-form text, so WER / exact-match is the wrong tool: two good
# answers can share almost no words. We score Stage 2 with three complementary
# numbers, each looking at a different failure mode:
#
#   val loss : teacher-forced cross-entropy on a held-out QA slice. Same units
#              as the training loss, so it is the cleanest overfitting signal.
#              If train loss keeps dropping while val loss climbs, you are
#              memorizing the training set. Lower is better.
#
#   ROUGE-L  : longest-common-subsequence overlap between the generated answer
#              and the reference answer. Rewards getting the right words in
#              roughly the right order without demanding an exact copy. This is
#              the standard cheap proxy for "is the answer on topic". 0..1.
#
#   BLEU     : n-gram precision of the generated answer against the reference.
#              Stricter about exact phrasing than ROUGE-L. Optional, needs
#              `pip install sacrebleu`; if missing we just skip it. 0..100.
#
# Optional WER probe: re-uses the Stage 1 logic to check the model can still
# transcribe a question. A spike here means instruction tuning damaged the
# Q-Former's speech understanding (catastrophic forgetting).
# ===========================================================================

try:
    import sacrebleu
    SACREBLEU_AVAILABLE = True
except ImportError:
    SACREBLEU_AVAILABLE = False


def _lcs_length(a, b) -> int:
    """Length of the longest common subsequence of token lists `a` and `b`.

    Plain dynamic programming with a single rolling row, so memory is O(len(b))
    instead of O(len(a) * len(b)). This is the core of the ROUGE-L score.
    """
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 0
    dp = [0] * (m + 1)
    for i in range(1, n + 1):
        prev = 0                       # dp[i-1][j-1] from the previous row
        for j in range(1, m + 1):
            tmp = dp[j]                # save dp[i-1][j] before we overwrite it
            if a[i - 1] == b[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = tmp
    return dp[m]


def rouge_l(references, hypotheses) -> float:
    """Average ROUGE-L F1 over a list of (reference, hypothesis) string pairs.

    For each pair: LCS / len(hypothesis) is precision, LCS / len(reference) is
    recall, and we report the F1 (harmonic mean). Strings should already be
    normalized. Returns one float in 0..1; higher is better.
    """
    f_scores = []
    for ref, hyp in zip(references, hypotheses):
        ref_t, hyp_t = ref.split(), hyp.split()
        if not ref_t or not hyp_t:
            f_scores.append(0.0)
            continue
        lcs = _lcs_length(ref_t, hyp_t)
        if lcs == 0:
            f_scores.append(0.0)
            continue
        prec = lcs / len(hyp_t)
        rec = lcs / len(ref_t)
        f_scores.append(2 * prec * rec / (prec + rec))
    return sum(f_scores) / len(f_scores) if f_scores else 0.0


def corpus_bleu(references, hypotheses):
    """Corpus BLEU via sacrebleu. Returns a 0..100 score, or None if sacrebleu
    is not installed (it is an optional dependency, like jiwer)."""
    if not SACREBLEU_AVAILABLE:
        return None
    if not references:
        return float("nan")
    # sacrebleu wants hypotheses as a flat list and references as a list of
    # reference-streams; we have a single reference per hypothesis.
    return sacrebleu.corpus_bleu(hypotheses, [references]).score


@torch.no_grad()
def evaluate_stage2(
    model,
    dataloader,
    device,
    tokenizer,
    max_loss_batches=None,
    max_gen_batches=None,
    max_new_tokens=256,
    answer_instruction="Answer the question in the audio.",
    transcribe_instruction=None,
    num_samples_to_log=4,
):
    """Evaluate a Stage 2 (speech instruction-tuned) model.

    The dataloader must yield batches shaped by SpeechSFTEvalCollator:
        input_features      : (B, n_mels, T_mel)
        target_ids          : (B, T_tgt)  gold answer token IDs
        target_mask         : (B, T_tgt)
        labels              : (B, T_tgt)  target_ids with -100 in padding
        answer_references   : list[str]   gold answers, raw text
        question_references : list[str]   gold question transcripts, raw text
        instruction         : str         the training-time answer prompt

    Args:
        max_loss_batches : cap on batches for the teacher-forced loss pass.
        max_gen_batches  : cap on batches for the (slower) generation passes.
        answer_instruction    : prompt used when generating answers. Pass the
                                same wording the model was trained with.
        transcribe_instruction: if given, also run a WER probe with this prompt.
                                Pass None to skip the probe.

    Returns dict:
        {"loss", "rougeL", "bleu", "wer", "num_loss_utts", "num_gen_utts",
         "answer_samples", "asr_samples"}
    """
    was_training = model.training
    model.eval()
    device_type = torch.device(device).type

    # --- 1. Held-out teacher-forced loss -----------------------------------
    # Same forward pass as training (labels in, cross-entropy out), just with no
    # gradients. Comparable apples-to-apples with the training loss curve.
    total_loss, n_loss_batches, n_loss_utts = 0.0, 0, 0
    for i, batch in enumerate(dataloader):
        if max_loss_batches is not None and i >= max_loss_batches:
            break
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
            out = model(
                input_features=batch["input_features"].to(device),
                target_ids=batch["target_ids"].to(device),
                target_mask=batch["target_mask"].to(device),
                labels=batch["labels"].to(device),
                instruction=batch.get("instruction"),
            )
        total_loss += float(out["loss"])
        n_loss_batches += 1
        n_loss_utts += batch["input_features"].size(0)
    val_loss = total_loss / max(1, n_loss_batches)

    # --- 2. Answer-quality generation metrics ------------------------------
    # Greedy-decode an answer for each held-out question, then score it against
    # the gold answer with ROUGE-L and (optionally) BLEU.
    ans_refs, ans_hyps = [], []
    for i, batch in enumerate(dataloader):
        if max_gen_batches is not None and i >= max_gen_batches:
            break
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
            out_ids = model.generate(
                input_features=batch["input_features"].to(device),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                instruction=answer_instruction,
            )
        hyps = tokenizer.batch_decode(out_ids, skip_special_tokens=True)
        for ref, hyp in zip(batch["answer_references"], hyps):
            ans_refs.append(normalize_text(ref))
            ans_hyps.append(normalize_text(hyp))
    rl = rouge_l(ans_refs, ans_hyps) if ans_refs else float("nan")
    bleu = corpus_bleu(ans_refs, ans_hyps) if ans_refs else None
    answer_samples = list(zip(ans_refs, ans_hyps))[:num_samples_to_log]

    # --- 3. Optional WER probe (speech-understanding regression check) -----
    wer = None
    asr_samples = []
    if transcribe_instruction is not None:
        asr_refs, asr_hyps = [], []
        for i, batch in enumerate(dataloader):
            if max_gen_batches is not None and i >= max_gen_batches:
                break
            with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                out_ids = model.generate(
                    input_features=batch["input_features"].to(device),
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    instruction=transcribe_instruction,
                )
            hyps = tokenizer.batch_decode(out_ids, skip_special_tokens=True)
            for ref, hyp in zip(batch["question_references"], hyps):
                asr_refs.append(normalize_text(ref))
                asr_hyps.append(normalize_text(hyp))
        wer = compute_wer(asr_refs, asr_hyps) if asr_refs else float("nan")
        asr_samples = list(zip(asr_refs, asr_hyps))[:num_samples_to_log]

    if was_training:
        model.train()

    return {
        "loss": val_loss,
        "rougeL": rl,
        "bleu": bleu,
        "wer": wer,
        "num_loss_utts": n_loss_utts,
        "num_gen_utts": len(ans_refs),
        "answer_samples": answer_samples,
        "asr_samples": asr_samples,
    }
