"""
VoiceAssistant-400K dataset loader for Stage 2 speech instruction tuning.

The dataset is the one used by Mini-Omni and similar speech instruction models.
HuggingFace path: gpt-omni/VoiceAssistant-400K

Schema (as of writing):
    question_audio : dict with 'array' (np.ndarray) and 'sampling_rate' (int)
    answer         : str, the text response the model should produce
    question       : str, the text transcript of the spoken question (used for ASR alignment / eval)
    answer_snac    : (optional) SNAC audio codec tokens of the answer audio
    round          : int

We only need question_audio (input) and answer (target text). The model writes
text in response to spoken input. A streaming TTS voices the text later.
"""
from typing import Optional, Dict, Any
import numpy as np
import torch
from torch.utils.data import Dataset
from datasets import load_dataset, Audio


HF_REPO = "gpt-omni/VoiceAssistant-400K"


class VoiceAssistantDataset(Dataset):
    """
    Wraps the HuggingFace VoiceAssistant-400K dataset.

    Returns dicts of:
        audio_array     : np.ndarray, float32, 16 kHz mono
        target_text     : str, the expected text response
        question_text   : str, the transcript of the spoken question (for logging)
    """

    def __init__(
        self,
        split: str = "train",
        sample_rate: int = 16000,
        max_audio_seconds: float = 30.0,
        streaming: bool = False,
        cache_dir: Optional[str] = None,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.max_audio_samples = int(max_audio_seconds * sample_rate)

        ds = load_dataset(HF_REPO, split=split, streaming=streaming, cache_dir=cache_dir)
        # Cast the audio column to the target sample rate so we never have to resample
        # by hand later. HF will resample on access.
        if not streaming:
            ds = ds.cast_column("question_audio", Audio(sampling_rate=sample_rate))
        self.ds = ds
        self.streaming = streaming

    def __len__(self):
        if self.streaming:
            raise TypeError("Streaming dataset has no len(). Iterate it instead.")
        return len(self.ds)

    def _row_to_item(self, row: Dict[str, Any]) -> Dict[str, Any]:
        audio = row["question_audio"]
        arr = audio["array"]
        # Truncate overly long clips so memory does not blow up
        if len(arr) > self.max_audio_samples:
            arr = arr[: self.max_audio_samples]
        # Make sure it is float32 mono numpy
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        arr = arr.astype(np.float32)

        return {
            "audio_array": arr,
            "target_text": row.get("answer", ""),
            "question_text": row.get("question", ""),
        }

    def __getitem__(self, idx):
        row = self.ds[idx]
        return self._row_to_item(row)

    def __iter__(self):
        # Streaming path
        for row in self.ds:
            yield self._row_to_item(row)


class SpeechSFTCollator:
    """
    Collates a batch of (audio, target_text) items into model-ready tensors.

    Returns:
        input_features  : (B, n_mels, T_mel) log-mel from Whisper feature extractor
        target_ids      : (B, T_tgt) Gemma tokenized response with -100 in padding
        target_mask     : (B, T_tgt)
        question_text   : list of str, for logging
    """

    def __init__(self, whisper_feature_extractor, gemma_tokenizer,
                 max_target_len: int = 512,
                 instruction: str = "Answer the question in the audio."):
        self.fx = whisper_feature_extractor
        self.tok = gemma_tokenizer
        self.max_target_len = max_target_len
        # Task prompt placed after the audio. Stage 2 teaches answering, so
        # every example carries the same "answer" instruction. SpeechLM embeds
        # this into the user turn; keep it identical at train and eval time.
        self.instruction = instruction
        # Make sure tokenizer has a pad token
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token

    def __call__(self, batch):
        audios = [b["audio_array"] for b in batch]
        # Append <end_of_turn> so the model learns to end its turn cleanly.
        # The chat-template prefix in SpeechLM already supplies the single <bos>,
        # so we tokenize the answer with add_special_tokens=False below to avoid
        # a stray <bos> landing in the middle of the sequence.
        targets = [b["target_text"] + "<end_of_turn>" for b in batch]

        # Whisper feature extractor: raw waveform -> log-mel (B, n_mels, 3000)
        feats = self.fx(
            audios,
            sampling_rate=16000,
            return_tensors="pt",
            return_attention_mask=False,
        )
        input_features = feats.input_features  # (B, n_mels, T_mel)

        # Tokenize the target text responses
        tgt = self.tok(
            targets,
            padding=True,
            truncation=True,
            max_length=self.max_target_len,
            return_tensors="pt",
            add_special_tokens=False,
        )
        target_ids = tgt.input_ids
        target_mask = tgt.attention_mask
        # Replace pad tokens with -100 so CrossEntropy ignores them
        labels = target_ids.clone()
        labels[target_mask == 0] = -100

        return {
            "input_features": input_features,
            "target_ids": target_ids,
            "labels": labels,
            "target_mask": target_mask,
            "question_text": [b["question_text"] for b in batch],
            "instruction": self.instruction,
        }


class SpeechSFTEvalCollator:
    """Collates a held-out batch for Stage 2 evaluation.

    This is the eval-time twin of SpeechSFTCollator. It builds everything
    training.eval_utils.evaluate_stage2 needs in a single batch:

      - the loss tensors (target_ids / target_mask / labels), so the held-out
        teacher-forced validation loss can be computed exactly like training;
      - answer_references   : the gold answer strings, kept RAW (un-tokenized)
                              because ROUGE-L / BLEU score plain text;
      - question_references : the gold question transcripts, kept raw, used by
                              the optional WER probe.

    Keeping the raw strings is the whole reason this is a separate class: the
    training collator throws the answer text away once it is tokenized, but for
    generation metrics we have to compare against the original words.
    """

    def __init__(self, whisper_feature_extractor, gemma_tokenizer,
                 max_target_len: int = 512,
                 instruction: str = "Answer the question in the audio."):
        self.fx = whisper_feature_extractor
        self.tok = gemma_tokenizer
        self.max_target_len = max_target_len
        # Keep this identical to the SpeechSFTCollator instruction used in
        # training, otherwise the held-out loss is measured under a prompt the
        # model never saw.
        self.instruction = instruction
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token

    def __call__(self, batch):
        audios = [b["audio_array"] for b in batch]
        # Append <end_of_turn> exactly as the training collator does, so the
        # teacher-forced loss is comparable to the training loss curve.
        targets = [b["target_text"] + "<end_of_turn>" for b in batch]

        feats = self.fx(
            audios,
            sampling_rate=16000,
            return_tensors="pt",
            return_attention_mask=False,
        )
        tgt = self.tok(
            targets,
            padding=True,
            truncation=True,
            max_length=self.max_target_len,
            return_tensors="pt",
            add_special_tokens=False,
        )
        labels = tgt.input_ids.clone()
        labels[tgt.attention_mask == 0] = -100

        return {
            "input_features": feats.input_features,        # (B, n_mels, T_mel)
            "target_ids": tgt.input_ids,                   # (B, T_tgt)
            "labels": labels,                              # (B, T_tgt)
            "target_mask": tgt.attention_mask,             # (B, T_tgt)
            "answer_references": [b["target_text"] for b in batch],     # list[str]
            "question_references": [b["question_text"] for b in batch], # list[str]
            "instruction": self.instruction,
        }
