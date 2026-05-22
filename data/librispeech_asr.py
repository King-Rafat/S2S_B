"""
LibriSpeech ASR dataset loader for Stage 1 alignment training.

In Stage 1 we teach the Q-Former to translate Whisper features into something
Gemma can read by giving it an ASR task: hear speech, write the transcript.
LibriSpeech is the standard English ASR benchmark, free, clean, big enough.

Schema:
    audio : dict with 'array' and 'sampling_rate'
    text  : str transcript
    speaker_id, chapter_id, id : metadata
"""
from typing import Optional, Dict, Any
import numpy as np
import torch
from torch.utils.data import Dataset
from datasets import load_dataset, Audio


HF_REPO = "openslr/librispeech_asr"


class LibriSpeechASRDataset(Dataset):
    """
    LibriSpeech wrapper. Used in Stage 1 to align speech embeddings to text.

    Returns dicts of:
        audio_array : np.ndarray, float32, 16 kHz mono
        target_text : str, the transcript
    """

    def __init__(
        self,
        config: str = "clean",
        split: str = "train.100",
        sample_rate: int = 16000,
        max_audio_seconds: float = 20.0,
        streaming: bool = False,
        cache_dir: Optional[str] = None,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.max_audio_samples = int(max_audio_seconds * sample_rate)

        ds = load_dataset(
            HF_REPO, config, split=split, streaming=streaming,
            cache_dir=cache_dir, trust_remote_code=True,
        )
        if not streaming:
            ds = ds.cast_column("audio", Audio(sampling_rate=sample_rate))
        self.ds = ds
        self.streaming = streaming

    def __len__(self):
        if self.streaming:
            raise TypeError("Streaming dataset has no len(). Iterate it instead.")
        return len(self.ds)

    def _row_to_item(self, row: Dict[str, Any]) -> Dict[str, Any]:
        audio = row["audio"]
        arr = audio["array"]
        if len(arr) > self.max_audio_samples:
            arr = arr[: self.max_audio_samples]
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        arr = arr.astype(np.float32)
        return {"audio_array": arr, "target_text": row["text"].lower().strip()}

    def __getitem__(self, idx):
        return self._row_to_item(self.ds[idx])

    def __iter__(self):
        for row in self.ds:
            yield self._row_to_item(row)


class ASRAlignmentCollator:
    """
    Same shape as SpeechSFTCollator. Different in that for Stage 1 the target
    text is the ASR transcript of the input audio, not a chatbot response.
    Kept as a separate class so it is obvious which stage you are in.
    """
    def __init__(self, whisper_feature_extractor, gemma_tokenizer,
                 max_target_len: int = 256,
                 instruction: str = "Transcribe the audio."):
        self.fx = whisper_feature_extractor
        self.tok = gemma_tokenizer
        self.max_target_len = max_target_len
        # Task prompt placed after the audio. Stage 1 is pure ASR, so every
        # example carries the same "transcribe" instruction. SpeechLM embeds
        # this into the user turn; keep it identical at train and eval time.
        self.instruction = instruction
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token

    def __call__(self, batch):
        audios = [b["audio_array"] for b in batch]
        # Append <end_of_turn> so the model learns to end its turn cleanly.
        # The chat-template prefix in SpeechLM already supplies the single <bos>,
        # so we tokenize with add_special_tokens=False to avoid a stray <bos>
        # landing in the middle of the sequence.
        targets = [b["target_text"] + "<end_of_turn>" for b in batch]

        feats = self.fx(
            audios, sampling_rate=16000,
            return_tensors="pt", return_attention_mask=False,
        )
        input_features = feats.input_features

        tgt = self.tok(
            targets, padding=True, truncation=True,
            max_length=self.max_target_len, return_tensors="pt",
            add_special_tokens=False,
        )
        labels = tgt.input_ids.clone()
        labels[tgt.attention_mask == 0] = -100

        return {
            "input_features": input_features,
            "target_ids": tgt.input_ids,
            "labels": labels,
            "target_mask": tgt.attention_mask,
            "instruction": self.instruction,
        }
