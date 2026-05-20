# Prompt: walk me through every file in this project

Paste the block below into a new chat. If the chat truncates or runs out of room, ask it to "continue from file N" where N is the next file in the list.

---

I am building a Bangla speech-to-speech model. The pipeline is:

```
audio in
  -> Whisper encoder (frozen, HuggingFace)
  -> Q-Former bridge (trainable, BLIP-2 style, 64 to 128 learned queries)
  -> Gemma 3 LLM (4-bit base + LoRA via PEFT)
  -> Output projector (trainable)
  -> Headless VITS (trainable, warm started from a Bangla VITS)
  -> audio out
```

The project folder is the one you have file access to. Read each file's actual contents before writing about it. Do not invent code that is not there.

For every file below, produce an explanation following these rules.

## Style rules

- Explain like you are teaching a smart kid who knows Python but not deep learning jargon. Use mental pictures and analogies where they help.
- Do NOT use em dashes anywhere in your output.
- Prose over bullet lists. Use lists only when a list is genuinely the right shape.
- Show tensor shapes inline as `(B, T, D)` annotations whenever you mention a tensor.
- Keep the tone friendly and direct.

## For each file, cover these eight things

1. **One-line purpose.** What this file is for, in 12 words or less.
2. **Where it fits.** Which arrow in the pipeline diagram above it implements.
3. **The key idea.** The central trick the file is built around, in one paragraph.
4. **Code walkthrough.** Pick the 2 to 4 most important code chunks. Paste them verbatim. Annotate every meaningful line with shape annotations and a plain-English comment explaining what the line does and why it has to be that way.
5. **Training vs inference.** If the file behaves differently in train and inference, explain both. If not, say so explicitly.
6. **Design choices.** For each non-obvious hyperparameter or architectural decision (e.g. Q-Former layers, LoRA target modules, freeze settings), say what the tradeoff is and why this choice was made.
7. **One mental picture.** A one-paragraph analogy or visualization the reader can hold in their head about this file.
8. **Watch out for.** Likely bugs, shape mismatches, things future-me will trip on, or improvements worth trying.

## Files to explain, in this order

1. `config.py`
2. `model/audio_encoder.py`
3. `model/qformer.py`
4. `model/gemma_backbone.py`
5. `model/output_projector.py`
6. `model/headless_vits.py`
7. `model/s2s_duplex.py`
8. `data/voiceassistant.py`
9. `data/librispeech_asr.py`
10. `training/speech_lm.py`
11. `training/train_stage1_alignment.py`
12. `training/train_stage2_instruct.py`
13. `test_shapes.py`

## After all 13 file explanations

End your response with three short sections.

**(a) Trainable parameter map.** A small table mapping each file to which trainable parameters it contributes (Q-Former weights, LoRA, projector, VITS, learned tokens like `speech_end`, etc).

**(b) What is NOT covered yet.** List the missing pieces the project still needs (VITS reference modules, Stage 3 Bangla transfer script, evaluation harness, etc).

**(c) Suggested reading order.** If I want to understand the whole system top to bottom, in what order should I read the files I just got explained?

## Example of the style I want

For reference, here is the kind of code walkthrough I want for one chunk:

> Open `training/speech_lm.py` and find `SpeechLM.forward`. Here is the relevant chunk with the line meanings.
>
> ```python
> # 1. Speech encoding side. Whisper + Q-Former produce 64 soft tokens
> soft = self.encode_speech(input_features=input_features)        # (B, Q, D_gemma)
> speech_end = self.speech_end.expand(B, -1, -1)                  # (B, 1, D_gemma) learned separator
> speech_prefix = torch.cat([soft, speech_end], dim=1)            # (B, Q+1, D_gemma)
> ```
>
> The Q-Former turns the long Whisper output into a compact set of `Q` tokens (64 in the default config). We then tack on one learned `speech_end` token so Gemma has a clear marker for "audio just ended, text begins now". After concat we have a fixed-length speech prefix of shape `(B, Q+1, D_gemma)` ready to feed Gemma.

That is the bar. Code chunk, shape annotations, plain-English explanation of why each line exists.

Go file by file in order. Take as much room as you need.
