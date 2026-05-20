# NeurIPS paper plan: Bangla Speech-to-Speech via Cross-Lingual Speech LLM

## The one-line pitch

We build the first open Bangla speech-to-speech assistant by attaching a Whisper-based speech encoder to Gemma 3 via a Q-Former adapter, training on English speech-instruction data, and transferring to Bangla with a small amount of paired audio.

## Why a reviewer should care

Most omni / S2S models are English (or English plus Mandarin). Low-resource languages like Bangla (250M+ speakers) have no good speech LLMs because the public training data does not exist. Codec-based approaches need thousands of hours of paired Bangla speech which we do not have. Cascaded pipelines (ASR plus LLM plus TTS) lose paralinguistic information and have high latency.

Our contribution is a recipe that works with the data that does exist: large English speech-instruction data, modest Bangla ASR data, and a small Bangla TTS corpus. We show that the bridge between a frozen Whisper and a frozen Gemma can be transferred across languages, while a community Bangla TTS handles the output side.

## Concrete contributions

1. **Architecture.** Whisper encoder (frozen) + Q-Former adapter (trained) + Gemma 3 (LoRA) + headless VITS conditioned on Gemma hidden states (trained). End-to-end differentiable except Whisper.
2. **Training recipe.** Three-stage curriculum:
   - Stage 1: Speech-text alignment on LibriSpeech (English ASR objective).
   - Stage 2: Speech instruction tuning on VoiceAssistant-400K (English).
   - Stage 3: Bangla transfer with paired ASR data plus headless-VITS fine-tune on Bangla TTS data.
3. **Empirical findings.** Show that the Q-Former bridge transfers across languages despite being trained only on English, because Whisper and Gemma both already process Bangla; only the seam needs to learn.
4. **Open release.** Code, three-stage checkpoints, evaluation suite, and a small Bangla speech-instruction test set we author.

## Related work bucket (cover in two paragraphs)

- **Speech LLMs**: LLaMA-Omni, Mini-Omni 1 and 2, Moshi (Kyutai), Qwen2-Audio, Qwen2.5-Omni, SALMONN, BLSP, Gemma 3n.
- **Multimodal adapters**: BLIP-2 Q-Former, LLaVA projector, SpeechVerse.
- **Low-resource speech**: IndicWhisper, AI4Bharat IndicTTS, Bengali ASR corpora (Shrutilipi, OpenSLR 53).
- **Cross-lingual transfer**: prompt-only transfer, cross-lingual SFT.

## Method section structure

1. Notation and pipeline overview (one figure: the four box diagram).
2. Whisper encoder details (we use HuggingFace `openai/whisper-large-v3`).
3. Q-Former bridge: 64 to 128 learnable queries cross-attend to Whisper frames, output dim matches Gemma hidden size, six layers in our main config.
4. Gemma backbone (LoRA on all linear projections, 4-bit base in NF4).
5. Headless VITS (text encoder removed, conditioned on Gemma hidden states via a 3-layer projector to (x, m_p, logs_p, x_mask)).
6. Three-stage curriculum with objectives written out (cross-entropy LM loss for Stages 1 and 2; VITS reconstruction plus duration plus adversarial plus an alignment loss in Stage 3).

## Datasets

| Stage | Dataset | Size | Used for |
| ----- | ------- | ---- | -------- |
| 1 | LibriSpeech (clean, 100 plus 360 hours) | 460h | Speech-text alignment, English |
| 2 | VoiceAssistant-400K | 400k pairs | Speech instruction following, English |
| 3a | OpenSLR 53 Bangla, Shrutilipi Bangla | ~1500h | Bangla ASR transfer |
| 3b | Bangla VITS community corpus | ~50h | Bangla TTS warm start |
| Eval | Held-out Bangla speech-instruct (we collect ~500) | 500 | Reported test set |

## Experiments and tables

**Table 1**: English speech-instruction performance vs Mini-Omni, LLaMA-Omni, cascade baseline. Metrics: GPT-4 judge win rate, WER on ASR-style queries, latency.

**Table 2**: Cross-lingual transfer. Bangla speech-instruction quality with and without Stage 3 Bangla data; with and without LoRA refresh on Bangla.

**Table 3**: Ablations on the Q-Former (queries 32 vs 64 vs 128; layers 2 vs 4 vs 6).

**Table 4**: Ablations on the curriculum (skip Stage 1; skip Stage 2; full).

**Table 5**: Audio output quality on the Bangla TTS task. MOS scores from native speakers, MCD, RTF.

**Figure 1**: pipeline diagram.

**Figure 2**: training loss curves across stages.

**Figure 3**: attention maps from the Q-Former showing which audio frames each query focuses on.

## Evaluation protocol

- **Automatic**: Whisper-based WER for ASR comparison, GPT-4 judge for response quality, perplexity on held-out, latency in milliseconds for first token and full response.
- **Human**: 10 native Bangla speakers rate 50 samples on naturalness, accuracy, and overall preference vs cascade baseline.
- **Reproducibility**: three seeds, mean and std reported in every cell.

## What you must do to be NeurIPS-worthy

1. A clean, novel **claim** beyond "we built a Bangla version". The cross-lingual transfer angle is your claim. Phrase it as "the audio-text adapter is language-portable when the encoder and decoder are already multilingual".
2. **Strong baselines.** Cascade with IndicWhisper plus Aya Expanse plus IndicTTS. Be honest, often this baseline is competitive on quality but loses on latency and paralinguistic understanding.
3. **Ablations.** At minimum the Q-Former and the curriculum. Reviewers love ablation tables.
4. **Human eval** on Bangla. This is the single most differentiating signal in a low-resource paper.
5. **Open release** with frozen checkpoints. NeurIPS reviewers reward releases.

## What to write last (the abstract)

Hold the abstract until everything works. Then write three sentences: problem (low-resource S2S), method (cross-lingual Q-Former bridge + headless VITS), result (matches or beats cascade on quality, beats it on latency, with human eval).
