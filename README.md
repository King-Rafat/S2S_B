# Bangla Speech to Speech (Q-Former + Gemma + Headless VITS)

Architecture skeleton for a Bangla speech to speech model that does NOT require codec token training. The trick is to bridge a frozen audio encoder to Gemma with a Q-Former, and condition a community Bangla VITS (with its text encoder removed) on Gemma's hidden states.

## The pipeline in plain words

```
[your speech]
    |
    v
Whisper encoder (frozen, listens, produces audio features)
    |
    v
Q-Former (trainable, summarizes audio into 32 to 128 soft tokens)
    |
    v
Gemma backbone (frozen base + LoRA, thinks in audio + text space)
    |
    v
Output projector (trainable, maps hidden states to VITS prior space)
    |
    v
Headless VITS (warm started from Bangla VITS, finetuned, makes waveform)
    |
    v
[reply speech]
```

## What each piece does

`audio_encoder.py` wraps Whisper (small / medium / large-v3 depending on tier). Frozen by default. Listens to your input audio and produces frame level features.

`qformer.py` is a small Transformer with a fixed pool of learned query tokens. Each layer the queries cross attend to audio features and pull out what they need. After a few layers the queries summarize the whole audio into a compact set of soft tokens, projected to Gemma embedding dimension.

`gemma_backbone.py` loads Gemma (2B or 9B) optionally in 4-bit and adds LoRA adapters on the attention projections. Eats soft tokens (and optional text prompt embeddings), returns hidden states.

`output_projector.py` maps Gemma hidden states into the space VITS expects from its (now removed) text encoder: x, m_p, logs_p, x_mask. Channels first as VITS wants.

`headless_vits.py` is VITS with the text encoder ripped off. Posterior encoder, flow, decoder, duration predictor all stay. Can warm start from a pretrained Bangla VITS checkpoint by skipping the text encoder weights.

`s2s_duplex.py` is the top level module that wires everything together. Has `forward_train` for training and `generate` for inference.

## Compute tiers

`config.py` exposes four presets that scale every dimension together. Pick by passing `--tier <name>`:

`tiny` for laptops, Colab free, Kaggle T4. Gemma 2B in 4-bit, whisper-small, tiny LoRA.

`consumer` for 24GB cards (3090, 4090). Gemma 2B in 4-bit, whisper-medium, moderate LoRA.

`single_a100` for one A100 / H100. Gemma 9B in 4-bit, whisper-large-v3, larger LoRA.

`cluster` for multi GPU. Gemma 9B in bf16, full finetune of Gemma and Whisper if you want, big LoRA.

## What is and is NOT in this skeleton

In: every module structure, shape contract, config plumbing, LoRA setup, warm start hooks, top level wiring, shape verification script.

Not in: the actual VITS reference modules (`PosteriorEncoder`, `Generator`, `ResidualCouplingBlock`, `StochasticDurationPredictor`, `commons`). Drop those into `model/vits_core/` from the official VITS repo at `https://github.com/jaywalnut310/vits` and the imports will resolve. We do this on purpose. VITS code is finicky and version specific. Easier to drop in the exact reference than rewrite.

Also not in: training loop, data pipeline, evaluation. Those come next.

## Setup

```
pip install -r requirements.txt
```

Drop VITS reference modules:

```
mkdir -p model/vits_core
# Copy modules.py, attentions.py, commons.py, transforms.py, models.py
# from the VITS repo into model/vits_core/
```

Grab a Bangla VITS checkpoint (community ones are on HF) and point `cfg.vits.pretrained_checkpoint` at it.

## Verify the wiring

Before loading any heavy models, sanity check that all tensor shapes line up:

```
python test_shapes.py --tier consumer
```

This builds the Q-Former and projector with config dims and pushes fake tensors through. If it passes, the contracts are correct.

## What comes next

After shape verification works:

1. Drop in `vits_core` and verify `HeadlessVITS` instantiates without warnings.
2. Load a Bangla VITS checkpoint, confirm warm start works.
3. Write the training loop: VITS losses (reconstruction L1, KL, mel, duration, adversarial) plus an alignment loss between projector output and a phoneme-aligned reference.
4. Build a Bangla speech dataset with paired (input audio, target audio) for response training.
5. Train Q-Former + projector + LoRA + VITS finetune end to end.

## Why this is the easy path

You are not training a codec language model. You are not collecting 7000 hours of audio. You are training three small bridges (Q-Former, projector, VITS finetune) and a tiny LoRA. Whisper already understands Bangla speech. Gemma already understands Bangla text. A community VITS already speaks Bangla. You are just teaching the seams to talk to each other.

50 to 200 hours of clean Bangla speech with paired text or paired response audio gets you a working demo. Real duplex (listen while talking) is not in scope here. This is fast turn taking, which feels conversational enough for a chatbot or assistant.
