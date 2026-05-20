"""
Shape verification.

This script does not need real audio, real models loaded, or any data. It just
constructs each module with the right config dims and pushes fake tensors through
to confirm every shape lines up.

If this passes, your wiring is correct end to end. The next step is to actually
load Whisper, Gemma, and a Bangla VITS checkpoint, and run a real forward pass.

Run:
    python test_shapes.py --tier consumer
"""
import argparse
import torch
import torch.nn as nn

from config import build_config


def fake_qformer_test(cfg):
    print("\n[Q-Former]")
    from model.qformer import QFormerBridge
    qf = QFormerBridge(
        num_queries=cfg.qformer.num_queries,
        hidden_size=cfg.qformer.hidden_size,
        num_layers=cfg.qformer.num_layers,
        num_heads=cfg.qformer.num_heads,
        intermediate_size=cfg.qformer.intermediate_size,
        audio_feature_dim=cfg.qformer.audio_feature_dim,
        output_dim=cfg.qformer.output_dim,
        dropout=cfg.qformer.dropout,
    )
    fake_audio_feats = torch.randn(2, 1500, cfg.qformer.audio_feature_dim)  # 30s of whisper frames
    out = qf(fake_audio_feats)
    print(f"  in:  {tuple(fake_audio_feats.shape)}")
    print(f"  out: {tuple(out.shape)}  expected ({2}, {cfg.qformer.num_queries}, {cfg.qformer.output_dim})")
    assert out.shape == (2, cfg.qformer.num_queries, cfg.qformer.output_dim)
    print(f"  trainable params: {qf.num_trainable_params():,}")


def fake_projector_test(cfg):
    print("\n[Output Projector]")
    from model.output_projector import OutputProjector
    proj = OutputProjector(
        input_dim=cfg.projector.input_dim,
        hidden_dim=cfg.projector.hidden_dim,
        vits_text_dim=cfg.projector.vits_text_dim,
        num_layers=cfg.projector.num_layers,
        dropout=cfg.projector.dropout,
    )
    fake_gemma_hidden = torch.randn(2, 50, cfg.projector.input_dim)  # 50 response tokens
    x, m_p, logs_p, x_mask = proj(fake_gemma_hidden)
    print(f"  in:     {tuple(fake_gemma_hidden.shape)}")
    print(f"  x:      {tuple(x.shape)}")
    print(f"  m_p:    {tuple(m_p.shape)}")
    print(f"  logs_p: {tuple(logs_p.shape)}")
    print(f"  x_mask: {tuple(x_mask.shape)}")
    assert x.shape == (2, cfg.projector.vits_text_dim, 50)
    assert m_p.shape == (2, cfg.projector.vits_text_dim, 50)
    assert logs_p.shape == (2, cfg.projector.vits_text_dim, 50)
    assert x_mask.shape == (2, 1, 50)
    print(f"  trainable params: {proj.num_trainable_params():,}")


def fake_pipeline_test(cfg):
    """Stub-only test that wires Q-Former + Projector together with fake Gemma in the middle."""
    print("\n[Q-Former -> fake Gemma -> Projector chain]")
    from model.qformer import QFormerBridge
    from model.output_projector import OutputProjector

    qf = QFormerBridge(
        num_queries=cfg.qformer.num_queries,
        hidden_size=cfg.qformer.hidden_size,
        num_layers=cfg.qformer.num_layers,
        num_heads=cfg.qformer.num_heads,
        intermediate_size=cfg.qformer.intermediate_size,
        audio_feature_dim=cfg.qformer.audio_feature_dim,
        output_dim=cfg.qformer.output_dim,
        dropout=cfg.qformer.dropout,
    )
    proj = OutputProjector(
        input_dim=cfg.projector.input_dim,
        hidden_dim=cfg.projector.hidden_dim,
        vits_text_dim=cfg.projector.vits_text_dim,
        num_layers=cfg.projector.num_layers,
        dropout=cfg.projector.dropout,
    )

    # Stand in for Gemma: same input and output dim, identity-ish.
    fake_gemma = nn.Sequential(
        nn.Linear(cfg.gemma.hidden_size, cfg.gemma.hidden_size),
        nn.GELU(),
        nn.Linear(cfg.gemma.hidden_size, cfg.gemma.hidden_size),
    )

    audio_feats = torch.randn(2, 1500, cfg.qformer.audio_feature_dim)
    soft = qf(audio_feats)                          # (B, Q, D_gemma)
    print(f"  Q-Former -> soft:        {tuple(soft.shape)}")
    gemma_h = fake_gemma(soft)                      # (B, Q, D_gemma)
    print(f"  fake Gemma -> hidden:    {tuple(gemma_h.shape)}")
    x, m_p, logs_p, x_mask = proj(gemma_h)
    print(f"  Projector -> x:          {tuple(x.shape)}")
    print(f"  Projector -> m_p:        {tuple(m_p.shape)}")
    print(f"  Projector -> x_mask:     {tuple(x_mask.shape)}")
    print("  Chain shapes line up correctly.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="consumer", choices=["tiny", "consumer", "single_a100", "cluster"])
    args = ap.parse_args()

    cfg = build_config(args.tier)
    print(f"\n=== Shape test for tier: {args.tier} ===")
    print(f"Gemma:  {cfg.gemma.model_id} (hidden={cfg.gemma.hidden_size})")
    print(f"Audio:  {cfg.audio_encoder.model_id} (hidden={cfg.audio_encoder.hidden_size})")
    print(f"Q-Former queries: {cfg.qformer.num_queries}")

    fake_qformer_test(cfg)
    fake_projector_test(cfg)
    fake_pipeline_test(cfg)

    print("\nAll shape checks passed. Wiring looks good.")
    print("Next step: actually load Whisper + Gemma + Bangla VITS checkpoint and run a real forward pass.")


if __name__ == "__main__":
    main()
