"""
Q-Former bridge.

The audio encoder gives us a long sequence of audio frames, maybe 1500 of them
for a 30 second clip. Gemma cannot eat that many extra tokens efficiently and
the audio frames are not in Gemma's embedding space anyway.

The Q-Former is a small Transformer with a fixed pool of learned 'query' tokens
(typically 32 to 128 of them). Each layer the queries cross-attend to the audio
features and pull out what they need. After a few layers, the queries summarize
the whole audio clip into a compact set of soft tokens, projected to Gemma's
embedding dimension.

Think of it like this: imagine 64 little notebooks. Each notebook has been
trained to listen for a specific kind of thing in audio (pitch, speaker
identity, words, emotion, etc). They listen to your whole audio clip and write
down a short note. Then we hand those 64 notes to Gemma as if they were extra
input tokens.

Input:  audio_features (B, T_audio_frames, D_audio)
Output: soft_tokens     (B, num_queries, D_gemma)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class QFormerLayer(nn.Module):
    """One Q-Former layer: self-attn over queries, cross-attn from queries to audio, FFN."""

    def __init__(self, hidden_size: int, num_heads: int, intermediate_size: int,
                 audio_feature_dim: int, dropout: float = 0.1):
        super().__init__()
        # Self attention over queries
        self.self_attn = nn.MultiheadAttention(
            hidden_size, num_heads, dropout=dropout, batch_first=True
        )
        self.self_attn_norm = nn.LayerNorm(hidden_size)

        # Cross attention: queries attend to audio features
        # We project audio to hidden_size so K and V live in the same space as Q.
        self.audio_proj = nn.Linear(audio_feature_dim, hidden_size)
        self.cross_attn = nn.MultiheadAttention(
            hidden_size, num_heads, dropout=dropout, batch_first=True
        )
        self.cross_attn_norm = nn.LayerNorm(hidden_size)

        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, intermediate_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(intermediate_size, hidden_size),
            nn.Dropout(dropout),
        )
        self.ffn_norm = nn.LayerNorm(hidden_size)

    def forward(self, queries: torch.Tensor, audio_features: torch.Tensor,
                audio_mask: torch.Tensor = None) -> torch.Tensor:
        # Self attention block (queries talking to each other)
        residual = queries
        q = self.self_attn_norm(queries)
        q_out, _ = self.self_attn(q, q, q, need_weights=False)
        queries = residual + q_out

        # Cross attention block (queries reading from audio)
        residual = queries
        q = self.cross_attn_norm(queries)
        kv = self.audio_proj(audio_features)
        # MultiheadAttention key_padding_mask wants True for padded positions
        x_out, _ = self.cross_attn(
            q, kv, kv,
            key_padding_mask=audio_mask,
            need_weights=False,
        )
        queries = residual + x_out

        # FFN block
        residual = queries
        queries = residual + self.ffn(self.ffn_norm(queries))
        return queries


class QFormerBridge(nn.Module):
    """
    Bridges audio features to Gemma input embedding space.

    Args:
        num_queries:        how many soft tokens we hand to Gemma
        hidden_size:        internal width of the Q-Former
        num_layers:         depth of the Q-Former
        num_heads:          attention heads
        intermediate_size:  FFN intermediate width
        audio_feature_dim:  must match the audio encoder hidden size
        output_dim:         must match Gemma input embed dim
        dropout:            dropout rate
    """

    def __init__(
        self,
        num_queries: int = 64,
        hidden_size: int = 768,
        num_layers: int = 4,
        num_heads: int = 12,
        intermediate_size: int = 3072,
        audio_feature_dim: int = 1280,
        output_dim: int = 2304,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_queries = num_queries
        self.hidden_size = hidden_size
        self.output_dim = output_dim

        # The learned query tokens. These are the heart of the Q-Former.
        # Shape: (1, num_queries, hidden_size). Broadcast over batch at runtime.
        self.queries = nn.Parameter(torch.randn(1, num_queries, hidden_size) * 0.02)

        # Optional learned positional encoding for queries (helps stability)
        self.query_pos = nn.Parameter(torch.zeros(1, num_queries, hidden_size))

        self.layers = nn.ModuleList([
            QFormerLayer(
                hidden_size=hidden_size,
                num_heads=num_heads,
                intermediate_size=intermediate_size,
                audio_feature_dim=audio_feature_dim,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(hidden_size)
        # Project from Q-Former hidden size up to Gemma embed dim
        self.output_proj = nn.Linear(hidden_size, output_dim)

    def forward(
        self,
        audio_features: torch.Tensor,
        audio_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        audio_features: (B, T_audio_frames, D_audio)
        audio_mask:     (B, T_audio_frames) bool, True for padded positions
        returns:        (B, num_queries, output_dim) soft tokens for Gemma
        """
        B = audio_features.size(0)
        queries = self.queries.expand(B, -1, -1) + self.query_pos

        for layer in self.layers:
            queries = layer(queries, audio_features, audio_mask=audio_mask)

        queries = self.final_norm(queries)
        soft_tokens = self.output_proj(queries)
        return soft_tokens

    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
