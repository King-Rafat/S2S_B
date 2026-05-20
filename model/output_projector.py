"""
Output projector.

Gemma gives us hidden states (B, T_seq, D_gemma). VITS originally got its
conditioning from a text encoder which output:
    - x:      (B, C_text, T_text)   the per-phoneme content features
    - m_p:    (B, C_text, T_text)   prior mean (used by the flow)
    - logs_p: (B, C_text, T_text)   prior log std (used by the flow)
    - x_mask: (B, 1, T_text)        valid positions

We are removing the text encoder entirely. So this module's job is to take a
slice of Gemma's hidden states (the ones representing the response, not the
audio prefix) and produce something that VITS can use in place of x, m_p, logs_p.

The trick: VITS expects channels-first (B, C, T) tensors. Gemma is
batch-first sequences (B, T, D). We project then transpose.

We also produce a duration-friendly per-frame conditioning. VITS will run its
duration predictor over this and stretch each frame appropriately.
"""
import torch
import torch.nn as nn


class OutputProjector(nn.Module):
    def __init__(
        self,
        input_dim: int = 2304,         # Gemma hidden size
        hidden_dim: int = 1024,
        vits_text_dim: int = 192,      # VITS prior channel count
        num_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.vits_text_dim = vits_text_dim

        # Shared trunk, then three heads (x, m_p, logs_p).
        layers = []
        prev = input_dim
        for _ in range(num_layers - 1):
            layers += [
                nn.Linear(prev, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ]
            prev = hidden_dim
        self.trunk = nn.Sequential(*layers)

        # Three heads: content x, prior mean m_p, prior log std logs_p.
        # In standard VITS, the text encoder outputs all three; we mirror that.
        self.head_x = nn.Linear(prev, vits_text_dim)
        self.head_m = nn.Linear(prev, vits_text_dim)
        self.head_logs = nn.Linear(prev, vits_text_dim)

    def forward(
        self,
        gemma_hidden: torch.Tensor,
        valid_mask: torch.Tensor = None,
    ):
        """
        gemma_hidden: (B, T_resp, D_gemma) sliced to the response region only
        valid_mask:   (B, T_resp) bool, True where valid
        returns:
            x:      (B, vits_text_dim, T_resp)
            m_p:    (B, vits_text_dim, T_resp)
            logs_p: (B, vits_text_dim, T_resp)
            x_mask: (B, 1, T_resp) float, 1.0 where valid, 0.0 where padded
        """
        h = self.trunk(gemma_hidden)            # (B, T_resp, hidden_dim)
        x = self.head_x(h)                      # (B, T_resp, vits_text_dim)
        m_p = self.head_m(h)
        logs_p = self.head_logs(h)

        # Channels-first as VITS expects
        x = x.transpose(1, 2).contiguous()
        m_p = m_p.transpose(1, 2).contiguous()
        logs_p = logs_p.transpose(1, 2).contiguous()

        if valid_mask is None:
            x_mask = torch.ones(
                gemma_hidden.size(0), 1, gemma_hidden.size(1),
                device=gemma_hidden.device, dtype=gemma_hidden.dtype,
            )
        else:
            x_mask = valid_mask.unsqueeze(1).to(gemma_hidden.dtype)

        # Apply mask so padded positions are zero (VITS multiplies by mask anyway,
        # but keeping it clean here helps debugging).
        x = x * x_mask
        m_p = m_p * x_mask
        logs_p = logs_p * x_mask

        return x, m_p, logs_p, x_mask

    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
