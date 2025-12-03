from typing import Optional

import torch


class MLPProjectionHead(torch.nn.Module):
    def __init__(self, input_dim: int, proj_dim: int = 256):
        super().__init__()
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(input_dim, input_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(input_dim, proj_dim)
        )

    def forward(self, x):
        return self.mlp(x)

class AttentionPooling(torch.nn.Module):
    def __init__(self, hidden_size, num_heads=8):
        super().__init__()

        self.query = torch.nn.Parameter(torch.randn(1, 1, hidden_size) * 0.01)  # learnable query vector
        self.attn = torch.nn.MultiheadAttention(hidden_size, num_heads=num_heads, batch_first=True)

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:  # (B * chunks (or B), seq_len, hidden_size) -> (B * chunks (or B), hidden_size)
        assert x.dim() == 3, f"Input tensor must be 3D (B * chunks (or B), seq_len, hidden_size), but got {x.dim()}D."

        query = self.query.expand(x.size(0), 1, -1)  # (B * chunks (or B), 1, hidden_size)
        if attention_mask is not None:
            # expect transformers attention mask: True -> valid, False -> padding
            assert attention_mask.shape == (x.size(0), x.size(1)), f"Expected attention_mask shape {(x.size(0), x.size(1))}, but got {attention_mask.shape}."
            # convert to key_padding_mask: True -> padding, False -> valid
            key_padding_mask = ~attention_mask.to(torch.bool)
            all_pad_mask = key_padding_mask.all(dim=1)
            if all_pad_mask.any():
                key_padding_mask[all_pad_mask, 0] = False  # ensure at least one valid token
            pooled, _ = self.attn(query, x, x, key_padding_mask=key_padding_mask)   # (B * chunks (or B), 1, hidden_size)
        else:
            pooled, _ = self.attn(query, x, x)

        return pooled.squeeze(1) # (B * chunks, hidden_size)
