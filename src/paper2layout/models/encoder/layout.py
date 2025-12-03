from typing import Optional

import torch

from paper2layout.utils.const import ID2LABEL_SCIPOSTGEN_LAYOUT, MAX_BBOX_SIZE

from .components import AttentionPooling


class Embedder(torch.nn.Module):
    def __init__(self, hidden_size: int, embedding_size: int = 256):
        super().__init__()
        self.num_categories = len(ID2LABEL_SCIPOSTGEN_LAYOUT) + 1 # +1 for the padding category
        self.max_bbox_size = MAX_BBOX_SIZE + 1  # +1 for the padding bbox

        # Embeddings from category indices & bboxes to embeddings
        self.category_embedding = torch.nn.Embedding(self.num_categories, embedding_size, padding_idx=0)
        self.x0_embedding = torch.nn.Embedding(self.max_bbox_size, embedding_size, padding_idx=0)
        self.y0_embedding = torch.nn.Embedding(self.max_bbox_size, embedding_size, padding_idx=0)
        self.x1_embedding = torch.nn.Embedding(self.max_bbox_size, embedding_size, padding_idx=0)
        self.y1_embedding = torch.nn.Embedding(self.max_bbox_size, embedding_size, padding_idx=0)

        # Fusion layer to combine embeddings
        self.fusion_layer = torch.nn.Sequential(
            torch.nn.Linear(embedding_size * 5, hidden_size),
            torch.nn.LayerNorm(hidden_size),
        )
        torch.nn.init.normal_(self.fusion_layer[0].weight, mean=0.0, std=0.02)
        torch.nn.init.zeros_(self.fusion_layer[0].bias)

    def forward(self, categories: torch.Tensor, bboxes: torch.Tensor) -> torch.Tensor:
        assert categories.dtype == torch.long, "category must be integer"
        assert bboxes.dtype == torch.long, "bbox must be integer"
        bboxes = bboxes.clamp(0, MAX_BBOX_SIZE - 1)

        category_embeddings = self.category_embedding(categories)  # (B, num_layouts, hidden_size)
        x0_embeddings = self.x0_embedding(bboxes[:, :, 0])  # (B, num_layouts, hidden_size)
        y0_embeddings = self.y0_embedding(bboxes[:, :, 1])  # (B, num_layouts, hidden_size)
        x1_embeddings = self.x1_embedding(bboxes[:, :, 2])  # (B, num_layouts, hidden_size)
        y1_embeddings = self.y1_embedding(bboxes[:, :, 3])  # (B, num_layouts, hidden_size)

        merged_embeddings = torch.cat(
            (category_embeddings, x0_embeddings, y0_embeddings, x1_embeddings, y1_embeddings), dim=-1
        )   # (B, num_layouts, hidden_size * 5)
        merged_embeddings = self.fusion_layer(merged_embeddings)  # (B, num_layouts, hidden_size)
        return merged_embeddings

class LayoutBBoxEncoder(torch.nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        encoder_layer =  torch.nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=8,
            dim_feedforward=hidden_size,
            dropout=0.1,
            batch_first=True,
        )
        self.transformer_encoder = torch.nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.pooling = AttentionPooling(hidden_size)

    def forward(self, merged_embeddings: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward pass for the layout encoder.

        Args:
            merged_embeddings (torch.Tensor): Tensor of shape (B, num_layouts, hidden_size) after fusion layer.
            attention_mask (Optional[torch.Tensor]): Optional attention mask of shape (B, num_layouts), where 1 indicates valid tokens and 0 indicates padding.

        Returns:
            torch.Tensor: Encoded layout features of shape (B, hidden_size).
        """
        merged_embeddings = self.transformer_encoder(merged_embeddings)
        pooled = self.pooling(merged_embeddings, attention_mask)  # (B, hidden_size)
        return pooled
