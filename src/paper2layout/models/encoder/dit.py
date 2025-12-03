import torch
from transformers import AutoConfig, AutoModel

from .components import AttentionPooling

DEFAULT_MODEL_NAME = "microsoft/dit-base"

class DiTEncoder(torch.nn.Module):
    def __init__(self, model_name=DEFAULT_MODEL_NAME, num_chunks=8):
        super().__init__()
        self.model_name = model_name
        config = AutoConfig.from_pretrained(model_name)
        config.output_hidden_states = False
        config.output_attentions = False  # Disable attention output for efficiency
        self.encoder = AutoModel.from_pretrained(model_name, config=config)
        self.num_chunks = num_chunks
        self.hidden_size = self.encoder.config.hidden_size

    def gradient_checkpointing_enable(self):
        """Enable gradient checkpointing for the encoder."""
        self.encoder.gradient_checkpointing_enable()

    def __repr__(self):
        return f"{self.__class__.__name__}(model_name={self.model_name}, num_chunks={self.num_chunks})"

    def forward(self):
        raise NotImplementedError("DiTEncoder is not implemented.")

# NOTE: encoder for paper pages, figs, or tabs
class DiTMultiEncoder(DiTEncoder):
    def __init__(self, model_name=DEFAULT_MODEL_NAME, num_chunks=8):
        super(DiTMultiEncoder, self).__init__(model_name=model_name, num_chunks=num_chunks)
        self.token_pooling = AttentionPooling(hidden_size=self.hidden_size)
        self.chunk_pooling = AttentionPooling(hidden_size=self.hidden_size)

    def encode_attention_pooling(self, pixel_values: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(pixel_values=pixel_values)

        # token-wise attention pooling
        patch_tokens = outputs.last_hidden_state  # (B * chunks, seq_len, hidden_size)
        token_pooled = self.token_pooling(x=patch_tokens)  # (B * chunks, hidden_size)
        token_pooled = token_pooled.view(-1, self.num_chunks, self.hidden_size)  # -> (B, chunks, hidden_size)

        # chunk-wise attention pooling
        chunk_pooled = self.chunk_pooling(token_pooled) # (B, hidden_size)
        return chunk_pooled

    def forward(self, pixel_values: torch.Tensor):
        """Forward pass for the DiT encoder.

        Args:
            pixel_values (torch.Tensor): Batch of pixel values for each image chunks.  # (B * chunks, 3, H, W)

        Returns:
            torch.Tensor: Pooled output embeddings for each chunks.
        """
        bs_and_cs = pixel_values.shape[0]
        assert bs_and_cs % self.num_chunks == 0, \
            f"Batch size {bs_and_cs} must be divisible by number of chunks {self.num_chunks}."
        embeddings = self.encode_attention_pooling(pixel_values)    # (B, hidden_size)
        return embeddings

# NOTE: encoder for poster or poster layout
class DiTSingleEncoder(DiTEncoder):
    def __init__(self, model_name=DEFAULT_MODEL_NAME, num_chunks=None):
        super(DiTSingleEncoder, self).__init__(model_name=model_name, num_chunks=num_chunks)
        self.token_pooling = AttentionPooling(hidden_size=self.hidden_size)

    def forward(self, pixel_values: torch.Tensor):
        """Forward pass for the DiT encoder.

        Args:
            pixel_values (torch.Tensor): Batch of pixel values for an image.  # (B, 3, H, W)

        Returns:
            torch.Tensor: Embeddings for each images.
        """
        outputs = self.encoder(pixel_values=pixel_values)
        patch_tokens = outputs.last_hidden_state  # (B, seq_len, hidden_size)
        embeddings = self.token_pooling(x=patch_tokens)  # (B, hidden_size)
        return embeddings
