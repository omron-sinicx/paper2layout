import torch

from .components import MLPProjectionHead
from .dit import DiTMultiEncoder, DiTSingleEncoder


def _build_encoder(model_name: str, num_chunks: int = 1):
    """Helper function to build the encoder based on the model name and number of chunks."""
    if num_chunks > 1:
        if "dit" in model_name.lower():
            return DiTMultiEncoder(model_name=model_name, num_chunks=num_chunks)
        else:
            raise ValueError(f"Unsupported model name: {model_name}. Must contain 'dit'.")
    elif num_chunks == 1:
        if "dit" in model_name.lower():
            return DiTSingleEncoder(model_name=model_name)
        else:
            raise ValueError(f"Unsupported model name: {model_name}. Must contain 'dit'.")
    else:
        raise ValueError(f"Invalid number of chunks: {num_chunks}. Must be 1 or greater than 1.")

class DualEncoder(torch.nn.Module):
    def __init__(self, paper_encoder_name: str, poster_encoder_name: str, num_chunks: int = 8, proj_dim=256, paper_type: str = "documents", poster_type: str = "layout"):
        super().__init__()
        self.paper_encoder_name = paper_encoder_name
        self.poster_encoder_name = poster_encoder_name
        self.paper_type = paper_type
        self.poster_type = poster_type

        self.paper_encoder = _build_encoder(
            model_name=paper_encoder_name,
            num_chunks=num_chunks, # Number of chunks for paper pages, figures, or tabs (e.g., 8 for multi-page papers)
        )
        self.poster_encoder = _build_encoder(
            model_name=poster_encoder_name,
            num_chunks=1,  # Poster or poster layout is usually a single image
        )

        self.paper_projection = MLPProjectionHead(input_dim=self.paper_encoder.hidden_size, proj_dim=proj_dim)
        self.poster_projection = MLPProjectionHead(input_dim=self.poster_encoder.hidden_size, proj_dim=proj_dim)

    def forward(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        paper_pixel_values = batch["image"][f"paper_{self.paper_type}"]
        poster_pixel_values = batch["image"][f"poster_{self.poster_type}"]

        if "dit" in self.paper_encoder_name.lower():
            paper_embeddings = self.paper_encoder(pixel_values=paper_pixel_values)  # (B, D)
        else:
            raise ValueError(f"Unsupported paper encoder: {self.paper_encoder_name}. Must contain 'dit', 'layoutlmv3', or 'deberta'.")
        poster_embeddings = self.poster_encoder(poster_pixel_values)  # (B, D)

        paper_proj = self.paper_projection(paper_embeddings)  # (B, proj_dim)
        poster_proj = self.poster_projection(poster_embeddings)  # (B, proj_dim)

        return paper_proj, poster_proj
