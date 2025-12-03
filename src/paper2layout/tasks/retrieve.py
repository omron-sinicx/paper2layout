import pickle
from pathlib import Path

import faiss
import numpy as np
import torch

from paper2layout.models import DualEncoder


class LayoutRetrieverBase:
    def __init__(self, vector_store_dir: Path):
        index_path = vector_store_dir / "vectors.faiss"
        ids_path = vector_store_dir / "vectors.pkl"
        self.index = faiss.read_index(str(index_path))
        with open(ids_path, "rb") as f:
            self.example_ids = pickle.load(f)

    def retrieve_top_k(self, query_vector: np.ndarray, top_k: int) -> list[list[str]]:
        raise NotImplementedError("This method should be implemented in subclasses.")

    def retrieve_bottom_k(self, query_vector: np.ndarray, bottom_k: int) -> list[list[str]]:
        raise NotImplementedError("This method should be implemented in subclasses.")



class LayoutRetrieverEmbedding(LayoutRetrieverBase):
    def __init__(
            self,
            vector_store_dir: Path,
            encoder_path: Path = None,
            paper_encoder_name: str = "microsoft/dit-base",
            poster_encoder_name: str = "microsoft/dit-base",
            num_chunks: int = 8,
            device: str = "cpu",
            task: str = "paper2layout", # "paper2layout", "paper2layout", "layout2layout", "poster2poster", "figure2layout", "figure2poster", "table2layout", "table2poster"
    ):
        super().__init__(vector_store_dir)
        if encoder_path:
            self.encoder = DualEncoder(
                paper_encoder_name=paper_encoder_name,
                poster_encoder_name=poster_encoder_name,
                num_chunks=num_chunks,
                paper_type="documents" if task in ["paper2layout", "paper2layout"] else ("figures" if task in ["figure2layout", "figure2poster"] else "tables"),
                poster_type="layout" if task in ["paper2layout", "figure2layout", "table2layout", "layout2layout"] else "canvas",
            )
            self.encoder.eval()
            self.encoder.load_state_dict(torch.load(encoder_path, map_location=device), strict=True)
            self.encoder.to(device)

    def retrieve_top_k(self, query_vector: np.ndarray, top_k: int) -> list[list[str]]:
        """Retrieve layout example IDs based on the query."""
        if query_vector.ndim == 1:
            query_vector = query_vector[None, :]  # Ensure query_vector is 2D (1, D)
        query_vector = query_vector.astype("float32")
        faiss.normalize_L2(query_vector)

        _D, _I = self.index.search(query_vector, top_k)
        return [
            [self.example_ids[i] for i in row]
            for row in _I
        ]

    def retrieve_bottom_k(self, query_vector: np.ndarray, bottom_k: int) -> list[list[str]]:
        """Retrieve layout example IDs based on the query."""
        if query_vector.ndim == 1:
            query_vector = query_vector[None, :]  # Ensure query_vector is 2D (1, D)
        query_vector = query_vector.astype("float32")
        faiss.normalize_L2(query_vector)

        all_vectors = self.index.reconstruct_n(0, self.index.ntotal)
        all_vectors = np.array(all_vectors).astype("float32")

        cos_sims = np.dot(query_vector, all_vectors) # (B, N)

        result = []
        for cos_sim in cos_sims:
            indices = np.argsort(cos_sim)[:bottom_k]
            example_ids = [self.example_ids[i] for i in indices]
            result.append(example_ids)

        return result
