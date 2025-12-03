from typing import Callable, Optional

from torch.utils.data import DataLoader, Dataset, Sampler


class BaseDataLoader(DataLoader):
    def __init__(self, dataset: Dataset, batch_size: int, collate_fn: Callable, shuffle: bool = False, num_workers: int = 4, sampler: Optional[Sampler] = None):
        """Initialize the base data loader.

        Args:
            dataset: The dataset to load.
            batch_size (int): Number of samples per batch.
            collate_fn (Callable): Function to collate samples into a batch.
            shuffle (bool): Whether to shuffle the dataset at every epoch.
            num_workers (int): Number of subprocesses to use for data loading.
            sampler (Optional[Sampler]): Optional sampler for data loading.
        """
        self.dataset = dataset
        self.batch_size = batch_size
        self.collate_fn = collate_fn
        self.sampler = sampler
        self.num_workers = num_workers

        if self.sampler is not None:
            self.shuffle = False
        else:
            self.shuffle = shuffle

        super().__init__(
            dataset=self.dataset,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn,
            sampler=self.sampler,
            pin_memory=True,
        )
