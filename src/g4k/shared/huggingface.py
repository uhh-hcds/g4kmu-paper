"""Huggingface Datasets Handler."""

from typing import Any

from datasets import Dataset


class HuggingfaceDatasetHandler:
    """Handler for Huggingface Datasets."""

    def __init__(
        self, dataset_name: str, dataset: dict | list, dataset_split: str = "train"
    ) -> None:
        self.dataset_name = dataset_name
        self.dataset = self.transform_to_dataset(dataset)
        self.dataset_split = dataset_split

    def transform_to_dataset(self, dataset: dict | list | Any) -> Dataset:
        """Transform the data to a Huggingface Dataset."""
        if isinstance(dataset, list):
            return Dataset.from_list(dataset)
        elif isinstance(dataset, dict):
            return Dataset.from_dict(dataset)
        else:
            raise ValueError("Dataset must be a list or a dictionary.")

    def push_to_hf(self, private: bool = True, **kwargs: Any) -> None:
        """Push the dataset to the Huggingface Hub."""
        self.dataset.push_to_hub(
            repo_id=self.dataset_name, split=self.dataset_split, private=private, **kwargs
        )
