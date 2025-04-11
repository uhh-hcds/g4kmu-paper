"""Enum for supported datasets."""

from enum import Enum

from g4k.datasets.base.dataset_interface import DatasetCollectionInterface
from g4k.datasets.finqa.finqa_qa import FinQADatasetCollection, FinQADatasetFineTuned
from g4k.datasets.tatqa.tatdqa_qa import TatQADatasetCollection


class Datasets(Enum):
    """Enum for supported Dataset methods."""

    FinQA = "G4KMU/finqa-german"
    TatQA = "G4KMU/flare-tatqa-german"
    FinQAFineTuned = "finqa-finetuned"

    def get_class(self) -> type[DatasetCollectionInterface]:
        """Get the class for the dataset method."""
        method_classes = {
            Datasets.FinQA: FinQADatasetCollection,
            Datasets.TatQA: TatQADatasetCollection,
            Datasets.FinQAFineTuned: FinQADatasetFineTuned,
        }

        return method_classes[self]
