"""Metrics for evaluating the performance of a model."""

import abc
from typing import Any

from langchain.evaluation import ExactMatchStringEvaluator


class Metric(abc.ABC):
    """Interface for a metric that can be used to evaluate the performance of a model."""

    @abc.abstractmethod
    def update(self, prediction: str, target: str) -> None:
        """Update the metric with a new prediction and target."""
        pass

    @abc.abstractmethod
    def compute(self) -> float:
        """Compute the final metric score over all examples added with update."""
        pass


class ExactMatchMetric(Metric):
    """Replacement because HF didn't work for me.. think about Interface/Baseclass for this."""

    def __init__(self) -> None:
        self.scores: list = []
        self.evaluator = ExactMatchStringEvaluator()

    def update(self, prediction: str, target: str) -> None:
        """Update the metric with a new prediction and target."""
        self.scores.append(self.compute_score(prediction, target)["score"])

    def compute(self) -> float | Any:
        """Compute the final metric score over all examples added with update."""
        return sum(self.scores) / len(self.scores)

    def compute_score(self, prediction: str, target: str) -> dict:
        """Compute the final metric score over all examples added with update."""
        return self.evaluator.evaluate_strings(prediction=prediction, reference=target)
