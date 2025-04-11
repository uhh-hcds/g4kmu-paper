"""Module for providing an Evaluator class for evaluating HTML table extraction.

This module uses multiple similarity metrics such as sequence, Jaccard, and Levenshtein
to compare and evaluate extracted HTML tables against ground truth HTML.
"""

import difflib
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, cast

import Levenshtein
from bs4 import BeautifulSoup
from bs4.element import Tag
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import f1_score

from g4k.pdf.TED.metric import TEDS


@dataclass
class ExtractPDFResult:
    """Dataclass to store the results of table extraction from a PDF file."""

    tool_name: str
    finqa_split: str
    fintabnet_split: str
    file_name: str
    table_id: int
    table_index: int
    ground_truth_table: str
    extracted_html: str
    metrics: Dict[str, float] = field(default_factory=dict)


class Evaluator:
    """An Evaluator that compares ground truth HTML with extracted HTML tables.

    It uses multiple similarity metrics such as sequence, Jaccard, and Levenshtein.
    """

    def __init__(self) -> None:
        """Evaluator with multiple similarity metrics."""
        self.results: Dict[str, List[ExtractPDFResult]] = {}

    def _sequence_similarity(self, text1: str, text2: str) -> float:
        """Sequence similarity using difflib."""
        return difflib.SequenceMatcher(None, text1, text2).ratio()

    def _jaccard_similarity(self, text1: str, text2: str) -> float:
        """Jaccard similarity between tokenized HTML."""
        tokens1 = set(re.findall(r"<[^>]+>|\w+", text1.lower()))
        tokens2 = set(re.findall(r"<[^>]+>|\w+", text2.lower()))

        intersection = len(tokens1.intersection(tokens2))
        union = len(tokens1.union(tokens2))

        return intersection / union if union > 0 else 0.0

    def _levenshtein_similarity(self, text1: str, text2: str) -> float:
        """Normalized Levenshtein similarity."""
        distance = Levenshtein.distance(text1, text2)
        max_len = max(len(text1), len(text2))
        return 1 - (distance / max_len) if max_len > 0 else 0.0

    def _structure_similarity(self, html1: str, html2: str) -> float:
        """Compare HTML structure using BeautifulSoup."""
        try:
            soup1 = BeautifulSoup(html1, "html.parser")
            soup2 = BeautifulSoup(html2, "html.parser")

            def get_structure(soup: BeautifulSoup) -> List[str]:
                # Cast to Tag type to ensure .name is available
                return [cast(str, tag.name) for tag in soup.find_all() if isinstance(tag, Tag)]

            struct1 = get_structure(soup1)
            struct2 = get_structure(soup2)

            return difflib.SequenceMatcher(None, struct1, struct2).ratio()
        except Exception:
            return 0.0

    def _content_similarity(self, html1: str, html2: str) -> float:
        """Compare text content similarity."""
        try:
            soup1 = BeautifulSoup(html1, "html.parser")
            soup2 = BeautifulSoup(html2, "html.parser")

            text1 = " ".join(soup1.stripped_strings).lower()
            text2 = " ".join(soup2.stripped_strings).lower()

            words1 = Counter(text1.split())
            words2 = Counter(text2.split())

            common_words = set(words1.keys()) & set(words2.keys())

            numerator = sum(words1[word] * words2[word] for word in common_words)
            norm1 = sum(count * count for count in words1.values()) ** 0.5
            norm2 = sum(count * count for count in words2.values()) ** 0.5

            return numerator / (norm1 * norm2) if norm1 * norm2 > 0 else 0.0
        except Exception:
            return 0.0

    def _content2_similarity(self, html1: str, html2: str) -> float:
        """Compare text content similarity."""
        try:
            text1 = self.clean_html(html1)
            text2 = self.clean_html(html2)

            words1 = Counter(text1.split())
            words2 = Counter(text2.split())

            common_words = set(words1.keys()) & set(words2.keys())
            numerator = sum(words1[word] * words2[word] for word in common_words)

            norm1 = sum(count * count for count in words1.values()) ** 0.5
            norm2 = sum(count * count for count in words2.values()) ** 0.5

            return numerator / (norm1 * norm2) if norm1 * norm2 > 0 else 0.0
        except Exception:
            return 0.0

    def _f1_similarity(self, html1: str, html2: str) -> float:
        """Compare text with f1 score."""
        try:
            text1 = self.clean_html(html1)
            text2 = self.clean_html(html2)

            # Vectorize the text into token counts
            vectorizer = CountVectorizer(binary=True)
            x = vectorizer.fit_transform([text1, text2])

            # Compute binary F1 score between two text vectors
            y_true = x.toarray()[0]
            y_pred = x.toarray()[1]

            return f1_score(y_true, y_pred, average="binary")  # type: ignore
        except Exception:
            return 0.0

    def _ted_similarity(self, html1: str, html2: str) -> float:
        """Compare text with ted score."""
        try:
            teds = TEDS()
            # Explicitly cast the result to float to satisfy the type checker
            result = teds.evaluate(html1, html2)
            return float(result)
        except Exception as e:
            print(e)
            return 0.0

    def clean_html(self, html: str) -> str:
        """Clean HTML text for comparison."""
        soup = BeautifulSoup(html, "html.parser")
        # Remove unwanted attributes and normalize whitespace inside tag content
        for tag in soup.find_all(True):
            if isinstance(tag, Tag):
                for attribute in ["style", "class", "id", "width", "height"]:
                    tag.attrs.pop(attribute, None)

        for element in soup.find_all(text=True):
            if hasattr(element, "string") and element.string is not None:
                clean_text = re.sub(r"\$\s+(\d+)", r"$\1", element.string.strip())
                clean_text = re.sub(r"(\.\s*)+", " ", clean_text)
                if isinstance(element, Tag):
                    element.string = clean_text

        return " ".join(soup.stripped_strings).lower()

    def evaluate_tool(
        self, result: ExtractPDFResult, weights: Dict[str, float]
    ) -> ExtractPDFResult:
        """Evaluate tool performance with metrics."""
        missed = not bool(result.extracted_html)

        # Compute similarity metrics for this result and store in the `metrics` field of dataclass
        result.metrics = {
            key: (
                getattr(self, f"_{key}_similarity")(
                    result.ground_truth_table, result.extracted_html
                )
                if not missed
                else 0.0
            )
            for key in weights
        }

        # Add the 'missed' flag and the final weighted similarity score
        result.metrics["missed"] = missed
        result.metrics["similarity"] = sum(result.metrics[k] * weights[k] for k in weights) / len(
            weights
        )

        # Store the result for the tool name
        self.results.setdefault(result.tool_name, []).append(result)

        return result
