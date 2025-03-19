"""Module for providing an Evaluator class for evaluating HTML table extraction.

This module uses multiple similarity metrics such as sequence, Jaccard, and Levenshtein
to compare and evaluate extracted HTML tables against ground truth HTML.
"""

import difflib
import logging
import re
from collections import Counter
from typing import Any, Dict, List, Tuple

import Levenshtein
from bs4 import BeautifulSoup


class Evaluator:
    """An Evaluator that compares ground truth HTML with extracted HTML tables.

    It uses multiple similarity metrics such as sequence, Jaccard, and Levenshtein.
    """

    def __init__(self) -> None:
        """Evaluator with multiple similarity metrics.

        - Sequence similarity (difflib)
        - Jaccard similarity
        - Levenshtein distance
        - Structure similarity
        - Content similarity
        """
        self.results: Dict[str, List[Dict[str, Any]]] = {}
        self.table_data: Dict[Tuple[int, int], Dict[str, Dict[str, Any]]] = {}

    def evaluate(self, ground_truth_html: str, extracted_html: str) -> float:
        """Compare HTML tables using multiple metrics. Returns a composite similarity score."""
        if not ground_truth_html or not extracted_html:
            logging.warning("Empty HTML content for evaluation.")
            return 0.0
        sequence_sim = self._sequence_similarity(ground_truth_html, extracted_html)
        jaccard_sim = self._jaccard_similarity(ground_truth_html, extracted_html)
        levenshtein_sim = self._levenshtein_similarity(ground_truth_html, extracted_html)
        structure_sim = self._structure_similarity(ground_truth_html, extracted_html)
        content_sim = self._content_similarity(ground_truth_html, extracted_html)

        weights = {
            "sequence": 0.2,
            "jaccard": 0.2,
            "levenshtein": 0.2,
            "structure": 0.2,
            "content": 0.2,
        }

        composite_score = (
            sequence_sim * weights["sequence"]
            + jaccard_sim * weights["jaccard"]
            + levenshtein_sim * weights["levenshtein"]
            + structure_sim * weights["structure"]
            + content_sim * weights["content"]
        )

        return composite_score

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
                return [tag.name for tag in soup.find_all()]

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

    def evaluate_tool(
        self,
        tool_name: str,
        ground_truth_html: str,
        extracted_html: str,
        page_index: int,
        table_index: int,
    ) -> Dict[str, Any]:
        """Evaluate tool performance with metrics."""
        missed_flag = 1 if not extracted_html else 0
        similarity_score = self.evaluate(ground_truth_html, extracted_html)
        metrics = {
            "similarity": similarity_score,
            "missed": missed_flag,
            "sequence_sim": self._sequence_similarity(ground_truth_html, extracted_html)
            if not missed_flag
            else 0.0,
            "jaccard_sim": self._jaccard_similarity(ground_truth_html, extracted_html)
            if not missed_flag
            else 0.0,
            "levenshtein_sim": self._levenshtein_similarity(ground_truth_html, extracted_html)
            if not missed_flag
            else 0.0,
            "structure_sim": self._structure_similarity(ground_truth_html, extracted_html)
            if not missed_flag
            else 0.0,
            "content_sim": self._content_similarity(ground_truth_html, extracted_html)
            if not missed_flag
            else 0.0,
        }

        if tool_name not in self.results:
            self.results[tool_name] = []
        self.results[tool_name].append(metrics)

        if (page_index, table_index) not in self.table_data:
            self.table_data[(page_index, table_index)] = {}
        self.table_data[(page_index, table_index)][tool_name] = metrics

        return metrics

    def _aggregate_tool_metrics(
        self, tool_name: str, metrics_list: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Aggregation with all similarity metrics."""
        if not metrics_list:
            return {
                "total_tables": 0,
                "missed_tables": 0,
                "similarity_including_missed": 0.0,
                "similarity_extracted_only": 0.0,
                "similarity_all_extracted": 0.0,
                "sequence_sim_avg": 0.0,
                "jaccard_sim_avg": 0.0,
                "levenshtein_sim_avg": 0.0,
                "structure_sim_avg": 0.0,
                "content_sim_avg": 0.0,
            }

        total_count = len(metrics_list)
        missed_count = sum(m["missed"] for m in metrics_list)
        extracted_count = total_count - missed_count

        # Create a mapping of (page_index, table_index) to list indices
        index_mapping = {key: idx for idx, key in enumerate(self.table_data)}

        # Get indices corresponding to tables all tools extracted
        all_extracted_indices = [
            index_mapping[key]
            for key in self._get_all_tools_extracted_indices()
            if key in index_mapping
        ]

        all_extracted_metrics = [metrics_list[idx] for idx in all_extracted_indices]

        sums = {
            "similarity": sum(m["similarity"] for m in metrics_list),
            "sequence_sim": sum(m["sequence_sim"] for m in metrics_list if not m["missed"]),
            "jaccard_sim": sum(m["jaccard_sim"] for m in metrics_list if not m["missed"]),
            "levenshtein_sim": sum(m["levenshtein_sim"] for m in metrics_list if not m["missed"]),
            "structure_sim": sum(m["structure_sim"] for m in metrics_list if not m["missed"]),
            "content_sim": sum(m["content_sim"] for m in metrics_list if not m["missed"]),
        }

        similarity_all_extracted = (
            sum(m["similarity"] for m in all_extracted_metrics) / len(all_extracted_metrics)
            if all_extracted_metrics
            else 0.0
        )

        return {
            "total_tables": total_count,
            "missed_tables": missed_count,
            "similarity_including_missed": sums["similarity"] / total_count
            if total_count > 0
            else 0.0,
            "similarity_extracted_only": sums["similarity"] / extracted_count
            if extracted_count > 0
            else 0.0,
            "similarity_all_extracted": similarity_all_extracted,
            "sequence_sim_avg": sums["sequence_sim"] / extracted_count
            if extracted_count > 0
            else 0.0,
            "jaccard_sim_avg": sums["jaccard_sim"] / extracted_count
            if extracted_count > 0
            else 0.0,
            "levenshtein_sim_avg": sums["levenshtein_sim"] / extracted_count
            if extracted_count > 0
            else 0.0,
            "structure_sim_avg": sums["structure_sim"] / extracted_count
            if extracted_count > 0
            else 0.0,
            "content_sim_avg": sums["content_sim"] / extracted_count
            if extracted_count > 0
            else 0.0,
        }

    def _get_all_tools_extracted_indices(self) -> List[Tuple[int, int]]:
        all_extracted_indices = []

        for (page_index, table_index), tool_metrics in self.table_data.items():
            # Check if all tools have missed flag set to 0 (i.e., no tool missed this table)
            if all(metrics["missed"] == 0 for metrics in tool_metrics.values()):
                all_extracted_indices.append((page_index, table_index))

        return sorted(all_extracted_indices)

    def aggregate_results(self) -> Dict[str, Dict[str, Any]]:
        """Aggregate results for all tools."""
        aggregated_results = {}
        for tool_name, metrics_list in self.results.items():
            aggregated_results[tool_name] = self._aggregate_tool_metrics(tool_name, metrics_list)
        return aggregated_results

    def print_summary(self) -> None:
        """Prints summary with all metrics."""
        aggregated_results = self.aggregate_results()
        for tool_name, metrics in aggregated_results.items():
            print(f"\nDetailed Results for {tool_name}:")
            print(f"  Total tables: {metrics['total_tables']}")
            print(f"  Missed tables: {metrics['missed_tables']}")
            print("  Composite Similarity Scores:")
            print(f"    Including missed: {metrics['similarity_including_missed']:.4f}")
            print(f"    Extracted only: {metrics['similarity_extracted_only']:.4f}")
            print(f"    All tools extracted: {metrics['similarity_all_extracted']:.4f}")
            print("  Individual Metrics (extracted only):")
            print(f"    Sequence similarity: {metrics['sequence_sim_avg']:.4f}")
            print(f"    Jaccard similarity: {metrics['jaccard_sim_avg']:.4f}")
            print(f"    Levenshtein similarity: {metrics['levenshtein_sim_avg']:.4f}")
            print(f"    Structure similarity: {metrics['structure_sim_avg']:.4f}")
            print(f"    Content similarity: {metrics['content_sim_avg']:.4f}")

    def export_data(self) -> Dict[str, Any]:
        """Returns a dictionary containing all the raw 'results' and 'table_data'.

        The dictionary can be easily merged with another Evaluator.
        """
        return {"results": self.results, "table_data": self.table_data}

    def merge_raw_data(self, raw_data: Dict[str, Any]) -> None:
        """Merges another evaluator's data (results + table_data) into this evaluator.

        Used in the main process to combine partial results from child processes.
        """
        partial_results = raw_data["results"]
        partial_table_data = raw_data["table_data"]

        for tool_name, metrics_list in partial_results.items():
            if tool_name not in self.results:
                self.results[tool_name] = []
            self.results[tool_name].extend(metrics_list)

        for table_key, tool_dict in partial_table_data.items():
            if table_key not in self.table_data:
                self.table_data[table_key] = {}
            for tname, metrics in tool_dict.items():
                self.table_data[table_key][tname] = metrics
