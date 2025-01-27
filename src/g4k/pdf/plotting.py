"""Module for visualizing the evaluation metrics of table extraction tools.

It generates various types of plots including bar charts, radar plots,
and comparisons of missing tables for each tool.
"""

import os
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np


def plot_composite_similarities(
    aggregated_results: Dict[str, Dict[str, float]], out_file: str
) -> None:
    """Plot basic similarity metrics comparison with metrics."""
    tool_names = list(aggregated_results.keys())
    metrics = [
        "similarity_including_missed",
        "similarity_extracted_only",
        "similarity_all_extracted",
    ]
    labels = ["Including Missed", "Extracted Only", "All Tools Extracted"]

    x = np.arange(len(metrics))
    bar_width = 0.15
    fig, ax = plt.subplots(figsize=(10, 6))

    for i, tool_name in enumerate(tool_names):
        values = [aggregated_results[tool_name][metric] for metric in metrics]
        ax.bar(x + i * bar_width, values, width=bar_width, label=tool_name)

    ax.set_ylabel("Average Similarity")
    ax.set_title("Composite Similarity Metrics Comparison")
    ax.set_xticks(x + bar_width * (len(tool_names) - 1) / 2)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.legend(title="Tools")

    plt.tight_layout()
    plt.savefig(out_file)
    plt.close()


def plot_detailed_metrics(aggregated_results: Dict[str, Dict[str, float]], out_file: str) -> None:
    """Plot detailed similarity metrics with metrics."""
    tool_names = list(aggregated_results.keys())
    metrics = [
        "sequence_sim_avg",
        "jaccard_sim_avg",
        "levenshtein_sim_avg",
        "structure_sim_avg",
        "content_sim_avg",
    ]
    labels = ["Sequence", "Jaccard", "Levenshtein", "Structure", "Content"]

    x = np.arange(len(metrics))
    bar_width = 0.15
    fig, ax = plt.subplots(figsize=(12, 6))

    for i, tool_name in enumerate(tool_names):
        values = [aggregated_results[tool_name][metric] for metric in metrics]
        ax.bar(x + i * bar_width, values, width=bar_width, label=tool_name)

    ax.set_ylabel("Similarity Score")
    ax.set_title("Detailed Similarity Metrics Comparison")
    ax.set_xticks(x + bar_width * (len(tool_names) - 1) / 2)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.legend(title="Tools")

    plt.tight_layout()
    plt.savefig(out_file)
    plt.close()


def plot_radar_comparison(aggregated_results: Dict[str, Dict[str, float]], out_file: str) -> None:
    """Create radar plot comparing all metrics."""
    metrics = [
        "sequence_sim_avg",
        "jaccard_sim_avg",
        "levenshtein_sim_avg",
        "structure_sim_avg",
        "content_sim_avg",
    ]
    labels = ["Sequence", "Jaccard", "Levenshtein", "Structure", "Content"]

    tool_names = list(aggregated_results.keys())
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False)
    angles = np.concatenate((angles, [angles[0]]))
    plt.figure(figsize=(10, 10))
    ax = plt.subplot(111, projection="polar")

    for tool in tool_names:
        values_list = [aggregated_results[tool][metric] for metric in metrics]

        values_arr = np.array(values_list)
        values_arr = np.concatenate((values_arr, [values_arr[0]]))

        ax.plot(angles, values_arr, "o-", linewidth=2, label=tool)
        ax.fill(angles, values_arr, alpha=0.25)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    ax.set_title("Radar Comparison of Metrics")
    ax.legend(loc="upper right", bbox_to_anchor=(0.1, 0.1))

    plt.tight_layout()
    plt.savefig(out_file)
    plt.close()


def plot_missed_tables(aggregated_results: Dict[str, Dict[str, float]], out_file: str) -> None:
    """Plot missed tables comparison."""
    tool_names = list(aggregated_results.keys())
    total_tables = [aggregated_results[t]["total_tables"] for t in tool_names]
    missed_tables = [aggregated_results[t]["missed_tables"] for t in tool_names]
    extracted_tables = [t - m for t, m in zip(total_tables, missed_tables)]

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(tool_names))
    bar_width = 0.35

    ax.bar(x - bar_width / 2, extracted_tables, bar_width, label="Extracted")
    ax.bar(x + bar_width / 2, missed_tables, bar_width, label="Missed")

    ax.set_ylabel("Number of Tables")
    ax.set_title("Table Extraction Success Rate")
    ax.set_xticks(x)
    ax.set_xticklabels(tool_names, rotation=45, ha="right")
    ax.legend()

    plt.tight_layout()
    plt.savefig(out_file)
    plt.close()


def plot_aggregated_results(
    aggregated_results: Dict[str, Dict[str, float]], output_dir: str = "plots"
) -> None:
    """Generate plots for all evaluation metrics."""
    os.makedirs(output_dir, exist_ok=True)

    plot_composite_similarities(aggregated_results, f"{output_dir}/composite_similarities.png")

    plot_detailed_metrics(aggregated_results, f"{output_dir}/detailed_metrics.png")

    plot_radar_comparison(aggregated_results, f"{output_dir}/radar_comparison.png")

    plot_missed_tables(aggregated_results, f"{output_dir}/missed_tables.png")
