"""Plot the aggregated results from a given file."""

import argparse
import json
import os

from g4k.pdf.plotting import plot_aggregated_results


def main() -> None:
    """Main function to plot aggregated results from a given file."""
    parser = argparse.ArgumentParser(description="Plot aggregated results from a given file.")
    parser.add_argument(
        "input_file", type=str, help="Path to the input file containing aggregated results."
    )
    parser.add_argument(
        "--output_dir", type=str, default="eval_plots", help="Directory to save the plots."
    )

    args = parser.parse_args()

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    with open(args.input_file, "r") as f:
        aggregated_results = json.load(f)
    plot_aggregated_results(aggregated_results, output_dir="eval_plots")


if __name__ == "__main__":
    main()
