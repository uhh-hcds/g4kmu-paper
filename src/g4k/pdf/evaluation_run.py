"""Module for evaluating table extraction tools on PDF files using the FinTabNet dataset.

Usage:

python evaluation_run.py --pdf-dir path/to/pdf_dir --jsonl-file path/to/jsonl_file --batch-size 10

It processes PDF files in batches, evaluates the performance of extraction tools,
and generates a summary and visualization of the results.
"""

import argparse
import json
import logging
from datetime import datetime
from typing import Any

from tqdm import tqdm

from g4k.pdf.fintabnet import DataLoader
from g4k.pdf.pdf_tools import initialize_tools

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def extract_and_evaluate_for_image(
    image: Any, tool_instances: dict[str, Any]
) -> list[dict[str, Any]]:
    """Runs in each subprocess, uses the globally loaded `tool_instances`.

    1) Extract tables for a single PDF
    2) Return partial data
    """
    results = []
    for tool_name, tool in tool_instances.items():
        raw_tables = tool.extract_tables(image[1]["filepath"])

        for j, ground_truth_html in enumerate(image[1]["tables"]):
            extracted_html = None
            if j < len(raw_tables) and raw_tables[j] is not None:
                extracted_html = tool.convert_to_html(raw_tables[j])

            sub_result = {
                "tool_name": tool_name,
                "split": image[1]["split"],
                "file_name": image[1]["filepath"],
                "table_id": image[1]["table_id"],
                "table_index": j,
                "ground_truth_table": ground_truth_html,
                "extracted_html": extracted_html,
            }
            results.append(sub_result)
    return results


def main() -> None:
    """Main function to evaluate table extraction tools on PDFs.

    It processes PDFs in batches, evaluates the performance of each tool,
    and generates evaluation plots and summaries.
    """
    parser = argparse.ArgumentParser(description="Evaluate table extraction tools on PDFs.")
    parser.add_argument(
        "--pdf-dir",
        type=str,
        default="/ltstorage/home/strich/genial4kmu/data/fintabnet/pdf",
        help="""Directory containing the PDF files.
        Default: '/ltstorage/home/strich/genial4kmu/data/fintabnet/pdf'.""",
    )
    parser.add_argument(
        "--jsonl-file",
        type=str,
        default="/ltstorage/home/strich/genial4kmu/data/fintabnet/FinQA_dev_FinTabNet_train.jsonl",
        help="""Path to the JSONL file with ground truth data.""",
    )
    parser.add_argument(
        "--tool", type=str, default="all", help="""Table extraction tool to evaluate."""
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/ltstorage/home/strich/genial4kmu/src/g4k/pdf/eval_results",
        help="""Directory to save the evaluation results.""",
    )
    parser.add_argument(
        "--input-file",
        type=str,
        default="",
        help="""Path to a JSONL file with a list of PDF files to process.""",
    )
    args = parser.parse_args()

    logger.info("Starting main()")
    all_results: list = []
    try:
        data_loader = DataLoader(pdf_dir=args.pdf_dir, jsonl_file=args.jsonl_file)
        data_loader.load_data()
        all_images = list(data_loader.images.items())
        logger.debug("Total images in dataset: %d", len(all_images))

        tool_instances = initialize_tools([args.tool])

        result_filename = (
            f"raw_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{args.tool}.jsonl"
        )
        output_path = f"{args.output_dir}/{result_filename}"

        if args.input_file:
            with open(args.input_file, "r") as fp:
                all_existing_images = [json.loads(line) for line in fp]
                logger.info("Total images in input file: %d", len(all_existing_images))
                logger.info("Loaded Images: " + str(len(all_images)))
                existing_ids = {image["table_id"] for image in all_existing_images}
                all_images = [
                    image for image in all_images if image[1]["table_id"] not in existing_ids
                ]
                logger.info("Remaining Images: " + str(len(all_images)))
        else:
            with open(output_path, "w") as fp:
                pass  # Create the file

        logger.info("Filtered images count: %d", len(all_images))

        batch_size = 20
        for i in tqdm(range(0, len(all_images), batch_size)):
            batch_images = all_images[i : i + batch_size]
            batch_results = []
            for image in batch_images:
                result = extract_and_evaluate_for_image(image, tool_instances)
                batch_results.extend(result)
            all_results.extend(result)

            with open(output_path, "a") as fp:
                for res in batch_results:
                    fp.write(json.dumps(res) + "\n")

        logger.info(f"Results saved to {output_path}")
    except Exception:
        logger.error("An exception occurred in main():", exc_info=True)


if __name__ == "__main__":
    main()
