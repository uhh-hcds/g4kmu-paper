"""Module for evaluating table extraction tools on PDF files using the FinTabNet dataset.

Usage:

python evaluation_run.py --pdf-dir path/to/pdf_dir --jsonl-file path/to/jsonl_file --batch-size 10

It processes PDF files in batches, evaluates the performance of extraction tools,
and generates a summary and visualization of the results.
"""

import argparse
import gc
import json
import logging
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from typing import Any, Dict, Generator, List, Tuple

# pytesseract.pytesseract.tesseract_cmd = r"/ltstorage/home/strich/tesseract/tesseract"
from g4k.pdf.evaluation import Evaluator
from g4k.pdf.fintabnet import DataLoader
from g4k.pdf.pdf_tools import initialize_tools

logging.basicConfig(level=logging.DEBUG, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

tool_instances: dict[str, Any] = {}


def init_tools() -> None:
    """Initializes tools."""
    global tool_instances

    print(f"[Worker PID={os.getpid()}] Initializing tools")
    tool_instances = initialize_tools()


def chunked_iterable(iterable: List[Any], size: int) -> Generator[List[Any], None, None]:
    """Yields consecutive chunks of 'size' from 'iterable'."""
    for i in range(0, len(iterable), size):
        yield iterable[i : i + size]


def extract_and_evaluate_for_image(
    image_entry: Tuple[int, Any],
) -> Tuple[int, Dict[str, Dict[str, Any]]]:
    """Runs in each subprocess, uses the globally loaded `tool_instances`.

    1) Extract tables for a single PDF
    2) Evaluate them with a local Evaluator
    3) Return partial data
    """
    global tool_instances

    idx, image = image_entry
    fname = image["filepath"]
    ground_truth_tables = image["tables"]

    local_evaluator = Evaluator()

    for tool_name, tool in tool_instances.items():
        print(f"[PID={os.getpid()}] PDF idx={idx}, tool={tool_name}, file={fname}")

        raw_tables = tool.extract_tables(fname)

        for j, ground_truth_html in enumerate(ground_truth_tables):
            if j < len(raw_tables) and raw_tables[j] is not None:
                extracted_html = tool.convert_to_html(raw_tables[j])
            else:
                extracted_html = None

            local_evaluator.evaluate_tool(
                tool_name=tool_name,
                ground_truth_html=ground_truth_html,
                extracted_html=extracted_html,
                page_index=idx,
                table_index=j,
            )

    return (idx, local_evaluator.export_data())


def process_batch(batch: List[Tuple[int, Any]]) -> List[Tuple[int, Dict[str, Dict[str, Any]]]]:
    """Process an entire batch in one function call.

    So that we can do all PDFs in that batch without returning to the main process.
    """
    results = []
    for image_entry in batch:
        results.append(extract_and_evaluate_for_image(image_entry))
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
        default="/ltstorage/home/strich/genial4kmu/data/fintabnet/FinTabNet_1.0.0_table_test.jsonl",
        help="""Path to the JSONL file with ground truth data.""",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Number of PDFs to process in each batch. Default: 10.",
    )

    args = parser.parse_args()

    logger.debug("Starting main()")

    try:
        pdf_dir = args.pdf_dir
        jsonl_file = args.jsonl_file
        batch_size = args.batch_size

        data_loader = DataLoader(pdf_dir=pdf_dir, jsonl_file=jsonl_file)
        data_loader.load_data()
        all_images = list(data_loader.images.items())
        logger.debug("Total images in dataset: %d", len(all_images))

        indexed_images = [(idx, image) for idx, (_, image) in enumerate(all_images)][:2]

        global_evaluator = Evaluator()

        logger.debug("Launching multiprocessing...")

        with ProcessPoolExecutor(max_workers=10, initializer=init_tools) as executor:
            for batch_idx, batch in enumerate(
                chunked_iterable(indexed_images, batch_size), start=1
            ):
                logger.debug("Submitting batch #%d, size=%d", batch_idx, len(batch))

                future = executor.submit(process_batch, batch)

                batch_results = future.result()

                for _idx, partial_data in batch_results:
                    global_evaluator.merge_raw_data(partial_data)

                logger.debug("Finished batch #%d", batch_idx)

        logger.debug("All evaluations complete. Printing summary...")
        global_evaluator.print_summary()

        aggregated_results = global_evaluator.aggregate_results()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_filename = f"aggregated_results_{timestamp}.json"

        with open(os.path.join("src/g4k/pdf/eval_results", result_filename), "w") as f:
            json.dump(aggregated_results, f, indent=2)

        gc.collect()

    except Exception:
        logger.error("An exception occurred in main():", exc_info=True)


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    main()
