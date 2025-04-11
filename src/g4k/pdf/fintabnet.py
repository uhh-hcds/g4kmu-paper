"""Module provides the DataLoader class for handling and processing PDFs.

It processes corresponding HTML structures from the FinTabNet dataset.
It loads data, rebuilds HTML tables, and visualizes annotations on PDF pages.
"""

import copy
import json
import logging
import os
from typing import Any, Dict, List, Tuple, cast

import numpy as np
from pdf2image import convert_from_path
from PIL import Image, ImageDraw, ImageFont
from PyPDF2 import PdfFileReader


class DataLoader:
    """Manages the loading, processing, and visualization of data from the FinTabNet dataset."""

    colors = [(255, 0, 0), (0, 255, 0)]
    categories = ["table", "cell"]

    def __init__(self, pdf_dir: str, jsonl_file: str):
        self.pdf_dir = pdf_dir
        self.jsonl_file = jsonl_file
        self.images: Dict[str, Dict[str, Any]] = {}

    def load_data(self) -> None:
        """Loads PDFs and corresponding HTML structures from the FinTabNet dataset."""
        missing_data: int = 0
        with open(self.jsonl_file, "r") as fp:
            for line in fp:
                sample = json.loads(line)
                file_id = sample["filename"]

                if file_id in self.images:
                    annotations = self.images[file_id]["annotations"]
                    tables = self.images[file_id]["tables"]
                else:
                    missing_data += 1
                    annotations = []
                    tables = []

                tables_from_sample = self._build_tables(sample)
                tables.extend(tables_from_sample)

                if "bbox" in sample:
                    annotations.append({"category_id": 1, "bbox": sample["bbox"]})

                self.images[file_id] = {
                    "filepath": os.path.join(self.pdf_dir, file_id),
                    "tables": tables,
                    "annotations": annotations,
                    "html_source": sample["html"],
                    "split": sample["split"],
                    "table_id": sample["table_id"],
                }
        if missing_data > 0:
            logging.info(f"Missing data for {missing_data} files.")

    def _build_tables(self, sample: Dict[str, Any]) -> List[str]:
        """Builds HTML tables from the tokenized structure."""
        cnt = 0
        html = ""
        tables = []
        tokens = sample["html"]["structure"]["tokens"]
        cells = sample["html"]["cells"]

        for _t, token in enumerate(tokens):
            if token == "<table>":
                if html:
                    tables.append(html)
                html = "<table>"
            elif token == "</table>":
                html += "</table>"
                tables.append(html)
                html = ""
            elif token.startswith("<td"):
                if ">" not in token:
                    html += token + ">"
                else:
                    html += token
                if cnt < len(cells):
                    html += "".join(cells[cnt]["tokens"])
                    cnt += 1
                html += "</td>"
            elif token.startswith(" colspan=") or token.startswith(" rowspan="):
                html += "<" + token[1:]
            elif token in ["<tr>", "</tr>"]:
                html += token
            else:
                html += token

        if html:
            tables.append(html)

        return tables

    def get_pdf(self, file_id: str) -> str:
        """Returns the PDF file path for the given ID."""
        return cast(str, self.images[file_id]["filepath"])

    def get_html(self, file_id: str) -> List[str]:
        """Returns the list of HTML tables for the given ID."""
        return cast(List[str], self.images[file_id]["tables"])

    def get_all_file_ids(self) -> List[str]:
        """Returns a list of all file IDs in the dataset."""
        return list(self.images.keys())

    def get_annotations(self, file_id: str) -> List[Dict[str, Any]]:
        """Returns the annotations for the given ID."""
        return cast(List[Dict[str, Any]], self.images[file_id]["annotations"])

    def visualize_annotations(self, file_id: str) -> np.ndarray:
        """Visualizes the annotations on the PDF page."""
        image, pdf_height = self.ground_truth_image(file_id)
        annotations = self.get_annotations(file_id)
        return self._markup(image, annotations, int(pdf_height))

    def _markup(
        self, image: Image.Image, annotations: List[Dict[str, Any]], pdf_height: int
    ) -> np.ndarray:
        """Draws the segmentation, bounding box, and label of each annotation."""
        draw = ImageDraw.Draw(image, "RGBA")
        font = ImageFont.load_default()

        for annotation in annotations:
            orig_annotation = copy.copy(annotation["bbox"])
            annotation["bbox"][3] = pdf_height - orig_annotation[1]
            annotation["bbox"][1] = pdf_height - orig_annotation[3]
            draw.rectangle(
                (
                    annotation["bbox"][0],
                    annotation["bbox"][1],
                    annotation["bbox"][2],
                    annotation["bbox"][3],
                ),
                outline=self.colors[annotation["category_id"] - 1] + (255,),
                width=2,
            )

            text = self.categories[annotation["category_id"] - 1]
            bbox = draw.textbbox((0, 0), text, font=font)
            w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]

            if annotation["bbox"][3] < h:
                draw.rectangle(
                    (
                        annotation["bbox"][2],
                        annotation["bbox"][1],
                        annotation["bbox"][2] + w,
                        annotation["bbox"][1] + h,
                    ),
                    fill=(64, 64, 64, 255),
                )
                draw.text(
                    (annotation["bbox"][2], annotation["bbox"][1]),
                    text=text,
                    fill=(255, 255, 255, 255),
                    font=font,
                )
            else:
                draw.rectangle(
                    (
                        annotation["bbox"][0] - w,
                        annotation["bbox"][1] - h,
                        annotation["bbox"][0],
                        annotation["bbox"][1],
                    ),
                    fill=(64, 64, 64, 255),
                )
                draw.text(
                    (annotation["bbox"][0] - w, annotation["bbox"][1] - h),
                    text=text,
                    fill=(255, 255, 255, 255),
                    font=font,
                )

        return np.array(image)

    def ground_truth_image(self, file_id: str) -> Tuple[Image.Image, float]:
        """Loads the ground truth image and returns it along with the PDF height."""
        filepath = self.get_pdf(file_id)

        with open(filepath, "rb") as f:
            pdf_reader = PdfFileReader(f)
            pdf_page = pdf_reader.getPage(0)
            pdf_shape = pdf_page.mediaBox
            pdf_height = float(pdf_shape[3]) - float(pdf_shape[1])
            pdf_width = float(pdf_shape[2]) - float(pdf_shape[0])

        converted_images = convert_from_path(filepath, size=(pdf_width, pdf_height))
        img = converted_images[0]
        return img, pdf_height
