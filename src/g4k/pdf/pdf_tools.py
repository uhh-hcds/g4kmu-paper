"""Module for PDF table extraction tools.

This module defines tools for extracting tables from PDFs, converting them to HTML.
"""

import re
from abc import ABC, abstractmethod
from typing import Any, List

import fitz  # PyMuPDF
import pandas as pd
import pypdf_table_extraction
from docling.backend.docling_parse_v2_backend import DoclingParseV2DocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    EasyOcrOptions,
    PdfPipelineOptions,
    TableFormerMode,
)
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc.document import TableItem
from gmft.auto import AutoFormatConfig, AutoTableFormatter
from gmft.detectors.common import CroppedTable
from gmft.detectors.tatr import TATRDetector
from gmft_pymupdf import PyMuPDFDocument
from img2table.document import PDF
from img2table.ocr import TesseractOCR
from llama_parse import LlamaParse
from unstructured.documents.elements import Table
from unstructured.partition.pdf import partition_pdf

API_KEY = "llx-Pjq9QvHcIRWc0Dd65fMZ0uJNdgogbvTzARo6iLDl2wUJGuuI"


class ToolBase(ABC):
    """Abstract base class for PDF table extraction tools.

    Defines the interface that all tools must implement.
    """

    @abstractmethod
    def extract_tables(self, pdf_file: str) -> Any:
        """Extract tables from a PDF file and return them in a raw, tool-specific format."""
        pass

    @abstractmethod
    def convert_to_html(self, tables: Any) -> List[str]:
        """Convert the extracted table data to HTML format."""
        pass


class UnstructuredTool(ToolBase):
    """Tool for extracting tables from PDFs using the Unstructured library."""

    def __init__(self) -> None:
        pass

    def extract_tables(self, pdf_file: str) -> List[Table]:
        """Uses Unstructured Tool to extract tables from a PDF file."""
        try:
            elements = partition_pdf(
                filename=pdf_file,
                infer_table_structure=True,
                strategy="hi_res",
                languages=["eng"],
                model_name="yolox",
            )
            tables: List[Table] = []
            for el in elements:
                if isinstance(el, Table):
                    tables.append(el)
            return tables
        except Exception as e:
            print(f"Error extracting tables: {e}")
            return []

    def convert_to_html(self, tables: Table) -> Any:
        """Convert extracted table data using Unstructured Tool to HTML format."""
        try:
            tables_html = tables.metadata.text_as_html
        except Exception as e:
            print(f"Error processing table: {e}")
            tables_html = None
        return tables_html


class GMFTTool(ToolBase):
    """Tool for extracting tables using the GMFT library."""

    def __init__(self) -> None:
        self.detector = TATRDetector()
        config = AutoFormatConfig()
        config.semantic_spanning_cells = True
        config.enable_multi_header = True
        self.formatter = AutoTableFormatter(config)

    def ingest_pdf(self, pdf_path: str) -> List[CroppedTable]:
        """Opens the PDF with PyMuPDFDocument, iterates over each page.

        Uses GMFT Tool and the TATRDetector to extract tables.
        """
        doc = PyMuPDFDocument(pdf_path)
        tables = []
        for page in doc:
            tables.extend(self.detector.extract(page))
        return tables

    def extract_tables(self, pdf_file: str) -> List[CroppedTable]:
        """Extract tables from a PDF file using GMFT."""
        try:
            return self.ingest_pdf(pdf_file)
        except Exception as e:
            print(f"Error extracting tables: {e}")
            return []

    def convert_to_html(self, tables: List[CroppedTable]) -> Any:
        """Convert extracted table data using GMFT Tool to HTML format."""
        try:
            # Process each table individually if multiple tables are present
            if len(tables) > 0:
                # Use the first table if there are multiple
                table = tables[0]
                ft = self.formatter.extract(table)
                tables_html = ft.df().fillna("").to_html()
            else:
                tables_html = None
        except Exception as e:
            print(f"Error processing table: {e}")
            tables_html = None
        return tables_html


class Img2TableTool(ToolBase):
    """Tool for extracting tables from PDFs using the Img2Table library."""

    def __init__(self) -> None:
        self.ocr = TesseractOCR(n_threads=1, lang="eng")

    def extract_tables(self, pdf_file: str) -> Any:
        """Uses Img2Table Tool to extract tables from a PDF file."""
        pdf = PDF(pdf_file, detect_rotation=False, pdf_text_extraction=True)
        try:
            extracted_tables = pdf.extract_tables(
                ocr=self.ocr, implicit_rows=True, borderless_tables=True, min_confidence=50
            )
            return extracted_tables[0]
        except TypeError as e:
            print(f"TypeError encountered: {e}")
            return ""

    def convert_to_html(self, tables: Any) -> Any:
        """Convert extracted table data using Img2Table Tool to HTML format."""
        try:
            tables_html = tables.html_repr()
        except Exception as e:
            print(f"Error processing table: {e}")
            tables_html = None
        return tables_html


class DoclingTool(ToolBase):
    """Tool for extracting tables from PDFs using the Docling library."""

    def __init__(self) -> None:
        self.pipeline_options = PdfPipelineOptions(
            do_table_structure=True, ocr_options=EasyOcrOptions()
        )
        self.pipeline_options.table_structure_options.mode = TableFormerMode.ACCURATE

        self.doc_converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=self.pipeline_options, backend=DoclingParseV2DocumentBackend
                )
            }
        )

    def extract_tables(self, pdf_file: str) -> List[TableItem]:
        """Uses Docling tool to extract tables from the given PDF file.

        Returns a list of table objects (Docling-specific).
        """
        try:
            result = self.doc_converter.convert(pdf_file)
            tables = result.document.tables
        except Exception as e:
            print(f"Error extracting tables: {e}")
            tables = []

        return tables

    def convert_to_html(self, tables: Any) -> Any:
        """Convert the Docling table objects to HTML strings."""
        try:
            tables_html = tables.export_to_html()
        except Exception as e:
            print(f"Error processing tables: {e}")
            return []
        return tables_html


class LlamaParseTool(ToolBase):
    """Tool for extracting tables from PDFs using LlamaParse."""

    def __init__(self, api_key: str) -> None:
        self.parser = LlamaParse(
            api_key=api_key, result_type="markdown", output_tables_as_HTML=True
        )

    def extract_tables(self, pdf_file: str) -> List[str]:
        """Extract tables from a PDF file using LlamaParse."""
        try:
            result = self.parser.load_data(pdf_file)
            tables = re.findall(r"(<table>.*?</table>)", result[0].text, re.DOTALL)
            return tables
        except Exception as e:
            print(f"Error extracting tables: {e}")
            return []

    def convert_to_html(self, tables: List[str]) -> List[str]:
        """Convert extracted table data to HTML format."""
        try:
            return tables
        except Exception as e:
            print(f"Error converting tables to HTML: {e}")
            return []


class PyPDFTableExtractionTool(ToolBase):
    """Tool for extracting tables from PDFs using pypdf_table_extraction."""

    def __init__(self) -> None:
        pass

    def extract_tables(self, pdf_file: str) -> Any:
        """Extract tables from a PDF file using pypdf_table_extraction."""
        try:
            tables = pypdf_table_extraction.read_pdf(pdf_file, flavor="stream")
            return [pd.DataFrame(table.df) for table in tables]
        except Exception as e:
            print(f"Error extracting tables: {e}")
            return pypdf_table_extraction.TableList([])

    def convert_to_html(self, tables: Any) -> List[str]:
        """Convert extracted table data to HTML format."""
        try:
            tables_html = [table.to_html() for table in tables]
            return tables_html
        except Exception as e:
            print(f"Error converting tables to HTML: {e}")
            return []


class PyMuPDFTool(ToolBase):
    """Tool for extracting tables from single-page PDFs using PyMuPDF."""

    def __init__(self) -> None:
        pass

    def extract_tables(self, pdf_file: str) -> List[pd.DataFrame]:
        """Extract tables from a single-page PDF file using PyMuPDF."""
        try:
            doc = fitz.open(pdf_file)
            page = doc.load_page(0)
            tables = page.find_tables(strategy="text")
            return [pd.DataFrame(table.extract()) for table in tables]
        except Exception as e:
            print(f"Error extracting tables: {e}")
            return []

    def convert_to_html(self, tables: List[pd.DataFrame]) -> List[str]:
        """Convert extracted table data to HTML format."""
        try:
            tables_html = [table.to_html(index=False) for table in tables]
            return tables_html
        except Exception as e:
            print(f"Error converting tables to HTML: {e}")
            return []


def initialize_tools(tools: list[str] = ["all"]) -> dict:
    """Initialize and return selected table extraction tools. Default is all tools."""
    available_tools = {
        # "unstructured": UnstructuredTool(),
        # "gmft": GMFTTool(),
        # "img2table": Img2TableTool(),
        # "docling": DoclingTool(),
        "pypdf": PyPDFTableExtractionTool(),
        "llamaparse": LlamaParseTool(API_KEY),
        "pymupdf": PyMuPDFTool(),
    }

    if tools == ["all"]:
        return available_tools

    return {name: tool for name, tool in available_tools.items() if name in tools}
