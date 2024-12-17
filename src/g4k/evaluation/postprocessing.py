"""Postprocessing for classical postprocessing of LLM answers."""

import logging

from g4k.datasets.finqa.finqa_parser import FinQAParser

logger = logging.getLogger(__name__)


def extract_answer(response_text: str, table: str) -> str:
    """Extract the answer from the response text."""
    try:
        program_answer = FinQAParser(response_text, table).program_answer
    except (TypeError, ValueError, ZeroDivisionError):
        program_answer = "None"
    return program_answer
