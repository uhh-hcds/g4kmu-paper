"""Postprocessing for classical postprocessing of LLM answers."""

import logging

from g4k.datasets.finqa.finqa_parser import FinQAParser

logger = logging.getLogger(__name__)

def extract_answer(response_text: str, table: str) -> str:
    """Extract the answer from the response text."""
    return extract_answer_python(response_text)

def extract_answer_finqa(response_text: str, table: str) -> str:
    """Extract the answer from the response text."""
    try:
        program_answer = FinQAParser(response_text, table).program_answer
    except (TypeError, ValueError, ZeroDivisionError):
        program_answer = "None"
    return program_answer

def extract_answer_python(response_text: str) -> str:
    """Extract the answer from a Python expression."""
    if any(c.isalpha() for c in response_text):
        return "None"

    try:
        program_answer = eval(response_text)
    except (SyntaxError, ZeroDivisionError, TypeError, ValueError):
        return "None"

    if isinstance(program_answer, bool):
        return "yes" if program_answer else "no"

    try:
        program_answer = float(program_answer)
    except (TypeError, ValueError):
        return "None"
    return str(program_answer)
