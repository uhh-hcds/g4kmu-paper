"""Postprocessing for classical postprocessing of LLM answers."""

import logging

logger = logging.getLogger(__name__)


def extract_answer(response_text: None | str) -> str:
    """Extract the answer from the response text."""
    if not isinstance(response_text, str):
        logger.warning("warning: response text is not a string.")
        return "unknown"
    return response_text.strip("\n")
