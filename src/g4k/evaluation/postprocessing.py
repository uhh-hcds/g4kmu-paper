"""Postprocessing for classical postprocessing of LLM answers."""
import logging

logger = logging.getLogger(__name__)

def extract_answer(response_text: None | str) -> str:
    """Extract the answer from the response text."""
    if not isinstance(response_text, str):
        logger.warning("warning: response text is not a string.")
        return "unknown"
    key1 = "Die Antwort ist "
    key2 = "The answer is "
    key = key1 if key1 in response_text else key2 if key2 in response_text else None
    return "unknown" if key is None else response_text.split(key)[-1][:-1]
