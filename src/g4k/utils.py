"""Utilities for g4k."""

import os

from dotenv import load_dotenv

load_dotenv()  # Load .env


def get_secret(key: str) -> str:
    """Get secrets saved in env files."""
    current_dir = os.path.dirname(__file__)
    env_secret_path = os.path.join(current_dir, "../../../.env.secret")

    load_dotenv(dotenv_path=env_secret_path)  # Load .env.secret

    # Retrieve the value of the key
    value = os.getenv(key)

    if value is None:
        raise KeyError(f"Secret '{key}' not found in the environment variables.")

    return value
