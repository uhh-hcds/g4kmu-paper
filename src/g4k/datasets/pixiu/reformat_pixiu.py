"""Translates the Flare-FinQA dataset to German."""

import argparse
import random
import time

import pandas as pd
from datasets import load_dataset
from googletrans import Translator
from tqdm import tqdm


def transform_finqa(df: pd.DataFrame) -> pd.DataFrame:
    """Transforms the FinQA dataset to the required format."""
    df["question"] = df["text"]
    df["context"] = df["query"].str.split("Context:", n=1).str[1].fillna("")
    return df


def transform_convfinqa(df: pd.DataFrame) -> pd.DataFrame:
    """Transforms the Conv FinQA dataset to the required format."""
    df["sys_prompt"] = df["query"].str.split("Context:", n=1).str[0].fillna("")
    df["context"] = df["query"].str.split("Context:", n=1).str[1].fillna("")
    df["context"] = df["context"].str.split("Question:", n=1).str[0].fillna("")

    # Question
    df["question"] = df["query"].str.split("Question:", n=1).str[1].fillna("")
    df["question"] = df["question"].str.split("Answer:", n=1).str[0].fillna("")
    df["question"] = df["question"].str.strip()
    return df


def transform_tatqa(df: pd.DataFrame) -> pd.DataFrame:
    """Transforms the TATQA dataset to the required format."""
    df["question"] = df["text"]
    df["sys_prompt"] = df["query"].str.split("Context:", n=1).str[0].fillna("")
    df["context"] = df["query"].str.split("Context:", n=1).str[1].fillna("")
    df["answer_de"] = None
    return df


def load_and_prepare_dataset(csv_file: str, dataset_name: str, dataset_split: str) -> pd.DataFrame:
    """Loads the dataset and prepares it for processing."""
    df = load_dataset(dataset_name, split=dataset_split).to_pandas()

    match dataset_name:
        case "TheFinAI/flare-finqa":
            df = transform_finqa(df)
        case "TheFinAI/flare-convfinqa":
            df = transform_convfinqa(df)
        case "TheFinAI/flare-tatqa":
            df = transform_tatqa(df)
        case _:
            raise ValueError(f"Dataset {dataset_name} not supported.")

    # If CSV exists, merge it with current dataset
    try:
        df_existing = pd.read_csv(csv_file)
        df = df.merge(df_existing, on="id", how="left", suffixes=("", "_existing"))
    except FileNotFoundError:
        df["question_de"] = None
        df["context_de"] = None

    return df


def translate_text(
    text: str,
    translator: Translator,
    src_lang: str = "en",
    dest_lang: str = "de",
    chunk_size: int = 4900,
) -> str | None:
    """Translates the given text into the destination language."""
    if len(text) > chunk_size:
        translated_parts = []
        for i in range(0, len(text), chunk_size):
            part = text[i : i + chunk_size]
            translated_part = translator.translate(part, src=src_lang, dest=dest_lang).text
            translated_parts.append(translated_part)
        return "".join(translated_parts)
    else:
        return str(translator.translate(text, src=src_lang, dest=dest_lang).text)


def translate_row(index: int, row: pd.Series, df: pd.DataFrame, translator: Translator) -> None:
    """Translates the question and context of a single row."""
    # Translate question if not already translated
    cols = ["question_de", "context_de", "answer_de"]
    for col in cols:
        if pd.isna(row[col]):
            try:
                df.loc[index, col] = translate_text(row[col.split("_")[0]], translator)
            except Exception as e:
                print(f"Error translating {col} at index {index}: {e}")
                df.loc[index, col] = None


def save_to_csv(df: pd.DataFrame, csv_file: str) -> None:
    """Saves the dataframe to a CSV file."""
    df.to_csv(csv_file, index=False)


def parse_args() -> argparse.Namespace:
    """Parses the command-line arguments."""
    parser = argparse.ArgumentParser(description="Translates the FinQA dataset to German.")
    parser.add_argument(
        "--csv_file",
        type=str,
        default="flare-finqa_german_test.csv",
        help="The name of the CSV file to save the translated dataset.",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="TheFinAI/flare-finqa",
        help="The name of the dataset to load.",
    )
    parser.add_argument(
        "--dataset_split",
        type=str,
        default="test",
        help="The name of the dataset split to load.",
    )
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    """Translates the dataset to German."""
    df = load_and_prepare_dataset(args.csv_file, args.dataset_name, args.dataset_split)
    translator = Translator()

    for index, row in tqdm(df.iterrows(), total=len(df)):
        time.sleep(random.randint(200, 500) / 1000)  # Sleep for a random duration
        translate_row(index, row, df, translator)
        save_to_csv(df, args.csv_file)  # Save after each row


if __name__ == "__main__":
    args = parse_args()
    main(args)
