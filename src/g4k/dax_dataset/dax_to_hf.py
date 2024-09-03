"""Tranform the DAX dataset to a Huggingface dataset."""

from g4k.shared.file_manager import FileManager
from g4k.shared.huggingface import HuggingfaceDatasetHandler


def main() -> None:
    """Main function for the dataset creation."""
    """ Dataset can be found here: https://huggingface.co/datasets/pesc101/dax_german"""
    print("Transforming dataset to HF and push it to hf...")
    dataset = FileManager("../data/dax/dax_raw.jsonl").load_jsonlines()
    dataset = transform_dax(dataset)

    handler = HuggingfaceDatasetHandler("pesc101/dax_german", dataset, "train")
    handler.push_dataset()
    print("Done.")


def transform_dax(dataset: list[dict]) -> list[dict]:
    """Transform the DAX dataset to a Huggingface dataset."""
    # Process each line
    processed_data = []
    for line in dataset:
        metric = line.get("Kennzahlen")
        company = line.get("Unternehmen")
        # Convert to string
        raw = str(line)

        # Append to processed data list
        processed_data.append({"metric": metric, "company": company, "raw": raw})

    return processed_data


if __name__ == "__main__":
    main()
