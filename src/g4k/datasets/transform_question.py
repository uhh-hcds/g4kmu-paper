#!/usr/bin/env python3
"""Script to transform dataset questions using an LLM, making them more specific to their context.

Transforms questions to be unambiguous by grounding them in specific financial document context.
"""

import json

import pandas as pd
from datasets import load_dataset
from encourage.llm import BatchInferenceRunner
from encourage.prompts import Context, MetaData, PromptCollection
from pydantic import BaseModel
from vllm import SamplingParams

from g4k.huggingface import HuggingfaceDatasetHandler


class ResponseModel(BaseModel):
    """Model for the LLM response structure."""

    question: str
    answer: str
    explanation: str


def create_system_prompt() -> str:
    """Create the system prompt for the LLM."""
    return """
## System Prompt
You are a financial education assistant. Your task is to **rephrase a question** based on a specific
table from a financial document. The goal is to ensure that the question:

- Refers to details that **only make sense in this specific context**
- **Does not use generic phrases** like “based on the data above” or “according to the table”
- Is **not answerable** with any other financial document or context
- Keeps the **original answer correct**
- Sounds natural, precise, and unambiguous
- Try to cut of unnecessary words and phrases

You will also be provided with **metadata** from the document (e.g., company name, report
title, year, section).
Use this metadata to ground the question further in context.

The explanation must:
- Describe the **reasoning steps** required to reach the answer
- Refer to **specific values, labels, rows, or relationships** in the table
- Show that the answer is uniquely valid for this table and **tied to the metadata/context**

### Output Format:
Question:
Answer:
Explanation:
"""


def main():
    """Main function to run the transformation process."""
    sys_prompt = create_system_prompt()

    # Load dataset
    df: pd.DataFrame = load_dataset("G4KMU/tat-dqa", split="train+test+dev").to_pandas()

    context_collection = []
    for _, row in df.iterrows():
        context = Context.from_prompt_vars(
            {
                "context": row["context"],
                "answer": row["answer"],
                "company_name": row["company_name"],
                "company_sector": row["company_sector"],
                "report_year": row["report_year"],
            }
        )
        context_collection.append(context)

    prompt_collection = PromptCollection.create_prompts(
        sys_prompts=sys_prompt,
        user_prompts=df["question"].tolist(),
        contexts=context_collection,
        meta_datas=[MetaData({"id": row["id"]}) for _, row in df.iterrows()],
        template_name="finqa_judgement.j2",
    )

    sampling_params = SamplingParams(temperature=0.7, max_tokens=5000)
    runner = BatchInferenceRunner(
        sampling_parameters=sampling_params,
        model_name="kosbu/Llama-3.3-70B-Instruct-AWQ",
        base_url="http://localhost:18124/v1/",
    )

    responses = runner.run(prompt_collection, response_format=ResponseModel)

    # Initialize an empty list to store the processed data
    processed_data = []

    # Loop through each response in responses.response_data
    for response in responses.response_data:
        # Extract the response data as a dictionary
        try:
            response_dict = json.loads(response.response)
        except json.JSONDecodeError:
            response_dict = {
                "question": "",
                "answer": "",
                "explanation": "",
                "id": response.meta_data["id"],
                "split": response.meta_data["split"],
            }
        # Transform the dictionary into the Response class
        response_instance = ResponseModel(**response_dict)

        # Append the processed data to the list
        processed_data.append(
            {
                "question": response_instance.question,
                "answer": response_instance.answer,
                "explanation": response_instance.explanation,
                "id": response.meta_data["id"],
                "split": response.meta_data["split"],
            }
        )

    # Convert the list of processed data into a DataFrame
    response_df = pd.DataFrame(processed_data)

    response_df.columns = ["question_unambiguous", "answer", "explanation", "id", "split"]
    response_df = response_df[["id", "question_unambiguous", "explanation"]]

    temp = df.merge(response_df, on="id", how="left")
    temp = temp.drop(columns=["question", "explanation"])
    temp = temp.rename(columns={"question_unambiguous": "question"})

    # Save the transformed dataset as a JSON file
    output_path = "transformed_questions.json"
    temp.to_json(output_path, orient="records", lines=True)

    handler = HuggingfaceDatasetHandler(
        dataset_name="G4KMU/tat-dqa",
        dataset=temp,
        dataset_split="all_generated",
    )
    handler.push_to_hf()


if __name__ == "__main__":
    main()
