"""Module for evaluation of QA datasets."""

import json
import logging
import uuid
from pathlib import Path
from typing import Any

import hydra
import mlflow
import pandas as pd
from datasets import load_dataset
from encourage import enable_mlflow_tracing
from encourage.llm import BatchInferenceRunner
from encourage.metrics import MeanReciprocalRank
from encourage.prompts import PromptCollection
from encourage.prompts.context import Context, Document
from encourage.prompts.meta_data import MetaData
from encourage.vector_store import ChromaClient
from vllm import LLM, SamplingParams

from g4k.evaluation.config import Config
from g4k.file_manager import FileManager
from g4k.utils import flatten_dict

logger = logging.getLogger(__name__)

config_path = str((Path(__file__).parents[3] / "conf").resolve())


def prepare_contexts(qa_dataset: Any) -> list[Context]:
    """Prepare contexts for the QA dataset."""
    # TODO Put them in somehow in the config
    meta_datas_keys = [
        "report_year",
        "page_number",
        "company_symbol",
        "company_name",
        "company_sector",
        "company_industry",
        "company_headquarters",
        "company_cik",
        "company_founded",
    ]
    df = qa_dataset[[*meta_datas_keys, "context", "context_id"]].drop_duplicates()

    meta_datas = []
    for i in range(len(df)):
        meta_data = MetaData(tags={key: df.iloc[i][key] for key in meta_datas_keys})
        meta_datas.append(meta_data)
    return Context.from_documents(df["context"].tolist(), meta_datas, df["context_id"].tolist())  # type: ignore


def init_db(
    collection_name: str,
    contexts: list[Context],
) -> ChromaClient:
    """Initialize the database with the contexts."""
    chroma_client = ChromaClient()
    chroma_client.create_collection(collection_name, overwrite=True)
    chroma_client.insert_documents(collection_name, vector_store_document=contexts)
    return chroma_client


def get_contexts_from_db(
    collection_name: str,
    chroma_client: ChromaClient,
    query_list: list[str],
    top_k: int,
    meta_datas: list[MetaData] = [MetaData()],
) -> list[Context]:
    """Get the contexts from the database."""
    if meta_datas != [MetaData()]:
        raise NotImplementedError(
            "Handling of meta_datas is not implemented yet. Look here for more info: https://docs.trychroma.com/guides#querying-a-collection"
        )
    return [
        Context.from_documents(chroma_client.query(collection_name, query, top_k))
        for query in query_list
    ]


@hydra.main(version_base=None, config_path=config_path, config_name="defaults")
def main(cfg: Config) -> None:
    """Main function for evaluation of QA datasets."""
    enable_mlflow_tracing()
    # Load dataset from Huggingface
    qa_dataset = load_dataset(cfg.dataset.name, split=cfg.dataset.split).to_pandas().head(1)
    unique_values = qa_dataset["context"].unique()
    uuid_mapping = {val: str(uuid.uuid4()) for val in unique_values}
    qa_dataset["context_id"] = qa_dataset["context"].map(uuid_mapping)

    ## Retrieve the context from the database
    contexts = prepare_contexts(qa_dataset)
    chroma_client = init_db(cfg.vector_db.collection_name, contexts)
    contexts = get_contexts_from_db(
        cfg.vector_db.collection_name, chroma_client, qa_dataset["question"], cfg.vector_db.top_k
    )

    # prepare prompt collection
    question, answer = ("question", "program_answer")
    meta_datas = []
    for i in range(len(qa_dataset)):
        meta_data = MetaData(
            {
                "reference_answer": qa_dataset[answer][i],
                "id": qa_dataset["id"][i],
                "reference_document": Document(
                    id=str(qa_dataset["context_id"][i]), content=qa_dataset["context"][i]
                ),
            }
        )
        meta_datas.append(meta_data)

    sys_prompt = FileManager(cfg.sys_prompt_path).load_yaml()
    round1 = "round1" if cfg.dataset.language == "en" else "round1_de"
    prompt_collection = PromptCollection.create_prompts(
        sys_prompts=sys_prompt[round1],
        user_prompts=qa_dataset[question],
        contexts=contexts,
        meta_datas=meta_datas,
        template_name=cfg.template_name,
    )

    llm = LLM(
        model=cfg.model.model_name,
        gpu_memory_utilization=cfg.model.gpu_memory_utilization,
        max_model_len=cfg.model.max_model_len,
    )
    sampling_params = SamplingParams(
        temperature=cfg.model.temperature, max_tokens=cfg.model.max_tokens
    )
    runner = BatchInferenceRunner(llm, sampling_params)

    ## Run the Inference
    mlflow.set_tracking_uri(cfg.mlflow.uri)
    mlflow.set_experiment(experiment_name=cfg.mlflow.experiment_id)

    with mlflow.start_run():
        mlflow.log_params(flatten_dict(cfg))
        mlflow.log_params({"dataset_size": len(qa_dataset)})

        with mlflow.start_span(name="root"):
            responses = runner.run(prompt_collection)

        #     # Round 2
        #     user_prompts = [response.response for response in responses]
        #     prompt_collection2 = PromptCollection.create_prompts(
        #         sys_prompts=sys_prompt["round2"],
        #         user_prompts=user_prompts,
        #         meta_datas=meta_datas,
        #         template_name=cfg.template_name,
        #     )

        #     responses2 = runner.run(prompt_collection2)

        # for response, response2, data in zip(responses, responses2, qa_dataset):
        #     response.meta_data["original_response"] = response.response
        #     response.meta_data["round2_sys_prompt"] = response2.sys_prompt
        #     response.meta_data["program_solution"] = data["program_solution"]
        #     extracted_response = response2.response.strip("\n")
        #     response.meta_data["extracted_response"] = extracted_response
        #     response.response = extract_answer(extracted_response, data["table"])

        metric = MeanReciprocalRank()
        result = metric(responses)
        for response, score in zip(responses, result.raw):
            response.meta_data[metric.name] = score

        # Save the output to hydra folder
        json_dump = [flatten_dict(response.to_dict()) for response in responses.response_data]
        FileManager(cfg.output_file_path).dump_json(json_dump)

        # Do printing
        mlflow.log_metric(metric.name, result.score)
        mlflow.log_table(data=pd.DataFrame(json_dump), artifact_file="response.json")
        mlflow.log_text(json.dumps(json_dump, ensure_ascii=True), "responses.json")
        print(f"result={result.score}")


if __name__ == "__main__":
    main()
