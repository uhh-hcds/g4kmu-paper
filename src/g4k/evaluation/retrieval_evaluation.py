"""Module for evaluation of QA datasets."""

import json
import logging
import uuid
from pathlib import Path
from typing import Any

import chromadb.utils.embedding_functions as ef
import hydra
import mlflow
import pandas as pd
from chromadb import EmbeddingFunction
from chromadb.utils.embedding_functions.sentence_transformer_embedding_function import (
    SentenceTransformerEmbeddingFunction,
)
from datasets import load_dataset
from dotenv import load_dotenv
from encourage import enable_mlflow_tracing
from encourage.llm import BatchInferenceRunner
from encourage.llm.response_wrapper import ResponseWrapper
from encourage.metrics import MeanReciprocalRank, RecallAtK
from encourage.prompts import PromptCollection
from encourage.prompts.context import Context, Document
from encourage.prompts.meta_data import MetaData
from encourage.vector_store import ChromaClient
from openai.types.chat import ChatCompletion
from vllm import SamplingParams

from g4k.evaluation.config import Config
from g4k.file_manager import FileManager
from g4k.utils import flatten_dict

logger = logging.getLogger(__name__)

config_path = str((Path(__file__).parents[3] / "conf").resolve())


def prepare_contexts(qa_dataset: Any, meta_datas_keys: list[str], use_summary: bool) -> Context:
    """Prepare contexts for the QA dataset."""
    context_column = "summary" if use_summary else "context"

    df = qa_dataset[[*meta_datas_keys, context_column, "context_id"]].drop_duplicates()

    meta_datas = [
        MetaData(tags={key: row[key] for key in meta_datas_keys}) for _, row in df.iterrows()
    ]
    return Context.from_documents(
        df[context_column].tolist(), meta_datas, df["context_id"].tolist()
    )


def init_db(
    collection_name: str,
    contexts: Context,
    embedding_function: EmbeddingFunction = ef.DefaultEmbeddingFunction(),  # type: ignore
) -> ChromaClient:
    """Initialize the database with the contexts."""
    chroma_client = ChromaClient()
    chroma_client.create_collection(
        collection_name, overwrite=True, embedding_function=embedding_function
    )
    chroma_client.insert_documents(
        collection_name,
        # TODO: fix type mismatch: `VectorStoreBatch` vs `Context`
        vector_store_document=contexts,
        embedding_function=embedding_function,
    )
    return chroma_client


def get_contexts_from_db(
    collection_name: str,
    chroma_client: ChromaClient,
    query_list: list[str],
    top_k: int,
    meta_datas: list[MetaData] = [MetaData()],
    embedding_function: EmbeddingFunction = ef.DefaultEmbeddingFunction(),  # type: ignore
) -> list[Context]:
    """Get the contexts from the database."""
    if meta_datas != [MetaData()]:
        raise NotImplementedError(
            "Handling of meta_datas is not implemented yet. Look here for more info: https://docs.trychroma.com/guides#querying-a-collection"
        )
    return [
        Context.from_documents(
            chroma_client.query(collection_name, query, top_k, embedding_function)
        )
        for query in query_list
    ]


def get_retrieval_responses(
    qa_dataset: pd.DataFrame, retrieved_documents: list[Context]
) -> ResponseWrapper:
    """Get default response from retrieved documents."""
    # prepare prompt collection
    answer_column = "program_answer"
    meta_datas = []
    for i in range(len(qa_dataset)):
        meta_data = MetaData(
            {
                "reference_answer": qa_dataset[answer_column][i],
                "id": qa_dataset["id"][i],
                "reference_document": Document(
                    id=str(qa_dataset["context_id"][i]), content=qa_dataset["context"][i]
                ),
            }
        )
        meta_datas.append(meta_data)

    prompt_collection = PromptCollection.create_prompts(
        sys_prompts="Some system prompt.",
        user_prompts=["Some user prompt."] * len(qa_dataset),
        contexts=retrieved_documents,
        meta_datas=meta_datas,
    )

    mock_llm_response = [
        ChatCompletion(
            id=f"mock-response-{i}",
            choices=[],
            created=0,
            model="mock",
            object="chat.completion",
        )
        for i in range(len(prompt_collection.prompts))
    ]

    return ResponseWrapper.from_prompt_collection(mock_llm_response, prompt_collection)


@hydra.main(version_base=None, config_path=config_path, config_name="defaults")
def main(cfg: Config) -> None:
    """Main function for evaluation of QA datasets."""
    load_dotenv(".env.secret")
    enable_mlflow_tracing()

    sampling_params = SamplingParams(
        temperature=cfg.model.temperature, max_tokens=cfg.model.max_tokens
    )
    runner = BatchInferenceRunner(sampling_params, cfg.model.model_name, base_url=cfg.base_url)
    sys_prompt = FileManager(cfg.sys_prompt_path).load_yaml()

    # Load dataset from Huggingface
    qa_dataset = load_dataset(cfg.dataset.name, split=cfg.dataset.split).to_pandas()
    unique_values = list(qa_dataset["context"].unique())

    uuid_mapping = {val: str(uuid.uuid4()) for val in unique_values}
    qa_dataset["context_id"] = qa_dataset["context"].map(uuid_mapping)

    ## Run the Inference
    mlflow.set_tracking_uri(cfg.mlflow.uri)
    mlflow.set_experiment(experiment_name=cfg.mlflow.experiment_id)

    with mlflow.start_run():
        mlflow.log_params(flatten_dict(cfg))

        # make summary
        if cfg.vector_db.context_summarization:
            prompt_collection = PromptCollection.create_prompts(
                sys_prompts=sys_prompt["summarize"],
                user_prompts=unique_values,
                template_name=cfg.template_name,
            )
            with mlflow.start_span(name="root"):
                responses = runner.run(prompt_collection)

            summ_mapping = {
                context: response.response for response, context in zip(responses, unique_values)
            }
            qa_dataset["summary"] = qa_dataset["context"].map(summ_mapping)
            mlflow.log_dict(summ_mapping, "context_summarization.json")

        # define embedding function
        embed_func = SentenceTransformerEmbeddingFunction(cfg.vector_db.embedding_function)
        ## Retrieve the context from the database
        context_collection = prepare_contexts(
            qa_dataset,
            meta_datas_keys=cfg.dataset.metadata_keys,
            use_summary=cfg.vector_db.context_summarization,
        )
        chroma_client = init_db(cfg.vector_db.collection_name, context_collection, embed_func)

        queries = [
            f"Question about {company_name}: {question}"
            for company_name, question in zip(qa_dataset["company_name"], qa_dataset["question"])
        ]

        if cfg.vector_db.retrieval_instruction:
            queries = [
                f"Instruct: {cfg.vector_db.retrieval_instruction}\nQuery: {query}"
                for query in queries
            ]

        contexts = get_contexts_from_db(
            cfg.vector_db.collection_name,
            chroma_client,
            queries,
            cfg.vector_db.top_k,
            embedding_function=embed_func,
        )

        responses = get_retrieval_responses(qa_dataset=qa_dataset, retrieved_documents=contexts)

        mlflow.log_params(
            {
                "dataset_size": len(qa_dataset["question"]),
                "context_size": len(context_collection.documents),
            }
        )

        # Compute and log metrics
        metrics = [MeanReciprocalRank(), RecallAtK(1), RecallAtK(3), RecallAtK(5)]
        for metric in metrics:
            result = metric(responses)
            for response, score in zip(responses, result.raw):
                response.meta_data[metric.name] = score
            mlflow.log_metric(metric.name, result.score)

        # Save the output to hydra folder
        json_dump = [flatten_dict(response.to_dict()) for response in responses.response_data]
        FileManager(cfg.output_file_path).dump_json(json_dump)

        # Do printing
        mlflow.log_table(data=pd.DataFrame(json_dump), artifact_file="response.json")
        mlflow.log_text(json.dumps(json_dump, ensure_ascii=True), "responses.json")

        print(f"result={result.score}")


if __name__ == "__main__":
    main()
