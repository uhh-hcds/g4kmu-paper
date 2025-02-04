"""Module for evaluation of QA datasets."""

import json
import logging
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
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
from vllm import SamplingParams

from chromadb import EmbeddingFunction
import chromadb.utils.embedding_functions as ef
from chromadb.utils.embedding_functions.sentence_transformer_embedding_function import SentenceTransformerEmbeddingFunction

from g4k.evaluation.config import Config
from g4k.file_manager import FileManager
from g4k.utils import flatten_dict

logger = logging.getLogger(__name__)

config_path = str((Path(__file__).parents[3] / "conf").resolve())


def prepare_contexts(qa_dataset: Any) -> Context:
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
    df = qa_dataset[[*meta_datas_keys, "summary", "context_id"]].drop_duplicates()

    meta_datas = []
    for i in range(len(df)):
        meta_data = MetaData(tags={key: df.iloc[i][key] for key in meta_datas_keys})
        meta_datas.append(meta_data)
    return Context.from_documents(df["summary"].tolist(), meta_datas, df["context_id"].tolist())


def init_db(
    collection_name: str,
    contexts: Context,
    embedding_function: EmbeddingFunction = ef.DefaultEmbeddingFunction(),
) -> ChromaClient:
    """Initialize the database with the contexts."""
    chroma_client = ChromaClient()
    chroma_client.create_collection(collection_name, overwrite=True, embedding_function=embedding_function)
    chroma_client.insert_documents(
        collection_name,
        # Note: it is theoretically WRONG to pass `contexts` as argument,
        # because `vector_store_document` expects a `VectorStoreBatch` object.
        # Here it happens to work because both have the attribute `documents`,
        # and that's the only attribute used in the function `insert_documents`.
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
    embedding_function: EmbeddingFunction = ef.DefaultEmbeddingFunction(),
) -> list[Context]:
    """Get the contexts from the database."""
    if meta_datas != [MetaData()]:
        raise NotImplementedError(
            "Handling of meta_datas is not implemented yet. Look here for more info: https://docs.trychroma.com/guides#querying-a-collection"
        )
    return [
        Context.from_documents(chroma_client.query(collection_name, query, top_k, embedding_function))
        for query in query_list
    ]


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
    
    # make summary
    # TODO: track this part with mlflow?
    prompt_collection = PromptCollection.create_prompts(
        sys_prompts=sys_prompt["summarize"],
        user_prompts=unique_values,
        template_name=cfg.template_name,
    )
    responses = runner.run(prompt_collection)
    summ_mapping = {}
    for response, context in zip(responses, unique_values):
        summary = response.response
        # for debugging purpose
        # print("***************context***************")
        # print(context)
        # print("***************summary***************")
        # print(summary)
        # exit()
        summ_mapping[context] = summary
    
    uuid_mapping = {val: str(uuid.uuid4()) for val in unique_values}
    qa_dataset["context_id"] = qa_dataset["context"].map(uuid_mapping)
    qa_dataset["summary"] = qa_dataset["context"].map(summ_mapping)
    

    # define embedding function
    if False:
        embed_name = "all-mpnet-base-v2"
        embed_func = SentenceTransformerEmbeddingFunction(embed_name)
    else:
        embed_name = "default"
        embed_func = ef.DefaultEmbeddingFunction()
    ## Retrieve the context from the database
    context_collection = prepare_contexts(qa_dataset)
    chroma_client = init_db(cfg.vector_db.collection_name, context_collection, embed_func)

    query = [f"Question about {company_name}: {question}" for company_name, question in zip(qa_dataset["company_name"], qa_dataset["question"])]


    contexts = get_contexts_from_db(
        cfg.vector_db.collection_name, chroma_client, query, cfg.vector_db.top_k, embedding_function=embed_func,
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

    round1 = "round1" if cfg.dataset.language == "en" else "round1_de"
    prompt_collection = PromptCollection.create_prompts(
        sys_prompts=sys_prompt[round1],
        user_prompts=qa_dataset[question],
        contexts=contexts,
        meta_datas=meta_datas,
        template_name=cfg.template_name,
    )
    # prompt_collection.prompts = prompt_collection.prompts[:10]

    ## Run the Inference
    mlflow.set_tracking_uri(cfg.mlflow.uri)
    mlflow.set_experiment(experiment_name=cfg.mlflow.experiment_id)

    with mlflow.start_run():
        mlflow.log_params(flatten_dict(cfg))
        mlflow.log_params({
            "dataset_size": len(prompt_collection.prompts),
            "context_size": len(context_collection.documents),
            "embedding_function": embed_name,
        })

        with mlflow.start_span(name="root"):
            responses = runner.run(prompt_collection)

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
