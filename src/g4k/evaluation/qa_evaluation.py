"""Module for evaluation of QA datasets."""

import json
import logging
from pathlib import Path

import hydra
import mlflow
import pandas as pd
from datasets import load_dataset
from encourage import enable_mlflow_tracing
from encourage.llm import BatchInferenceRunner
from encourage.metrics import NumberMatch
from encourage.prompts import PromptCollection
from encourage.prompts.context import Context
from encourage.prompts.meta_data import MetaData
from vllm import LLM, SamplingParams

from g4k.evaluation.config import Config
from g4k.evaluation.postprocessing import extract_answer
from g4k.file_manager import FileManager
from g4k.utils import flatten_dict

logger = logging.getLogger(__name__)

config_path = str((Path(__file__).parents[3] / "conf").resolve())


@hydra.main(version_base=None, config_path=config_path, config_name="defaults")
def main(cfg: Config) -> None:
    """Main function for evaluation of QA datasets."""
    enable_mlflow_tracing()
    # Load dataset from Huggingface
    qa_dataset = load_dataset(cfg.dataset.name, split=cfg.dataset.split)

    # prepare prompt collection
    question, context, answer = (
        ("question", "context", "program_answer")
        if cfg.dataset.language == "en"
        else ("question_de", "context_de", "program_answer")
    )
    contexts = [Context.from_prompt_vars({"context": context}) for context in qa_dataset[context]]
    meta_datas = [
        MetaData({"reference_answer": x, "id": dataset_id})
        for x, dataset_id in zip(qa_dataset[answer], qa_dataset["id"])
    ]
    user_prompts = qa_dataset[question]

    sys_prompt = FileManager(cfg.sys_prompt_path).load_yaml()
    round1 = "round1" if cfg.dataset.language == "en" else "round1_de"
    prompt_collection = PromptCollection.create_prompts(
        sys_prompts=sys_prompt[round1],
        user_prompts=user_prompts,
        contexts=contexts,
        meta_datas=meta_datas,
        template_name=cfg.template_name,
    )

    llm = LLM(
        model=cfg.model.model_name,
        gpu_memory_utilization=cfg.model.gpu_memory_utilization,
        max_model_len=cfg.model.max_model_len,
        tensor_parallel_size=cfg.model.tensor_parallel_size,
        quantization=cfg.model.quantization,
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

            # Round 2
            user_prompts = [response.response for response in responses]
            prompt_collection2 = PromptCollection.create_prompts(
                sys_prompts=sys_prompt["round2"],
                user_prompts=user_prompts,
                meta_datas=meta_datas,
                template_name=cfg.template_name,
            )

            responses2 = runner.run(prompt_collection2)

        for response, response2, data in zip(responses, responses2, qa_dataset):
            response.meta_data["original_response"] = response.response
            response.meta_data["round2_sys_prompt"] = response2.sys_prompt
            response.meta_data["program_solution"] = data["program_solution"]
            extracted_response = response2.response.strip("\n")
            response.meta_data["extracted_response"] = extracted_response
            response.response = extract_answer(extracted_response, data["table"])

        metric = NumberMatch()
        result = metric(responses)
        for response, score in zip(responses, result.raw):
            response.meta_data["number_exact_match_score"] = score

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
