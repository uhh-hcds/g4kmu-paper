"""Module for evaluation of QA datasets."""

import json
import logging
from pathlib import Path

import hydra
import mlflow
from datasets import load_dataset
from encourage.llm import BatchInferenceRunner
from encourage.prompts import PromptCollection
from vllm import LLM, SamplingParams

from g4k.evaluation.config import Config
from g4k.evaluation.number_match import NumberMatch
from g4k.evaluation.postprocessing import extract_answer
from g4k.file_manager import FileManager
from g4k.utils import flatten_dict

logger = logging.getLogger(__name__)

config_path = str((Path(__file__).parents[3] / "conf").resolve())


@hydra.main(version_base=None, config_path=config_path, config_name="defaults")
def main(cfg: Config) -> None:
    """Main function for evaluation of QA datasets."""
    # Load dataset from Huggingface
    # no need to convert to pandas - use load_dataset(...).select(range(10)) if needed
    qa_dataset = load_dataset(cfg.dataset.name, split=cfg.dataset.split)  # .select(range(10))

    # prepare prompt collection
    q, c, a = (
        ("question", "context", "program_answer")
        if cfg.dataset.language == "en"
        else ("question_de", "context_de", "program_answer")
    )
    contexts = [{"context": context} for context in qa_dataset[c]]
    user_prompts = qa_dataset[q]

    sys_prompt = FileManager(cfg.sys_prompt_path).load_yaml()
    round1 = "round1" if cfg.dataset.language == "en" else "round1_de"
    prompt_collection = PromptCollection.create_prompts(
        sys_prompts=sys_prompt[round1],
        user_prompts=user_prompts,
        contexts=contexts,
        template_name=cfg.template_name,
        # convert to string prevents Nones
        meta_datas=[{"reference_answer": str(x)} for x in qa_dataset[a]],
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

    metric = NumberMatch()
    ## Run the Inference
    mlflow.set_tracking_uri(cfg.mlflow.uri)
    mlflow.set_experiment(experiment_name=cfg.mlflow.experiment_id)

    with mlflow.start_run():
        mlflow.log_params(flatten_dict(cfg))
        mlflow.log_params({"dataset_size": len(qa_dataset)})

        responses = runner.run(prompt_collection)

        # Round 2
        user_prompts = [response.response for response in responses]
        prompt_collection2 = PromptCollection.create_prompts(
            sys_prompts=sys_prompt["round2"],
            user_prompts=user_prompts,
            # TODO: the next line can be removed when the bug in `encourage` is fixed
            contexts=[{} for _ in user_prompts],
            template_name=cfg.template_name,
        )

        responses2 = runner.run(prompt_collection2)

        for response, response2, data in zip(responses, responses2, qa_dataset):
            response.meta_data["original_response"] = response.response
            response.meta_data["round2_sys_prompt"] = response2.sys_prompt
            response.meta_data["program_solution"] = data["program_solution"]
            extracted_response = response2.response.strip()
            response.meta_data["extracted_response"] = extracted_response
            response.response = extract_answer(extracted_response, data["table"])

        result = metric(responses)
        for response, score in zip(responses, result.raw):
            response.meta_data["number_exact_match_score"] = score

        # Save the output to hydra folder
        json_dump = [response.to_dict() for response in responses.response_data]
        FileManager(cfg.output_file_path).dump_json(json_dump)

        # Do printing
        mlflow.log_metric(metric.name, result.score)
        mlflow.log_text(json.dumps(json_dump, ensure_ascii=True), "responses.json")
        print(f"result={result.score}")


if __name__ == "__main__":
    main()
