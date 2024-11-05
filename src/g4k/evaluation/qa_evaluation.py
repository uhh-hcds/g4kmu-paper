"""Module for evaluation of QA datasets."""

import logging
import os

import hydra
from datasets import Dataset, load_dataset
from encourage.llm.inference_runner import BatchInferenceRunner
from encourage.prompts.prompt_collection import PromptCollection
from langchain_core.language_models import BaseLLM
from langfuse.callback import CallbackHandler
from vllm import LLM, SamplingParams

from g4k.evaluation.config import Config
from g4k.evaluation.metrics import ExactMatchMetric, Metric
from g4k.file_manager import FileManager
from g4k.utils import get_secret

logger = logging.getLogger(__name__)


class QAEvaluator:
    """Class to evaluate a QA dataset."""

    def __init__(self, qa_dataset: Dataset, llm_to_evaluate: BaseLLM, metric: Metric) -> None:
        self.qa_dataset = qa_dataset
        self.llm_to_evaluate = llm_to_evaluate
        self.metric = metric

        secret, public = (
            get_secret("LANGFUSE_SECRET_KEY"),
            get_secret("LANGFUSE_PUBLIC_KEY"),
        )
        self.langfuse_handler = CallbackHandler(
            secret_key=secret, public_key=public, host=os.getenv("LANGFUSE_HOST")
        )

    def run(self) -> float:
        """Run the evaluation on the QA dataset."""
        for qa_example in self.qa_dataset:
            question = qa_example["question"]
            answer = qa_example["answer"]
            prediction = self.llm_to_evaluate.generate(
                [question], callbacks=[self.langfuse_handler]
            )
            self.metric.update(prediction, answer)  # type: ignore
        return self.metric.compute()


class QABatchEvaluator:
    """Class to evaluate a QA dataset."""

    def __init__(
        self,
        qa_dataset: Dataset,
        llm_to_evaluate: BatchInferenceRunner,
        metric: Metric,
    ) -> None:
        self.qa_dataset = qa_dataset
        self.llm_to_evaluate = llm_to_evaluate
        self.metric = metric

        # secret, public = (
        #     get_secret("LANGFUSE_SECRET_KEY"),
        #     get_secret("LANGFUSE_PUBLIC_KEY"),
        # )
        # self.langfuse_handler = CallbackHandler(
        #     secret_key=secret, public_key=public, host=os.getenv("LANGFUSE_HOST")
        # )

    def run(self, sys_prompts: str, template_path: str, language: str) -> None:
        """Run the evaluation on the QA dataset."""
        q, c = ("question", "context") if language == "en" else ("question_de", "context_de")

        contexts = [{"context": context} for context in self.qa_dataset[c]]
        user_prompts = self.qa_dataset[q]

        prompt_collection = PromptCollection.create_prompts(
            sys_prompts=sys_prompts,
            user_prompts=user_prompts,
            contexts=contexts,
            template_name=template_path,
        )
        # the following line runs the llm; currently ignoring LangFuse callback
        self.responses = self.llm_to_evaluate.run(prompt_collection)

    def evaluate(self) -> float:
        """Evaluate the QA dataset."""
        predictions = [r.response[2:] for r in self.responses]

        answers = self.qa_dataset["answer"]
        for i, (p, a) in enumerate(zip(predictions, answers)):
            if not isinstance(a, str):
                print(f"warning: answer to question {i} is not a string.")
                continue
            key1 = "Die Antwort ist "
            key2 = "The answer is "
            key = key1 if key1 in p else key2 if key2 in p else None
            p = "unknown" if key is None else p.split(key)[-1][:-1]
            if i < 10:
                print("prediction: ", p)
                print("answer: ", a)
            self.metric.update(p, a)
        return self.metric.compute()


@hydra.main(version_base=None, config_path="../../../conf", config_name="defaults")
def main(cfg: Config) -> None:
    """Main function for evaluation of QA datasets."""
    # Load dataset from Huggingface
    qa_dataset = load_dataset(cfg.dataset.name, split=cfg.dataset.split).to_pandas()

    # root = Path("/home/ldap_users/mali/g4k/.nas/datasets/finqa_german")
    # df = pd.read_parquet(root / "test-00000-of-00001.parquet")
    # qa_dataset = Dataset.from_pandas(df)

    # llm_to_evaluate = Ollama(
    #     model="llama3.1",
    #     base_url="http://localhost:11434",
    #     temperature=0,
    # )

    # evaluator = QAEvaluator(qa_dataset, llm_to_evaluate, ExactMatchMetric())

    # the following line sets which GPU to use; vLLM has to use this global variable
    llm = LLM(
        model=cfg.model.model_name,
        gpu_memory_utilization=cfg.model.gpu_memory_utilization,
        max_model_len=cfg.model.max_model_len,
    )
    sampling_params = SamplingParams(
        temperature=cfg.model.temperature, max_tokens=cfg.model.max_tokens
    )
    runner = BatchInferenceRunner(llm, sampling_params)

    evaluator = QABatchEvaluator(qa_dataset, runner, ExactMatchMetric())

    ## Run the Inference
    sys_prompt = FileManager(cfg.sys_prompt_path).read()
    evaluator.run(
        sys_prompts=sys_prompt, template_path=cfg.template_name, language=cfg.dataset.language
    )

    # Save the output to hydra folder
    json_dump = [response.to_dict() for response in evaluator.responses.response_data]
    FileManager(cfg.output_file_path).dump_json(json_dump)

    # Do printing
    result = evaluator.evaluate()
    print(f"{result = }")


if __name__ == "__main__":
    main()
