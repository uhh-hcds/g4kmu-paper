"""RAGAS evaluation framework pipeline."""

import logging
from dataclasses import dataclass
from typing import Any

from datasets import load_dataset
from langchain.docstore.document import Document
from langchain_core.embeddings import Embeddings as LangchainEmbeddings
from langchain_core.language_models import BaseLanguageModel as LangchainLLM
from ragas.testset.evolutions import conditional, multi_context, reasoning, simple
from ragas.testset.generator import TestsetGenerator

from g4k.evaluation.customs import (
    custom_examples,
    filter_question_custom_prompt,
    multi_context_question_prompt_custom_examples,
)

logger = logging.getLogger(__name__)


@dataclass
class RAGASConfig:
    """Configuration for the RAGAS evaluation framework."""

    dataset: str
    generator_llm: dict
    critic_llm: dict
    embedding_model: str
    subset_percentage: int | None
    test_size: int
    distribution: dict
    with_debug: bool
    output_file_path: str


class RAGASCreationPipeline:
    """Pipeline for the RAGAS evaluation framework."""

    def __init__(
        self,
        dataset: str,
        generator_llm: LangchainLLM,
        critic_llm: LangchainLLM,
        embedding_model: LangchainEmbeddings,
        dataset_entry_key: str = "page_content",
        meta_data_keys: list[str] = [],
        dataset_split: str = "train",
        subset_percentage: int | None = None,
    ) -> None:
        dataset_split_str = dataset_split
        if subset_percentage:
            dataset_split_str = f"{dataset_split}[:{subset_percentage}]"
        self.dataset = load_dataset(dataset, split=dataset_split_str)
        self.dataset = self.__convert_to_langchain_documents(
            entry_key=dataset_entry_key, meta_data_keys=meta_data_keys
        )
        self.generator_llm = generator_llm
        self.critic_llm = critic_llm
        self.embedding_model = embedding_model

    def __convert_to_langchain_documents(
        self, entry_key: str, meta_data_keys: list[str]
    ) -> list[Document]:
        """Convert a list of documents to Langchain documents."""
        return [
            Document(
                page_content=entry[entry_key],
                metadata={key: entry.get(key, None) for key in meta_data_keys},
            )
            for entry in self.dataset
        ]

    def __get_distribution(self, distribution: dict) -> dict:
        """Get the distribution of the test set."""

        def replace_keys_with_classes(d: dict, key_to_class_map: dict) -> dict:
            return {key_to_class_map.get(k, k): v for k, v in d.items()}

        def replace_prompts(d: dict, custom_examples: list[dict[str, Any]]) -> dict:
            for k in d:
                k.question_answer_prompt.examples = custom_examples
            if multi_context in d:
                multi_context.multi_context_question_prompt.examples = (
                    multi_context_question_prompt_custom_examples
                )
            return d

        key_to_class_map = {
            "simple": simple,
            "reasoning": reasoning,
            "multi_context": multi_context,
            "conditional": conditional,
        }

        distribution = replace_keys_with_classes(distribution, key_to_class_map)

        return replace_prompts(distribution, custom_examples)

    def generate_test_set(self, test_size: int, distribution: dict, with_debug: bool) -> None:
        """Generate a test set for the RAGAS evaluation framework."""
        distributions = self.__get_distribution(distribution)
        generator = TestsetGenerator.from_langchain(
            self.generator_llm,
            self.critic_llm,
            embeddings=self.embedding_model,
        )

        for evolution in distributions:
            generator.init_evolution(evolution=evolution)
            evolution.question_filter.filter_question_prompt = filter_question_custom_prompt

        logger.info(
            f"Generating test set (N = {test_size}) with following distributions: {distribution}"
        )
        self.test_results = generator.generate_with_langchain_docs(
            self.dataset,
            test_size=test_size,
            distributions=distributions,
            with_debugging_logs=with_debug,
        )

    def save_results(self, output_path: str) -> None:
        """Save the results of the test set to a CSV file."""
        df = self.test_results.to_pandas()
        df.to_csv(output_path, index=False)
