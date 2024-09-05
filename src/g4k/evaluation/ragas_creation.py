"""Script to create a synthetic evaluation dataset using RAGAS from the DAX dataset."""

import logging

import hydra
from hydra.core.config_store import ConfigStore
from langchain_community.llms.ollama import Ollama
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from omegaconf import DictConfig

from g4k.evaluation.ragas_create_pipeline import RAGASConfig, RAGASCreationPipeline

logger = logging.getLogger(__name__)

cs = ConfigStore.instance()
cs.store(name="evaluation_ragas", node=RAGASConfig)


@hydra.main(version_base=None, config_path="../../../conf/evaluation", config_name="ragas_dax")
def main(cfg: DictConfig) -> None:
    """Main function for the dataset creation.

    Note: The output, including all run-related information, is stored in the outputs folder.
    """
    logger.info(f"Config: {"-" * 20}\n{cfg}\n{"-" * 20}")

    generator_llm = Ollama(
        model=cfg.generator_llm["model_name"],
        base_url=f"http://localhost:{cfg.generator_llm['port']}",
    )

    critic_llm = generator_llm
    if cfg.generator_llm != cfg.critic_llm:
        critic_llm = Ollama(
            model=cfg.critic_llm["model_name"],
            base_url=f"http://localhost:{cfg.critic_llm['port']}",
        )

    embedding_model = HuggingFaceEmbeddings(
        model_name=cfg.embedding_model, model_kwargs={"device": "cpu"}
    )

    pipeline = RAGASCreationPipeline(
        dataset=cfg.dataset,
        generator_llm=generator_llm,
        critic_llm=critic_llm,
        embedding_model=embedding_model,
        dataset_entry_key="raw",
        meta_data_keys=["metric", "company"],
        subset_percentage=cfg.subset_percentage,
    )
    logger.info("Generating test set...")
    pipeline.generate_test_set(
        test_size=cfg.test_size,
        distribution=cfg.distribution,
        with_debug=cfg.with_debug,
    )
    pipeline.save_results(cfg.output_file_path)


if __name__ == "__main__":
    main()
