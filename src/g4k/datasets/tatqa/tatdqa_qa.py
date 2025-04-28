"""FinQA dataset model."""

import uuid
from typing import Optional

import pandas as pd
from encourage.llm import BatchInferenceRunner, ResponseWrapper
from encourage.prompts.context import Document
from encourage.prompts.meta_data import MetaData
from encourage.rag import RAGMethod
from pydantic import BaseModel

from g4k.datasets.base.dataset_interface import DatasetCollectionInterface


class TatQADatasetSample(BaseModel):
    """TatQA dataset model."""

    id: str
    query: str
    answer: str
    text: Optional[str] = None
    question: str
    sys_prompt: Optional[str] = None
    context: Optional[str] = None
    question_de: Optional[str] = None
    context_de: Optional[str] = None
    answer_de: Optional[str] = None
    context_id: Optional[str] = None


class TatQADatasetCollection(DatasetCollectionInterface):
    """Collection of TatQA dataset samples.

    Source: https://nextplusplus.github.io/TAT-DQA/
    """

    def __init__(
        self,
        df: pd.DataFrame,
        retrieval_instruction: Optional[str] = "",
        meta_data_keys: list[str] = [],
    ) -> None:
        """Initialize the dataset collection."""
        self.meta_data_keys = meta_data_keys
        self.retrieval_instruction = retrieval_instruction

        # Create samples from DataFrame records
        self.samples = [TatQADatasetSample(**record) for record in df.to_dict(orient="records")]

        # Create context IDs for each sample
        self.create_context_ids()

        # Create metadata and prepare user prompts using samples
        self.prompt_meta_data = self.create_prompt_meta_data()
        self.user_prompts = [sample.question for sample in self.samples]
        self.context_collection = self.prepare_contexts_for_db()

    def get_context_collection(self) -> list[str]:
        """Get the context collection."""
        return self.context_collection

    def get_data_frame(self) -> pd.DataFrame:
        """Get the DataFrame."""
        return pd.DataFrame([sample.dict() for sample in self.samples])

    def create_context_ids(self) -> None:
        """Create context ID for each sample and adds them to the Pydantic model."""
        context_dict = {}
        for sample in self.samples:
            if sample.context not in context_dict:
                context_dict[sample.context] = str(uuid.uuid4())
            sample.context_id = context_dict[sample.context]

    def create_prompt_meta_data(self) -> list[MetaData]:
        """Create metadata from samples."""
        meta_datas = []
        for _, sample in enumerate(self.samples):
            meta_data = MetaData(
                {
                    "reference_answer": sample.answer,
                    "id": sample.id,
                    "reference_document": Document(
                        id=uuid.UUID(sample.context_id),
                        content=sample.context,
                    ),
                }
            )
            meta_datas.append(meta_data)
        return meta_datas

    def prepare_contexts_for_db(self) -> list[Document]:
        """Prepare contexts from samples for the vector database."""
        context_collection = []
        for sample in self.samples:
            if sample.context:
                context = Document(
                    id=sample.context_id,
                    content=sample.context,
                    meta_data=MetaData(
                        {key: getattr(sample, key, None) for key in self.meta_data_keys}
                    ),
                )
                context_collection.append(context)
        return context_collection

    def run(
        self,
        rag_method_instance: RAGMethod,
        runner: BatchInferenceRunner,
        sys_prompt: dict,
        template_name: str,
    ) -> list[ResponseWrapper]:
        """Run the dataset."""
        retrieval_instruction = self._generate_retrieval_queries()
        return rag_method_instance.run(  # type: ignore
            runner,
            sys_prompt["round1"],
            self.user_prompts,
            self.prompt_meta_data,
            retrieval_instruction=retrieval_instruction,
            template_name=template_name,
        )

    def _generate_retrieval_queries(self) -> list[str]:
        """Generate queries from dataset."""
        queries = [sample.question for sample in self.samples]
        if self.retrieval_instruction:
            queries = [f"Instruct: {self.retrieval_instruction}\nQuery: {q}" for q in queries]
        return queries
