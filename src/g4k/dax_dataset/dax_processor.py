"""A script for processing DAX tables and initializing document processing for vector storage.

Usage:
    python -m g4k.dax_dataset.dax_processor
    --path_to_dax_data /path/to/dax_data/dax_raw.jsonl
    --collection_name dax-companies-with-raptor-retriever
"""

import argparse
from multiprocessing import Process
from pathlib import Path
from typing import Any

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.vector_stores.types import BasePydanticVectorStore
from llama_index.embeddings.text_embeddings_inference import TextEmbeddingsInference
from llama_index.llms.ollama import Ollama
from llama_index.packs.raptor import RaptorPack
from llama_index.packs.raptor.base import QueryModes
from tqdm import tqdm
from transformers import AutoTokenizer

from g4k.shared.file_manager import FileManager
from g4k.vector_store.qdrant import QdrantCustomClient


def init_models() -> tuple[Ollama, TextEmbeddingsInference, SentenceSplitter]:
    """Initialize models for document processing."""
    emb_tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-large-en-v1.5")
    text_splitter = SentenceSplitter(
        chunk_size=512, chunk_overlap=0, tokenizer=lambda x: emb_tokenizer.encode(x)
    )
    embed_model = TextEmbeddingsInference(
        model_name="",
        base_url="http://localhost:8081",
        timeout=1000000,
        embed_batch_size=4,
    )

    llm = Ollama(
        model="llama3.1:latest",
        request_timeout=2000,
        base_url="http://localhost:11434",
        temperature=0,
    )

    return (llm, embed_model, text_splitter)


def process_documents(
    base_path: Path,
    embed_model: TextEmbeddingsInference,
    llm: Ollama,
    vector_store: BasePydanticVectorStore,
    text_splitter: SentenceSplitter,
) -> None:
    """Process documents for a given path."""
    json_data = FileManager(base_path).load_jsonlines()
    document_list = [transform_to_document(x, {}) for x in json_data]
    unternehmen_set = list({eval(doc.text)["Unternehmen"] for doc in document_list})

    processes = []

    for unternehmen in tqdm(unternehmen_set):
        documents = [doc for doc in document_list if eval(doc.text)["Unternehmen"] == unternehmen]
        process = Process(
            target=call_raptor_pack,
            args=(
                documents,
                vector_store,
                embed_model,
                text_splitter,
                llm,
            ),
        )
        processes.append(process)
        process.start()

    # Join all processes
    for process in processes:
        process.join()


def call_raptor_pack(
    documents: list[Any],
    vector_store: BasePydanticVectorStore,
    embed_model: TextEmbeddingsInference,
    text_splitter: SentenceSplitter,
    llm: Ollama,
) -> None:
    """Call RaptorPack for a given set of documents."""
    RaptorPack(
        documents,
        embed_model=embed_model,
        llm=llm,
        vector_store=vector_store,
        similarity_top_k=3,
        mode=QueryModes.collapsed,
        transformations=[text_splitter],
    )


def transform_to_document(data: dict[str, Any], metadata: dict[str, Any]) -> Document:
    """Transform data to a Document object."""
    doc = Document(text=str(data), metadata=metadata)  # type: ignore
    doc.metadata["Title"] = data.get("Unternehmen")
    doc.metadata["Description"] = (
        f"Die wichtigsten Finanzdaten von {doc.metadata['Title']} auf einen Blick"
    )
    doc.metadata["Profile"] = data.get("Unternehmen")
    return doc


if __name__ == "__main__":
    argparser = argparse.ArgumentParser(
        description="Process DAX tables and initialize document processing."
    )
    argparser.add_argument(
        "--path_to_dax_data",
        type=str,
        default="/media/NAS/projects/g4k/datasets/DAX_tables",
        help="Base directory for input and output files",
    )
    argparser.add_argument(
        "--collection_name",
        type=str,
        default="dax-companies-with-raptor-retriever",
        help="Name of the Qdrant collection.",
    )
    args = argparser.parse_args()

    base_path = Path(args.path_to_dax_data)

    ## Create Models
    llm, embed_model, text_splitter = init_models()

    ## Create Vector Store
    qdrant_custom_client = QdrantCustomClient()
    qdrant_custom_client.create_collection(args.collection_name, size=768, overwrite=True)
    llama_index_vector_store = qdrant_custom_client.get_llama_index_class(args.collection_name)

    process_documents(base_path, embed_model, llm, llama_index_vector_store, text_splitter)

    llama_index_vector_store.client.close()
