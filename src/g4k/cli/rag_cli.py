"""Simple RAG pipeline with CLI input.

You can call it from the command line with a question as an argument like this:

  $ python g4k/rag_cli.py "Where is Atlantis?"

"""

import asyncio
from operator import itemgetter
from pathlib import Path
from typing import Any, Callable

import nest_asyncio
import qdrant_client
import typer
from langchain_core.messages.system import SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import (
    Runnable,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)
from langchain_openai import ChatOpenAI
from llama_index.embeddings.text_embeddings_inference import TextEmbeddingsInference
from llama_index.llms.together import TogetherLLM
from llama_index.packs.raptor import RaptorRetriever
from llama_index.packs.raptor.base import QueryModes
from llama_index.vector_stores.qdrant import QdrantVectorStore
from pydantic.v1.types import SecretStr
from rich import print


# just turn a list of retrieved documents into a string
def formatting_retrieved_documents(documents: list[str]) -> str:
    """Format the retrieved documents into a single string."""
    context = ""
    for doc in documents:
        context += "\n--------------NEUES DOKUMENT----------------\n" + doc
    return context


def get_retriever(
    embed_model: TextEmbeddingsInference, api_key: str, vector_store: QdrantVectorStore
) -> Callable[[Any], Any]:
    """Create a function for retrieving documents using raptor."""
    retriever = RaptorRetriever(
        [],
        embed_model=embed_model,
        # llm=OpenAI(model="gpt-3.5-turbo", temperature=0.1),
        llm=TogetherLLM(
            model="meta-llama/Llama-3-8b-chat-hf",
            temperature=0,
            api_key=api_key,
            base_url="https://api.together.xyz/v1",
        ),
        vector_store=vector_store,
        similarity_top_k=3,
        mode=QueryModes.collapsed,
    )

    async def aretrieve_from_raptor(query: str, config: dict) -> list[str]:
        docs = await retriever.aretrieve(query)
        docs_text = [doc.text for doc in docs]
        return docs_text

    def retrieve_from_raptor(query: str, config: dict) -> list[str]:
        return asyncio.run(aretrieve_from_raptor(query, config))

    return retrieve_from_raptor  # type: ignore


def setup_rag_chain() -> Runnable:
    """Set up a langchain pipeline for RAG."""
    parser = StrOutputParser()

    # we need to update this based on Isabell's changes to the secrets handling
    with open(Path(__file__).parent.parent / "langchain_rag/.your_api.txt", "r") as file:
        api_key = file.read()

    llm = ChatOpenAI(
        model="meta-llama/Llama-3-8b-chat-hf",
        temperature=0,
        api_key=SecretStr(api_key),  # type: ignore
        base_url="https://api.together.xyz/v1",
    )

    client = qdrant_client.QdrantClient(
        "http://localhost:6333",  # For Qdrant Cloud, None for local instance
    )
    aclient = qdrant_client.AsyncQdrantClient("http://localhost:6333")

    # bge-large
    embed_model = TextEmbeddingsInference(
        model_name="",
        base_url="http://127.0.0.1:8081",
        timeout=60,  # timeout in seconds
        embed_batch_size=2,  # batch size for embedding
    )

    vector_store = QdrantVectorStore(
        client=client,
        collection_name="dax-companies-with-raptor-retriever",
        aclient=aclient,
    )

    retrieval_function = get_retriever(embed_model, api_key, vector_store)
    llama_index_retriever: RunnableLambda = RunnableLambda(retrieval_function)

    template = """Frage: {question}

    Kontext: ```{context}```
    """

    # this messages-runnable requires a `question`, `context` and `history` keys in the input
    rag_prompt_with_memory = ChatPromptTemplate.from_messages(
        [
            SystemMessage(
                """Sie sind ein hilfreicher Assistent.
                 Sie erhalten einen Kontext aus einer externen Datenbank.
                 Die einzelnen Elemente des Kontextes beginnen jeweils mit
                 --- NEUES DOKUMENT ---

                Verwenden Sie den Kontext, um die Frage zu beantworten.
                Wenn der Kontext nicht alle Informationen enthält,
                dann sagen Sie, dass Sie nicht genug Informationen haben,
                um die Frage zu beantworten.
                Versuchen Sie nicht, Informationen zu erfinden."""
            ),
            MessagesPlaceholder("history"),
            ("human", template),
        ]
    )

    # somehow it is important to call this function before running the pipeline, but not
    # at the top of the file
    nest_asyncio.apply()
    rag_chain: Runnable = (
        RunnableParallel(
            {
                "question": itemgetter("question"),
                "retrieved_documents": itemgetter("question") | llama_index_retriever,
                "history": itemgetter("history"),
            }  # type: ignore
        )
        | RunnablePassthrough.assign(
            context=itemgetter("retrieved_documents")
            | RunnableLambda(formatting_retrieved_documents)
        )
        | RunnableParallel(
            {
                "completion": rag_prompt_with_memory | llm | parser,
                "retrieved_documents": itemgetter("retrieved_documents"),
            }  # type: ignore
        )
    )

    return rag_chain


def rag_cli(question: str) -> None:
    """Run the RAG pipeline with CLI input."""
    rag_chain = setup_rag_chain()
    rag_output = rag_chain.invoke({"question": question, "history": []})
    print(rag_output)


if __name__ == "__main__":
    typer.run(rag_cli)
