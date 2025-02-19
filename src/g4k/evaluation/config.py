"""Configuration dataclasses for the hydra modules."""

from dataclasses import dataclass, field


@dataclass
class Model:
    """Model configuration."""

    model_name: str
    model_name_short: str
    gpu_memory_utilization: float
    temperature: float
    max_tokens: int
    max_model_len: int
    top_p: float = 0.95
    tensor_parallel_size: int = 1
    quantization: str | None = None
    tool_call_parser: str | None = None


@dataclass
class Dataset:
    """Dataset configuration."""

    name: str
    split: str
    language: str
    metadata_keys: list[str] = field(default_factory=list)


@dataclass
class MLFlowConfig:
    """MLFlow configuration."""

    experiment_id: str
    uri: str


@dataclass
class VectorDB:
    """VectorDB configuration."""

    collection_name: str
    top_k: int
    embedding_function: str = "default"
    use_instruction_for_embedding: bool = False
    context_summarization: bool = False


@dataclass
class Config:
    """Configuration dataclass for the hydra modules."""

    model: Model
    dataset: Dataset
    mlflow: MLFlowConfig
    vector_db: VectorDB
    sys_prompt_path: str
    output_file_path: str
    template_name: str
    vllm_port: int
    base_url: str
