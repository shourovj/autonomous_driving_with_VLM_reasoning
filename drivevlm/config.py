from dataclasses import dataclass


@dataclass
class PipelineConfig:
    model_id: str
    device: str = "auto"  # "cuda", "cpu", or "auto"
    quantize_4bit: bool = False
    max_new_tokens: int = 512
    seed: int = 42



