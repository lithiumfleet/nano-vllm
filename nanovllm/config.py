import os
from dataclasses import dataclass, field
from transformers import AutoConfig
from typing import Literal


@dataclass
class QuantConfig:
    quant_type: Literal["int8"] | None = None
    quant_args: dict = field(default_factory=dict)

_quant_config: QuantConfig | None = None

def use_quant_config():
    global _quant_config
    if _quant_config is None:
        raise RuntimeError("can not use config before init")
    return _quant_config

def set_quant_config(quant_args: dict):
    _quant_config = use_quant_config()
    for k in quant_args.keys():
        _quant_config.quant_args[k] = quant_args[k]

def _init_quant_config(**kwargs):
    global _quant_config
    _quant_config = QuantConfig(**kwargs)


@dataclass(slots=True)
class Config:
    model: str
    quant_type: Literal["int8"] | None = None
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
        _init_quant_config(quant_type=self.quant_type)
