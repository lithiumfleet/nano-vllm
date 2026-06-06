import os
from glob import glob
import torch
from torch import nn
from safetensors import safe_open

from nanovllm.config import use_quant_config


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    param.data.copy_(loaded_weight)


def can_quant(weight_name):
    if "_proj" in weight_name:
        return True
    return False


def load_model(model: nn.Module, path: str):
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    for file in glob(os.path.join(path, "*.safetensors")):
        with safe_open(file, "pt", "cpu") as f:
            for weight_name in f.keys():
                for k in packed_modules_mapping:
                    if k in weight_name:
                        v, shard_id = packed_modules_mapping[k]
                        param_name = weight_name.replace(k, v)
                        param = model.get_parameter(param_name)
                        weight_loader = getattr(param, "weight_loader")
                        loaded_weight = f.get_tensor(weight_name)
                        if use_quant_config().quant_type == "int8" and can_quant(weight_name):
                            scale = loaded_weight.abs().max() / 127
                            loaded_weight = (
                                (loaded_weight / scale)
                                .round()
                                .clamp(-128, 127)
                                .to(torch.int8)
                            )
                            param.weight_scale = scale
                        weight_loader(param, loaded_weight, shard_id)
                        break
                else:
                    param = model.get_parameter(weight_name)
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    loaded_weight = f.get_tensor(weight_name)
                    if use_quant_config().quant_type == "int8"  and can_quant(weight_name):
                        scale = loaded_weight.abs().max() / 127
                        loaded_weight = (
                            (loaded_weight / scale)
                            .round()
                            .clamp(-128, 127)
                            .to(torch.int8)
                        )
                        param.weight_scale = scale
                    weight_loader(param, loaded_weight)
