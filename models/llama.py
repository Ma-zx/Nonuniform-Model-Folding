from transformers import LlamaForCausalLM, LlamaConfig
from transformers.models.llama.modeling_llama import LlamaAttention, LlamaMLP

from torch import nn
import torch
from torch import Tensor
from typing import Any
from functools import wraps
from functools import partial
from typing import Any, Callable, List, Optional, Type, Union

__all__ = ['llama_2_7b_hf', 'llama_1_7b_hf', 'llama_3_1_8b_hf', 'llama_3_2_1b_hf', 'qwen2_5_7b_hf']

def clean_llama_kwargs(func):
    @wraps(func)
    def wrapper(**kwargs):
        valid_kwargs = ['weight', 'cache_path']
        extra_kwargs = {k: kwargs[k] for k in kwargs if k not in valid_kwargs}
        if extra_kwargs:
            print(f"Removed unsupported kwargs: {list(extra_kwargs.keys())}")
            kwargs = {k: kwargs[k] for k in kwargs if k in valid_kwargs}
        return func(**kwargs)
    return wrapper

@clean_llama_kwargs
def llama_2_7b_hf(**kwargs: Any) -> LlamaForCausalLM:
    model =  LlamaForCausalLM.from_pretrained(
        pretrained_model_name_or_path="/LLM_Weights/Huggingface/Llama-2-7b-hf" if kwargs.get('weight', None) is None else kwargs['weight'],
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map="cpu",
        )
    model.seqlen = model.config.max_position_embeddings
    return model


@clean_llama_kwargs
def llama_1_7b_hf(**kwargs: Any) -> LlamaForCausalLM:
    if kwargs.get('weight', None) is None:
        model = LlamaForCausalLM.from_pretrained(
            pretrained_model_name_or_path="/LLM_Weights/Modelscope/hub/skyline2006/llama-7b",
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            device_map="cpu",
        )
    else:
        config = LlamaConfig.from_pretrained(kwargs['weight'], cache_dir=kwargs['cache_path'])
        model = LlamaForCausalLM(config)
        state_dict = torch.load(f"{kwargs['weight']}/pytorch_model.bin", weights_only=True)
        model = resize_model_params(model, state_dict)
        model.load_state_dict(state_dict, strict=False)
        
    model.seqlen = model.config.max_position_embeddings
    print(f"model.seqlen: {model.seqlen}")
    return model


@clean_llama_kwargs
def llama_3_1_8b_hf(**kwargs: Any) -> LlamaForCausalLM:
    model =  LlamaForCausalLM.from_pretrained(
        pretrained_model_name_or_path="/LLM_Weights/Modelscope/hub/LLM-Research/Meta-Llama-3___1-8B" if kwargs.get('weight', None) is None else kwargs['weight'],
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map="cpu",
        )
    # model.seqlen = model.config.max_position_embeddings
    model.seqlen = 2048
    return model

@clean_llama_kwargs
def llama_3_2_1b_hf(**kwargs: Any) -> LlamaForCausalLM:
    model =  LlamaForCausalLM.from_pretrained(
        pretrained_model_name_or_path="meta-llama/Llama-3.2-1B" if kwargs.get('weight', None) is None else kwargs['weight'],
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map="cpu",
        )
    # model.seqlen = model.config.max_position_embeddings
    model.seqlen = 2048
    return model



def resize_model_params(model: nn.Module, state_dict: dict) -> nn.Module:

    for name, param in model.named_parameters():
        if name in state_dict:
            print(f"Resizing {name}...")
            target_shape = state_dict[name].shape
            if param.shape != target_shape:
                print(f"from {param.shape} to {target_shape}")
                module_path, param_name = name.rsplit('.', 1)
                module = model
                for component in module_path.split('.'):
                    module = getattr(module, component)
                
                new_param = nn.Parameter(torch.empty(target_shape, dtype=param.dtype, device=param.device))
                nn.init.normal_(new_param, mean=0.0, std=0.02) 
                setattr(module, param_name, new_param)
    
    return model
if __name__ == "__main__":
    model = llama_3_1_8b_hf()
    print(model)


@clean_llama_kwargs
def qwen2_5_7b_hf(**kwargs: Any):
    from transformers import Qwen2ForCausalLM
    model = Qwen2ForCausalLM.from_pretrained(
        pretrained_model_name_or_path=(
            "/LLM_Weights/Huggingface/models--Qwen--Qwen2.5-7B/snapshots/d149729398750b98c0af14eb82c78cfe92750796"
            if kwargs.get('weight', None) is None else kwargs['weight']
        ),
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map="cpu",
    )
    model.seqlen = model.config.max_position_embeddings
    return model
