from .lenet import *
from .vgg import *
from .resnet import *
from .llama import llama_2_7b_hf, llama_1_7b_hf, llama_3_2_1b_hf, llama_3_1_8b_hf, qwen2_5_7b_hf
from .mlp import *
llm_models = ['llama_2_7b_hf', 'llama_1_7b_hf', 'llama_3_1_8b_hf', 'qwen2_5_7b_hf']

llm_models_hf_path = {
    'llama_2_7b_hf': "/mnt/cs_dsns_public/share/group_cuiyunhe/LLM_Weights/Huggingface/Llama-2-7b-hf",
    'llama_1_7b_hf': "/mnt/cs_dsns_public/share/group_cuiyunhe/LLM_Weights/Modelscope/hub/skyline2006/llama-7b",
    'llama_3_1_8b_hf': "/mnt/cs_dsns_public/share/group_cuiyunhe/LLM_Weights/Modelscope/hub/LLM-Research/Meta-Llama-3___1-8B",
    'qwen2_5_7b_hf': "/mnt/cs_dsns_public/share/group_cuiyunhe/LLM_Weights/Huggingface/models--Qwen--Qwen2.5-7B/snapshots/d149729398750b98c0af14eb82c78cfe92750796",
}