import torch
import transformers
import time
import numpy as np
from typing import Dict, Optional, Sequence

DEFAULT_PAD_TOKEN = "[PAD]"
DEFAULT_EOS_TOKEN = "</s>"
DEFAULT_BOS_TOKEN = "<s>"
DEFAULT_UNK_TOKEN = "<unk>"

MAX_MEMORY={0:"80GiB", 1:"80GiB", "cpu": "30GB"}

def get_special_token(tokenizer):
    special_tokens_dict = dict()
    if tokenizer.pad_token is None:
        special_tokens_dict["pad_token"] = DEFAULT_PAD_TOKEN
    if tokenizer.eos_token is None:
        special_tokens_dict["eos_token"] = DEFAULT_EOS_TOKEN
    if tokenizer.bos_token is None:
        special_tokens_dict["bos_token"] = DEFAULT_BOS_TOKEN
    if tokenizer.unk_token is None:
        special_tokens_dict["unk_token"] = DEFAULT_UNK_TOKEN
    return special_tokens_dict

def smart_tokenizer_and_embedding_resize(
    special_tokens_dict: Dict,
    tokenizer: transformers.PreTrainedTokenizer,
    model: transformers.PreTrainedModel,
):
    """Resize tokenizer and embedding.

    Note: This is the unoptimized version that may make your embedding size not be divisible by 64.
    """
    num_new_tokens = tokenizer.add_special_tokens(special_tokens_dict)
    model.resize_token_embeddings(len(tokenizer))

    if num_new_tokens > 0:
        input_embeddings = model.get_input_embeddings().weight.data
        output_embeddings = model.get_output_embeddings().weight.data

        input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)
        output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)

        input_embeddings[-num_new_tokens:] = input_embeddings_avg
        output_embeddings[-num_new_tokens:] = output_embeddings_avg


def profile_recompute():
    input_times = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    input_strs = ["hello " * t for t in input_times]
    
    # model_path = "/home/hadoop-hdp/codes/LLM-models/LLaMA-2-13b/Llama-2-13b-chat-hf"

    model_path = "/workspace/LLM-models/LLaMA-2-7b/Llama-2-7b-hf"
    print("model: ", model_path)
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path)
    model = transformers.LlamaForCausalLM.from_pretrained(model_path, device_map='auto', max_memory=MAX_MEMORY)
    smart_tokenizer_and_embedding_resize(
                special_tokens_dict=get_special_token(tokenizer),
                tokenizer=tokenizer,
                model=model,
            )
    print("load model and tokenizer")

    inputs = [
        tokenizer(
            text,
            return_tensors='pt', 
            padding='longest', 
            max_length=tokenizer.model_max_length,
        ) for text in input_strs
    ] # input_id, attention_mask
    input_length = [
        len(i.input_id) for i in inputs
    ]
    prefill_times = []
    for i in inputs:
        start = time.time()
        model.generate(
            **i,
            max_new_tokens=1,
        )
        torch.cuda.synchronize()
        end = time.time()
        prefill_times.append(end-start)

    # 拟合一次函数
    fits = np.polyfit(input_length, prefill_times, 1)
    print("token length: ", input_length)
    print("prefill_times: ", prefill_times)
    print("recompute fun: y = %f * x + %f" % (fits[0], fits[1]))
    

def profile_swap():
    pass

def main():
    profile_recompute()
    # profile_swap()
    # pass

main()