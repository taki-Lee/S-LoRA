import torch
import transformers
import time
import numpy as np
from typing import Dict, Optional, Sequence
import nvtx

DEFAULT_PAD_TOKEN = "[PAD]"
DEFAULT_EOS_TOKEN = "</s>"
DEFAULT_BOS_TOKEN = "<s>"
DEFAULT_UNK_TOKEN = "<unk>"

MAX_MEMORY={0:"23GiB", 1:"23GiB", "cpu": "30GB"}
# MAX_MEMORY={0:"23GiB"}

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
    seq_length = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    batch_sizes = [1, 2, 4, 8, 12, 16, 20, 24, 28, 32]
    input_strs = ["hello " * t for t in seq_length]
    
    model_path = "/workspace/LLM-models/LLaMA-2-7b/Llama-2-7b-hf"
    print("model: ", model_path)
    with nvtx.annotate(f"loading tokenzier", color='gray'):
        tokenizer = transformers.AutoTokenizer.from_pretrained(model_path)
    with nvtx.annotate(f"loading llama", color='gray'):
        model = transformers.LlamaForCausalLM.from_pretrained(model_path, device_map='auto', max_memory=MAX_MEMORY)
        # model = transformers.LlamaForCausalLM.from_pretrained(model_path, device_map='cuda')
    
    # exit()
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

    prefill_times = []
    for bs in batch_sizes:
        text = [input_strs[7]] * bs
        inputs = tokenizer(
                    text,
                    return_token_type_ids=False,
                    return_tensors='pt', 
                    padding='longest', 
                    max_length=tokenizer.model_max_length,
                ).to("cuda")
        
        # print(inputs)
        # print(len(inputs))
        print("start batch size ", bs)
        with nvtx.annotate(f"batch size={bs}", color='green'):
            # repeat = 100
            # start = time.time()
            # for _ in range(repeat):
            #     o = model.generate(
            #         **inputs,
            #         max_new_tokens=1,
            #     )
            # torch.cuda.synchronize()
            # end = time.time()
            # prefill_time = (end-start)/repeat * 1000
            # print("prefill time: ", prefill_time)

            repeat = 2
            output_len = 128
            start = time.time()
            for _ in range(repeat):
                o = model.generate(
                    **inputs,
                    max_new_tokens=output_len,
                )
            torch.cuda.synchronize()
            end = time.time()
            decode_time = (end-start)/repeat * 1000 / output_len
            print("decode time: ", decode_time)

        print("finish batch size ", bs)
    

    # 拟合一次函数
    # fits = np.polyfit(input_length, prefill_times, 1)
    # print("token length: ", input_length)
    # print("prefill_times: ", prefill_times)
    # print("recompute fun: y = %f * x + %f" % (fits[0], fits[1]))
    

def profile_swap():
    pass

def main():
    profile_recompute()
    # profile_swap()
    # pass

main()