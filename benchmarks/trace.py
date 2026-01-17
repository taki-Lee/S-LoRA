from collections import Counter
import json
import logging
from itertools import groupby
import numpy as np
from typing import List, Tuple, Any
from tqdm import tqdm
import random
from transformers import AutoTokenizer
# from slora.server.router.predictor import PER_BUCKET_LENGTH

class Request:
    def __init__(self, req_id, model_dir, adapter_dir, prompt, prompt_len, output_len, req_time, max_new_token=1000):
        self.req_id = req_id
        self.model_dir = model_dir 
        self.adapter_dir = adapter_dir
        self.prompt = prompt
        self.prompt_len = prompt_len
        self.output_len = output_len
        self.req_time = req_time
        self.max_new_token = max_new_token

    
    def __repr__(self):
        return f"req_id={self.req_id}, " \
               f"model_dir={self.model_dir}, adapter_dir={self.adapter_dir}, " \
               f"prompt_len={self.prompt_len}, output_len={self.output_len}, " \
               f"req_time={self.req_time}, max_new_token={self.max_new_token}"
    
    def to_json(self):
        return {
            "req_id": self.req_id,
            "model_dir": self.model_dir,
            "adapter_dir": self.adapter_dir,
            "prompt": self.prompt,
            "prompt_len": self.prompt_len,
            "output_len": self.output_len,
            "req_time": self.req_time,
            "max_new_token": self.max_new_token,
        }


def dummy_prompt(prompt_len):
    return "Hello " * prompt_len


def generate_requests(num_adapters, alpha, req_rate, cv, duration,
                      input_range, output_range,
                      adapter_dirs, # (base_dir, adapter_dir)
                      seed=42):
    np.random.seed(seed)

    tot_req = int(req_rate * duration)

    # generate adapter id
    probs = np.random.power(alpha, tot_req)
    ind = (probs * num_adapters).astype(int)

    # generate input output len
    input_lens = np.random.randint(input_range[0], input_range[1], tot_req)
    output_lens = np.random.randint(output_range[0], output_range[1], tot_req)

    # generate timestamp
    requests = []
    tic = 0
    shape = 1 / (cv * cv)
    scale = cv * cv / req_rate
    # intervals = np.random.exponential(1.0 / req_rate, tot_req)
    intervals = np.random.gamma(shape, scale, tot_req)
    for i in range(tot_req):
        tic += intervals[i]
        # print(type(adapter_dirs))
        # print(type(ind))
        # print(type(input_lens))
        # print(type(output_lens))
        requests.append(Request(i, adapter_dirs[ind[i]][0], adapter_dirs[ind[i]][1],
                                dummy_prompt(input_lens[i]), int(input_lens[i]), int(output_lens[i]),
                                tic))
    return requests

def preprocess_lmsys_dataset(dataset, tokenizer, total_req):
    def extract_first_round_prompt(example):
        conversation = example['conversation']
        user_content = ''
        for i, sentence in enumerate(conversation):
            if sentence['role'] == 'user':
                if i > 0:
                    user_content += '\n'
                user_content += sentence['content']
            else:
                break
        assistant_content = ''
        for j in range(i, len(conversation)):
            sentence = conversation[j]
            if sentence['role'] == 'assistant':
                if j > i:
                    assistant_content += '\n'
                assistant_content += conversation[j]['content']
            else:
                break
        example['prompt'] = user_content
        example['output'] = assistant_content
        example['input_len'] = len(tokenizer(user_content, truncation=False)['input_ids'])
        example['output_len'] = len(tokenizer(assistant_content, truncation=False)['input_ids'])
        encoded_response = tokenizer(assistant_content, truncation=False)
        example['num_tokens'] = len(encoded_response['input_ids'])

        return example
    
    dataset = dataset.shuffle(seed=42).select(range(total_req * 2))

    dataset = dataset.remove_columns(['openai_moderation', 'redacted', 'language', 'conversation_id', 'turn'])

    new_sentence_column = [''] * len(dataset)
    dataset = dataset.add_column('prompt', new_sentence_column)
    new_label_column = [0] * len(dataset)
    dataset = dataset.add_column('labels', new_label_column)

    # Extract the user prompt(s) and the corresponding response length
    dataset = dataset.map(extract_first_round_prompt, remove_columns=['conversation'])
    dataset = dataset.filter(lambda example: example["num_tokens"] > 1 and example["num_tokens"] < 512)
    print('Num samples after filtering: ', len(dataset))

    dataset = dataset.shuffle(seed=42).select(range(total_req))

    # Tokenize the user prompt
    # dataset = dataset.map(tokenize_function, batched=True, remove_columns=['prompt'])
    # dataset = dataset.map(tokenize_function, batched=False, remove_columns=['prompt'])
    return dataset

def generate_requests_from_lmsys(num_adapters, alpha, req_rate, cv, duration, base_model, lmsys_model_to_adapter_dir_mapping, 
                                input_range, output_range,
                                adapter_dirs, # (base_dir, adapter_dir)
                                seed=42,
                                use_sharedgpt=False):
    
    tot_req = int(req_rate * duration)
    lmsys_dataset_path = "/workspace/distill-bert/dataset/lmsys-chat-1m/data"
    # tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer = AutoTokenizer.from_pretrained('/workspace/distill-bert/models/Llama-3.2-1B')
    
    from datasets import load_dataset, Dataset
    dataset = load_dataset(lmsys_dataset_path, split='train')
    # dataset = dataset.select(range(tot_req))
    dataset = dataset.select(range(100000))
    # dataset = dataset.filter(lambda example: example["model"] in lmsys_model_to_adapter_dir_mapping) # 去除gpt-3.5-turbo
    dataset = dataset.filter(lambda example:  example["model"] in lmsys_model_to_adapter_dir_mapping and lmsys_model_to_adapter_dir_mapping[example["model"]] != [])
    dataset = preprocess_lmsys_dataset(dataset, tokenizer, tot_req)

    assert len(dataset) == tot_req, "Dataset size mismatch. req_rate * duration != total_req"
    # print(len(dataset))
    # exit()
    if not use_sharedgpt:
        tic = 0
        shape = 1 / (cv * cv)
        scale = cv * cv / req_rate
        # intervals = np.random.exponential(1.0 / req_rate, tot_req)
        intervals = np.random.gamma(shape, scale, tot_req)
        adapter_idx = {
            model_name:0 for model_name, adapter_dirs in lmsys_model_to_adapter_dir_mapping.items()
        }
    else:
        raise NotImplementedError
    
    requests = []
    for i in range(tot_req):
        tic += intervals[i]
        model_name = dataset[i]['model']
        adapter_dir  = lmsys_model_to_adapter_dir_mapping[model_name][adapter_idx[model_name]]
        adapter_idx[model_name] = (adapter_idx[model_name] + 1) % len(lmsys_model_to_adapter_dir_mapping[model_name])

        new_req = Request(
            i,
            adapter_dir[0], adapter_dir[1],
            dataset[i]['prompt'], int(dataset[i]['input_len']), int(dataset[i]['output_len']),
            tic,
        )
        requests.append(new_req)

    # for i in range(tot_req):
    #     requests.append(
    #         Request(i, adapter_dirs[ind[i]][0], adapter_dirs[ind[i]][1],
    #                             dummy_prompt(input_lens[i]), int(input_lens[i]), int(output_lens[i]),
    #                             tic)
    #     )

    return requests


def get_real_requests(trace_file, req_rate, duration, base_model, adapter_dirs, input_range, output_range, seed=42, 
                      max_new_token=256, per_bucket_length=100):
    np.random.seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if False:
        conversations = downsample(trace_file, req_rate, duration, tokenizer, input_range, output_range)
        model_mapping = generate_model_mapping(conversations, adapter_dirs)
        conversations = sort_and_rescale_by_req_time(conversations, duration)
        reqs = parse_into_req(base_model, conversations, model_mapping, tokenizer, max_new_token)
    else:
        conversations = my_downsample(trace_file, req_rate, duration, tokenizer, input_range, output_range, per_bucket_length)
        model_mapping = {i:adapter for i, adapter in enumerate(adapter_dirs)}
        my_generate_random_model(conversations, adapter_dirs)
        conversations = sort_and_rescale_by_req_time(conversations, duration)
        reqs = my_parse_into_req(base_model, conversations, tokenizer, max_new_token)
    return model_mapping.values(), reqs

# functions below are used to generate real requests
def downsample(json_file, req_rate, duration, tokenizer, input_range, output_range):
    with open(json_file, "r") as file:
       all_conversations = json.load(file)
    
    more_ratio = 2
    need_num = int(req_rate * duration)
    # sample a bit more than needed
    selected_indicies = np.random.choice(len(all_conversations), more_ratio * need_num, replace=False)
    downsampled_conversations = [all_conversations[idx] for idx in selected_indicies]
    for idx, conv in enumerate(downsampled_conversations):
        prompt_len = len(tokenizer(conv["conversation"][0]["content"]).input_ids)
        output_len = len(tokenizer(conv["conversation"][1]["content"]).input_ids)
        if prompt_len >= input_range[1] or output_len >= output_range[1]:
            # to avoid OOM in some configurations
            downsampled_conversations.pop(idx)
    downsampled_conversations = downsampled_conversations[:need_num]
    print(f"Downsampled {len(downsampled_conversations)}")
    return downsampled_conversations

# functions below are used to generate real requests
def my_downsample(json_file, req_rate, duration, tokenizer, input_range, output_range, per_bucket_length):
    def filter(conversations, token_range):
        new_convs = []
        buckets = [0]*10
        for idx, conv in enumerate(conversations):
            # print(conv["conversation"][1]["content"])
            prompt_len = len(tokenizer(str(conv["conversation"][0]["content"])).input_ids)
            output_len = len(tokenizer(str(conv["conversation"][1]["content"])).input_ids)
            buckets[output_len//per_bucket_length] += 1
            if prompt_len+output_len>token_range[0] and prompt_len+output_len<token_range[1]:
                new_convs.append(conv)
        print("filtered all_conversation num: ", len(new_convs))
        print("buckets num: ", buckets)
        return new_convs
    
    with open(json_file, "r") as file:
       all_conversations = json.load(file)

    all_conversations = filter(all_conversations, (100,500))
    more_ratio = 2
    need_num = int(req_rate * duration)
    # sample a bit more than needed
    print("all_conversations num: ", len(all_conversations))
    assert len(all_conversations)>=need_num*more_ratio
    selected_indicies = np.random.choice(len(all_conversations), more_ratio * need_num, replace=False)
    downsampled_conversations = [all_conversations[idx] for idx in selected_indicies]
    for idx, conv in enumerate(downsampled_conversations):
        # print(tokenizer(str(conv["conversation"][0]["content"])))
        # print(len(tokenizer(str(conv["conversation"][1]["content"])).input_ids))
        prompt_len = len(tokenizer(str(conv["conversation"][0]["content"])).input_ids)
        output_len = len(tokenizer(str(conv["conversation"][1]["content"])).input_ids)
        if prompt_len >= input_range[1] or output_len >= output_range[1]:
            # to avoid OOM in some configurations
            downsampled_conversations.pop(idx)
    downsampled_conversations = downsampled_conversations[:need_num]
    print(f"Downsampled {len(downsampled_conversations)}")
    return downsampled_conversations 

def generate_model_mapping(conversations, adapter_dirs):
    model_mapping = {}
    num_ranks = [0] * len(adapter_dirs)
    for conv in conversations:
        model = conv["model"]
        if model not in model_mapping.keys():
            adapter_dir = random.choice(adapter_dirs)
            name = f"{adapter_dir}-{num_ranks[adapter_dirs.index(adapter_dir)]}"
            num_ranks[adapter_dirs.index(adapter_dir)] += 1
            model_mapping[model] = name
    print("model_mapping", model_mapping)
    return model_mapping

def sort_and_rescale_by_req_time(conversations, duration):
    # sort first
    sorted_conversations = sorted(conversations, key=lambda d: d['tstamp']) 
    interval_start = sorted_conversations[0]["tstamp"]
    interval_end = sorted_conversations[-1]["tstamp"]
    # print(f"sorted time step: {[s['tstamp'] for s in sorted_conversations]}")

    for conv in conversations:
        tstamp = conv["tstamp"]
        assert interval_start <= tstamp and tstamp <= interval_end
        rescaled_tstamp = (tstamp - interval_start) / (interval_end - interval_start) * duration
        conv["tstamp"] = rescaled_tstamp
    return sorted_conversations 

def parse_into_req(base_model, conversations, model_mapping, tokenizer, max_new_token=256):
    reqs = []
    for idx, conv in enumerate(tqdm(conversations, desc="parse into reqs")):
        model = conv["model"]
        name = model_mapping[model]
        # print(conv["conversation"][0]["content"])
        prompt_len = len(tokenizer(conv["conversation"][0]["content"]).input_ids)
        output_len = len(tokenizer(conv["conversation"][1]["content"]).input_ids)
        
        req = Request(req_id=idx, model_dir=base_model, adapter_dir=name, 
              prompt=conv["conversation"][0]["content"], prompt_len=prompt_len,
              output_len=output_len, req_time=conv["tstamp"], max_new_token=max_new_token)
        reqs.append(req)
    # print(reqs)
    return reqs

def my_generate_random_model(conversations, adapter_dirs):
    for conv in conversations:
        model = conv["model"]
        adapter_dir = random.choice(adapter_dirs)
        # print(model)
        # print(adapter_dir)
        while (not adapter_dir.startswith(model)) :
            adapter_dir = random.choice(adapter_dirs)
        conv["model"] = adapter_dir

def my_parse_into_req(base_model, conversations, tokenizer, max_new_token=256):
    reqs = []
    for idx, conv in enumerate(tqdm(conversations, desc="parse into reqs")):
        model = conv["model"]
        # print(conv["conversation"][0]["content"])
        prompt_len = len(tokenizer(conv["conversation"][0]["content"]).input_ids)
        output_len = len(tokenizer(conv["conversation"][1]["content"]).input_ids)
        
        req = Request(req_id=idx, model_dir=base_model, adapter_dir=model, 
              prompt=conv["conversation"][0]["content"], prompt_len=prompt_len,
              output_len=output_len, req_time=conv["tstamp"], max_new_token=max_new_token)
        reqs.append(req)
    # print(reqs)
    return reqs