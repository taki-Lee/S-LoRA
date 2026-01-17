import transformers
import torch
import numpy as np
import json
from transformers import AutoTokenizer, AutoModel
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
from tqdm import tqdm
import pickle

from slora.utils.infer_utils import calculate_time, use_stream, TORCH_STREAMS, stream_wrapper, use_random_recovery, load_percentiles
from slora.server.router.predictor import Predictor
import os
import time

def masked_mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp_min(1.0)
    return summed / denom

class LoRAPredictor(torch.nn.Module):
    def __init__(self, base_model_dir, bucket_max_output_length, bucket_num, lora_dirs):
        super().__init__()
        # super().__init__(base_model_dir, bucket_max_output_length, bucket_num)
        self.lora_dirs = lora_dirs
        self.num_classes = bucket_num
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_dir)
        self.device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        self.dtype = torch.bfloat16
        self.load_predictor(base_model_dir, lora_dirs)
        


    def load_predictor(self, base_model_dir, lora_dirs):
        self.base_model = AutoModelForCausalLM.from_pretrained(base_model_dir, torch_dtype=torch.bfloat16)
        self.hidden_size = self.base_model.config.hidden_size

        self.tokenizer = AutoTokenizer.from_pretrained(base_model_dir)

        # self.model = PeftModel.from_pretrained(self.base_model, "0", lora_dirs[0])
        dummy_lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=True,
            r=4,
            lora_alpha=32,
            lora_dropout=0.1,
            target_modules=["q_proj", "v_proj"],
        )
        self.model = PeftModel(self.base_model, dummy_lora_config, adapter_name="dummy")
        self.model.to(self.device)
        for lora_dir in lora_dirs:
            lora_name = lora_dir.split('/')[-1]
            # lora_config = LoraConfig.from_pretrained(f'{lora_dir}/lora_weights')
            # self.model.add_adapter(lora_name, lora_config)
            self.model.load_adapter(f'{lora_dir}/lora_weights', lora_name, is_trainable=False)
            time.sleep(1)
        print("finish loading loras")
        self.classify_layers = {}
        for lora_dir in lora_dirs:
            lora_name = lora_dir.split('/')[-1]
            classify_layer_path = f'{lora_dir}/{lora_name}_classifier.pth'
            
            self.classify_layers[lora_name] = torch.nn.Linear(self.hidden_size, self.num_classes, device=self.device, dtype=self.dtype)

            ## load classify layer weights
            sd = torch.load(classify_layer_path)
            if any(k.startswith("fc.") for k in sd.keys()):
                sd = {k.replace("fc.", "", 1): v for k, v in sd.items()}
            # print(sd)
            # exit()
            self.classify_layers[lora_name].load_state_dict(sd, strict=True)

        print("finish loading classify layers")
        pass

    def predict(self, prompt, lora_name):
        self.model.set_adapter(lora_name)
        # print(self.model.active_adapters)
        with torch.no_grad():
            res = self.model(input_ids=prompt['input_ids'],
                         attention_mask=prompt['attention_mask'],
                         use_cache=False,
                         output_hidden_states=True,
                         return_dict=True,)
            last_hidden = res.hidden_states[-1]

        pooled = masked_mean_pool(last_hidden, prompt['attention_mask'])
        
        logits = self.classify_layers[lora_name](pooled)
        return logits

    def _predict(self):
        pass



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



def load_requests(path):
    print('loading requests from ', path)
    with open(path, 'r') as f:
        req_dict = json.load(f)
    
    requests = []
    for k, v in req_dict.items():
        requests.append(Request(**v))
    return requests


PREDICTOR_DIR='/workspace/distill-bert/power-aware-model-serving/output-token-len-prediction/results'


lmsys_model_names = ['vicuna-13b', 'wizardlm-13b', 'palm-2', 'llama-2-13b-chat', 'koala-13b',
                   'claude-instant-1', 'oasst-pythia-12b', 'alpaca-13b', 'mpt-7b-chat',
                    'vicuna-7b', 'dolly-v2-12b', 'mpt-30b-chat', 'fastchat-t5-3b', 'chatglm-6b',
                    'claude-1', 'gpt-4', 'vicuna-33b', 'guanaco-33b', 'RWKV-4-Raven-14B',
                    'stablelm-tuned-alpha-7b', 'llama-13b', 
                    # 'gpt-3.5-turbo', 
                    'llama-2-7b-chat',
                    'claude-2', 'gpt4all-13b-snoozy']

# LORA_DIR = {
#     "vicuna-7b": f'{PREDICTOR_DIR}/vicuna-7b',
#     "vicuna-13b": f'{PREDICTOR_DIR}/vicuna-13b',
#     "vicuna-33b": f'{PREDICTOR_DIR}/vicuna-33b',
# }

LORA_DIR = {
    name:f"{PREDICTOR_DIR}/{name}" for name in lmsys_model_names
}

def mem(tag=""):
    torch.cuda.synchronize()
    a = torch.cuda.memory_allocated()/1024**2
    r = torch.cuda.memory_reserved()/1024**2
    print(f"[{tag}] allocated={a:.0f}MB reserved={r:.0f}MB")

if __name__ == '__main__':
    requests_save_path = '/workspace/S-LoRA/benchmarks/real_trace/e2e_traces/lmsys_trace_S2_a100-req-rate_24.json'
    requests = load_requests(requests_save_path)
    print(f"loaded {len(requests)} requests")

    lmsys_model_to_adapter_dir_mapping = {
        model_name:[] for model_name in lmsys_model_names
    }

    base_model_dir = '/workspace/distill-bert/models/Llama-3.2-1B'
    predictor = LoRAPredictor(base_model_dir, 1024, 5, LORA_DIR.values())

    print(predictor)

    # load lora mapping
    with open("/workspace/S-LoRA/benchmarks/real_trace/lora_mapping/lmsys_trace_S2_a100-req-rate.pkl", "rb") as f:
        mapping_dict = pickle.load(f)
    adapter_dir_to_lmsys_model_mapping = mapping_dict['adapter_dir_to_lmsys_model_mapping']
    print(adapter_dir_to_lmsys_model_mapping.keys())
    # exit()
    requests = [req for req in requests if adapter_dir_to_lmsys_model_mapping[req.adapter_dir] in LORA_DIR]
    # print(requests)

    percentiles_dir = '/workspace/distill-bert/power-aware-model-serving/output-token-len-prediction/percentiles'
    percentiles = load_percentiles(percentiles_dir, lmsys_model_names)

    predict_results = {
        model_name:[] for model_name in lmsys_model_names    
    }

    for req in tqdm(requests, desc="Predicting requests output length..."):
        model_name = adapter_dir_to_lmsys_model_mapping[req.adapter_dir]
        prompt = predictor.tokenizer(req.prompt, return_tensors="pt").to(predictor.device)
        logit = predictor.predict(prompt, model_name)
        pred_label = torch.argmax(logit).item()
        model_percentile = percentiles[model_name]
        for i in range(len(model_percentile)):
            if req.output_len < model_percentile[i]:
                true_label = i
                break
        print(f"[{model_name}]", pred_label, true_label)
        predict_results[model_name].append(pred_label == true_label)


    accuracy = {
        model_name:sum(predict_results[model_name])/len(predict_results[model_name]) for model_name in lmsys_model_names if len(predict_results[model_name]) > 0
    }
    print(predict_results)
    print(accuracy)
        
    # for i in range(120):
    #     req = requests[0]
    #     model_name = adapter_dir_to_lmsys_model_mapping[req.adapter_dir]
    #     prompt = predictor.tokenizer(req.prompt, return_tensors="pt").to(predictor.device)
    #     logit = predictor.predict(prompt, model_name)
    #     label = torch.argmax(logit).item()
    #     print(label, req.output_len, req.prompt_len)
