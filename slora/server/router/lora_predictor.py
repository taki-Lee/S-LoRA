import transformers
import torch
import numpy as np
import json
from transformers import AutoTokenizer, AutoModel
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
from tqdm import tqdm
import pickle

from slora.utils.infer_utils import calculate_time, use_stream, TORCH_STREAMS, stream_wrapper, use_random_recovery
from slora.server.router.predictor import Predictor

# torch.cuda.memory.set_per_process_memory_fraction(0.9, device=0)

def masked_mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp_min(1.0)
    return summed / denom

class LoRAPredictor(torch.nn.Module):
    def __init__(self, base_model_dir, bucket_max_output_length, bucket_num, lora_dirs, adapter_dir_to_lmsys_model_mapping, percentiles):
        super().__init__()
        # super().__init__(base_model_dir, bucket_max_output_length, bucket_num)
        print("=====Predictor infomation=====")
        print("predictor_path:", base_model_dir)
        print("bucket_max_output_length:", bucket_max_output_length)
        print("bucket_num:", bucket_num)
        print("lora_dirs:", lora_dirs)
        self.MAX_OUTPUT_LENGTH = bucket_max_output_length
        self.BUCKET_NUM = bucket_num
        self.PER_BUCKET_LENGTH = self.MAX_OUTPUT_LENGTH // self.BUCKET_NUM

        self.lora_dirs = lora_dirs
        self.num_classes = bucket_num
        self.adapter_dir_to_lmsys_model_mapping = adapter_dir_to_lmsys_model_mapping
        self.percentiles = percentiles
        self.use_random_predict = use_random_recovery()

        self.tokenizer = AutoTokenizer.from_pretrained(base_model_dir)
        self.device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        self.dtype = torch.bfloat16
        self.load_predictor(base_model_dir, lora_dirs)

        self.correct = 0
        self.wrong = 0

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

        self.classify_layers = {}
        for lora_dir in lora_dirs:
            lora_name = lora_dir.split('/')[-1]
            classify_layer_path = f'{lora_dir}/{lora_name}_classifier.pth'

            self.classify_layers[lora_name] = torch.nn.Linear(self.hidden_size, self.num_classes, device=self.device, dtype=self.dtype)
            ## load classify layer weights
            sd = torch.load(classify_layer_path)
            if any(k.startswith("fc.") for k in sd.keys()):
                sd = {k.replace("fc.", "", 1): v for k, v in sd.items()}
            self.classify_layers[lora_name].load_state_dict(sd, strict=True)
        pass

    def predict(self, input_ids, output_len, lora_name):
        torch.cuda.synchronize()
        # a = torch.cuda.memory_allocated()/1024**2
        # r = torch.cuda.memory_reserved()/1024**2
        # print(f"[torch cache] allocated={a:.0f}MB reserved={r:.0f}MB")

        if self.use_random_predict:
            return self._random_predict(input_ids, output_len)
            
        else:
            return self._predict(input_ids, output_len, lora_name)
        
    def _predict(self, input_ids, output_len, lora_name):
        self.model.set_adapter(lora_name)
        # print(self.model.active_adapters)
        
        input_ids_tensor = torch.tensor(input_ids, dtype=torch.long, device=self.device)
        if input_ids_tensor.dim() == 1:
            input_ids_tensor = input_ids_tensor.unsqueeze(0)
        attention_mask = torch.ones_like(input_ids_tensor, dtype=torch.long, device=self.device)
        with torch.no_grad():
            res = self.model(input_ids=input_ids_tensor,
                            attention_mask=attention_mask,
                            use_cache=False,
                            #  output_hidden_states=False,
                            output_hidden_states=True,
                            return_dict=True,)
            # print(res)
            # last_hidden = res.last_hidden_state
            last_hidden = res.hidden_states[-1]

            pooled = masked_mean_pool(last_hidden, attention_mask)
            
            logits = self.classify_layers[lora_name](pooled)
        # pre_label = np.argmax(logits.detach().cpu().numpy())
        pre_label = int(torch.argmax(logits, dim=-1).item())
        # tru_label = output_len//self.PER_BUCKET_LENGTH
        for i in range(self.BUCKET_NUM-1, -1, -1):
            if output_len <= self.percentiles[lora_name][i]:
                tru_label = i
                break
        if tru_label == pre_label:
            self.correct += 1
        else:
            self.wrong += 1
        print(f"[predictor] lora_name: {lora_name}, pre_label: {pre_label}, tru_label: {tru_label}, output_len: {output_len}, allocate_length: {self.percentiles[lora_name][pre_label]}")
        return self.percentiles[lora_name][pre_label]
        # return (pre_label + 1) * self.PER_BUCKET_LENGTH
        # return logits

    def _random_predict(self, input_ids, output_len):
        pre_label = np.random.randint(0, self.BUCKET_NUM)
        tru_label = output_len//self.PER_BUCKET_LENGTH
        # self.truth_buckets[tru_label] += 1
        # self.predict_buckets[pre_label] += 1
        if tru_label == pre_label:
            self.correct += 1
        else:
            self.wrong += 1
        return (pre_label + 1) * self.PER_BUCKET_LENGTH
    
    def cal_accuracy(self):
        if self.correct + self.wrong == 0:
            return None
        # print('truth_buckets:', self.truth_buckets)
        # print('predi_buckets:',self.predict_buckets)
        return float(self.correct) / (self.correct + self.wrong)