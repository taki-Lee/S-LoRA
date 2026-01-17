from .sampling_params import SamplingParams
from typing import Dict, List, Optional, Tuple
import asyncio
import numpy as np
import uuid
import jsonlines


class Req:
    def __init__(self, adapter_dir, request_id, prompt_ids, sample_params: SamplingParams, predict_output_len=1000):
        self.adapter_dir = adapter_dir
        self.request_id = request_id
        self.prompt_ids = prompt_ids
        self.input_len = len(prompt_ids)
        # self.max_output_len = sample_params.max_new_tokens
        self.max_output_len = sample_params.output_len # real output length
        self.max_new_token = sample_params.max_new_tokens # max output length
        self.predict_output_len = predict_output_len
        self.sample_params = sample_params
        self.output_ids = []
        self.output_metadata_list = []
        self.has_generate_finished = False
        self.aborted = False
        self.finished_type = 0
        self.recovery_strategy = 0 # 1: recompute, 2: load from cpu

    def to_rpc_obj(self):
        return {"adapter_dir": self.adapter_dir,
                "request_id": self.request_id,
                "input_id": self.prompt_ids,
                "output_len": self.max_output_len,
                "sampling_param": self.sample_params.to_dict() }

    def to_req_detokenization_state(self):
        out = ReqDetokenizationState(self.request_id, self.prompt_ids, self.max_output_len, self.sample_params.ignore_eos)
        if self.output_metadata_list:
            out.gen_metadata.update(self.output_metadata_list[-1])
        return out
    
    def stop_sequences_matched(self):
        for stop_token_ids in self.sample_params.stop_sequences:
            stop_len = len(stop_token_ids)
            if stop_len > 0:
                if len(self.output_ids) >= stop_len:
                    if all(self.output_ids[-(stop_len - i)] == stop_token_ids[i] for i in range(stop_len)):
                        return True
        return False
    
    def reset_recovery_state(self, predictor):
        # self.prompt_ids.extend(self.output_ids)
        self.input_len = len(self.prompt_ids)
        self.max_output_len = self.sample_params.output_len = self.sample_params.output_len - len(self.output_ids)
        self.max_new_token = self.sample_params.max_new_tokens = self.sample_params.max_new_tokens - len(self.output_ids)
        self.output_ids = []
        self.output_metadata_list = []
        self.has_generate_finished = False
        self.aborted = False
        self.finished_type = 0
        self.recovery_strategy = 0 # 1: recompute, 2: load from cpu
        self.predict_output_len = predictor.predict(self.prompt_ids, self.max_output_len, predictor.adapter_dir_to_lmsys_model_mapping[self.adapter_dir])


    def __repr__(self):
        return (f"request_id(n={self.request_id}, "
                f"max_output_len={self.max_output_len}, "
                f"max_new_token={self.max_new_token}, "
                f"predict_output_len={self.predict_output_len}, "
                f"prompt_len={len(self.prompt_ids)}, "
                f"generated_len={len(self.output_ids)}, "
                f"has_generate_finished={self.has_generate_finished}, "
                f"aborted={self.aborted}, "
                f"adapter_dir={self.adapter_dir}, "
                f"prompt_ids={self.prompt_ids}, ")
        

class ReqDetokenizationState:
    def __init__(
        self,
        request_id: str,
        prompt_ids: List[int],
        max_output_len: int,
        ignore_eos: bool,
    ) -> None:
        self.request_id = request_id
        self.prompt_ids = prompt_ids
        self.output_ids = []
        self.output_tokens = []
        self.output_str = ""
        self.sub_texts = []
        self.current_sub_text = []
        self.max_output_len = max_output_len
        self.ignore_eos = ignore_eos
        self.gen_metadata = {}


class Batch:
    def __init__(self, batch_id, reqs: List[Req]):
        self.batch_id = batch_id
        self.reqs = reqs
        self.id_to_reqs = {req.request_id: req for req in reqs}

        self.adapter_dirs = set()
        for req in reqs:
            self.adapter_dirs.add(req.adapter_dir)

        self.offload_request = False

    def input_tokens(self):
        batch_input_tokens = 0
        for req in self.reqs:
            batch_input_tokens += req.input_len
        return batch_input_tokens

    def calcu_max_tokens(self):
        tokens = 0
        for req in self.reqs:
            tokens += req.input_len + req.max_output_len
        return tokens
    
    def calcu_used_tokens(self):
        tokens = 0
        for req in self.reqs:
            tokens += req.input_len + len(req.output_ids)
            # print("req.max_output_len:", req.max_output_len)
        return tokens
    
    def calcu_input_tokens(self):
        tokens = 0
        for req in self.reqs:
            tokens += req.input_len
        return tokens
    
    def calcu_output_tokens(self):
        tokens = 0
        for req in self.reqs:
            tokens += len(req.output_ids)
        return tokens

    def calcu_max_need_tokens(self):
        cache_list = []
        for req in self.reqs:
            cache_list.append((req.input_len + len(req.output_ids),
                               req.max_output_len - len(req.output_ids)-1))
        cache_list.sort(key=lambda x: -x[1])

        has_gen_tokens = [e[0] for e in cache_list]
        left_tokens = np.array([e[1] for e in cache_list])
        size_array = np.arange(1, len(cache_list) + 1, 1)

        cum_run_len_array = np.cumsum(has_gen_tokens)
        
        max_need_token = (left_tokens * size_array + cum_run_len_array).max()

        return max_need_token

    def calcu_memory_fragment(self):
        cache_list = []
        for req in self.reqs:
            req_max_new_token = req.max_new_token
            if req.predict_output_len != 1000:
                req_max_new_token = req.predict_output_len
            cache_list.append((req.input_len + len(req.output_ids),
                               req_max_new_token - len(req.output_ids) - 1))
        
        cache_list.sort(key=lambda x: -x[1])
        has_gen_tokens = [e[0] for e in cache_list]
        left_tokens = np.array([e[1] for e in cache_list])
        size_array = np.arange(1, len(cache_list) + 1, 1)

        cum_run_len_array = np.cumsum(has_gen_tokens)
        total_max_token_num = (left_tokens * size_array + cum_run_len_array).max()
        
        real_used_token_num = self.calcu_used_tokens()
        return total_max_token_num - real_used_token_num
    
    def calcu_memory_reserved(self, total_adapters_size, max_token_num):
        cache_list = []
        for req in self.reqs:
            req_max_new_token = req.max_new_token
            if req.predict_output_len != 1000:
                req_max_new_token = req.predict_output_len
            cache_list.append((req.input_len + len(req.output_ids),
                               req_max_new_token - len(req.output_ids) - 1))
        
        cache_list.sort(key=lambda x: -x[1])
        has_gen_tokens = [e[0] for e in cache_list]
        left_tokens = np.array([e[1] for e in cache_list])
        size_array = np.arange(1, len(cache_list) + 1, 1)

        cum_run_len_array = np.cumsum(has_gen_tokens)
        total_max_token_num = (left_tokens * size_array + cum_run_len_array).max()
        return  max_token_num - total_max_token_num - total_adapters_size

    def mark_finished_req(self, eos_id):
        has_new_finish = False
        for req in self.reqs:
            if req.stop_sequences_matched():
                req.has_generate_finished = True
                has_new_finish = True
                print(f"{req.request_id} stop_sequences_matched")
            # if req.output_ids[-1] == eos_id and req.sample_params.ignore_eos == False:
            if req.prompt_ids[-1] == eos_id and req.sample_params.ignore_eos == False:
                req.has_generate_finished = True
                has_new_finish = True
                req.finished_type = 0
                # print("req abort eos")
            elif len(req.output_ids) >= req.max_output_len or req.aborted:
                req.has_generate_finished = True
                has_new_finish = True
                req.finished_type = 1
                # print("req abort exceed max_output_len")
            elif len(req.output_ids) >= req.max_new_token or req.aborted:
                req.has_generate_finished = True
                has_new_finish = True
                req.finished_type = 2
                # print("req abort exceed max_new_token")
            elif len(req.output_ids) >= req.predict_output_len or req.aborted:
                req.has_generate_finished = True
                has_new_finish = True
                req.finished_type = 3
                # print("req abort exceed pre_dict_output_len")
                print(f"req abort exceed pre_dict_output_len {req.request_id}, predicted_len: {req.predict_output_len} real_len: {req.max_output_len}")
                with jsonlines.open("./mispredict_outputs.jsonl", mode='a') as writer:
                    tmp = {
                            req.request_id: req.prompt_ids,
                        }
                    writer.write(tmp)
                    
        return has_new_finish

    def filter_finished(self):
        unfinished_req = []
        exceed_prediction_len_req = []
        for req in self.reqs:
            if not req.has_generate_finished:
                unfinished_req.append(req)
            elif req.finished_type == 3:
                print(f"filter_finished: req {req.request_id} has exceed predicted length")
                exceed_prediction_len_req.append(req)
            if req.has_generate_finished:
                print(f"req_id {req.request_id} prompt_len = {len(req.prompt_ids)}, generate_len = {len(req.output_ids)}")
        self.reqs = unfinished_req
        self.id_to_reqs = {req.request_id: req for req in self.reqs}

        self.adapter_dirs = set()
        for req in self.reqs:
            self.adapter_dirs.add(req.adapter_dir)

        return exceed_prediction_len_req

    def get_recovery_strategy(self):
        recompute = False
        load_from_cpu = False
        prefill_reqs = []
        cpu_load_reqs = []
        
        for req in self.reqs:
            if req.recovery_strategy == 0 and len(req.output_ids) == 0:
                # print("new request need to prefill")
                recompute = True
                prefill_reqs.append(req)
            if req.recovery_strategy == 1:
                print(f"recompute request need to prefill, req_id: {req.request_id}")
                recompute = True
                prefill_reqs.append(req)
                req.recovery_strategy = 0
            if req.recovery_strategy == 2:
                print(f"load kv cache from cpu")
                load_from_cpu = True
                cpu_load_reqs.append(req)
                #### TODO: load kv cache
                req.recovery_strategy = 0
        # print(f"recompute: {recompute}, cpu load: {load_from_cpu}")
        strategy = 0
        if recompute:
            strategy = 1
        elif not recompute and load_from_cpu:
            strategy = 2
        return strategy, prefill_reqs, cpu_load_reqs

    def is_clear(self):
        return len(self.reqs) == 0

    def merge(self, mini_batch):
        for _req in mini_batch.reqs:
            self.reqs.append(_req)
            self.adapter_dirs.add(_req.adapter_dir)
        self.id_to_reqs = {req.request_id: req for req in self.reqs}
        return

    def split_by_recovery_strategy(self):
        strategy, prefill_reqs, cpu_load_reqs = self.get_recovery_strategy()
        if len(prefill_reqs) > 0:
            prefill_batch = Batch(uuid.uuid4().hex, prefill_reqs)
        else:
            prefill_batch = None
        if len(cpu_load_reqs) > 0:
            cpu_load_batch = Batch(uuid.uuid4().hex, cpu_load_reqs)
        else:
            cpu_load_batch = None
        return prefill_batch, cpu_load_batch


    def __repr__(self):
        return (f"batch_id={self.batch_id}, "
                # f"reqs={self.reqs}, "
                f"req_ids={self.id_to_reqs.keys()}")
        
class BatchTokenIdOut:
    def __init__(self):
        self.reqs_infs: List[Tuple[str, int, Dict, bool, bool]] = []  # [req_id, new_token_id, gen_metadata, finished_state, abort_state]

class BatchStrOut:
    def __init__(self):
        self.reqs_infs: List[Tuple[str, str, Dict, bool, bool]] = [] # [req_id, token_str, gen_metadata, finished_state, abort_state]
        
class AbortReq:
    def __init__(self, req_id):
        self.req_id = req_id

class BatchAbortReq:
    def __init__(self, req_ids):
        self.reqs: List[str] = req_ids
