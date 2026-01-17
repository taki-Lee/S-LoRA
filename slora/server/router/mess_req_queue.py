from functools import cache
import uuid
import asyncio
import numpy as np
from typing import List

from slora.models.peft.triton_kernel import lora
from ..io_struct import Batch, Req
from slora.utils.infer_utils import  calculate_time
# from .ILP_scheduler import ILPScheduler
import time


class MessReqQueue:
    def __init__(self, max_total_tokens, batch_max_tokens, running_max_req_size) -> None:
        self.max_total_tokens = max_total_tokens
        assert batch_max_tokens is not None
        self.batch_max_tokens = batch_max_tokens
        self.running_max_req_size = running_max_req_size
        self.waiting_req_list: List[Req] = []
        self.is_new_req_come = False
        
    def append(self, req):
        self.waiting_req_list.append(req)
        self.is_new_req_come = True
        return
    
    def _init_cache_list(self, current_batch:Batch, lora_ranks):
        if current_batch is not None:
            self.cache_len_list = []
            self.adapters = set()
            self.adapter_size = 0
            for req in current_batch.reqs:
                # self.cache_len_list.append((req.input_len + len(req.output_ids),
                #                            req.max_output_len - len(req.output_ids) - 1))
                self.cache_len_list.append((req.input_len + len(req.output_ids),
                                           req.max_new_token - len(req.output_ids) - 1))
                if req.adapter_dir not in self.adapters:
                    self.adapter_size += lora_ranks[req.adapter_dir] * 4
                    self.adapters.add(req.adapter_dir)
        else:
            self.cache_len_list = []
            self.adapters = set()
            self.adapter_size = 0
    
    # @calculate_time(show=True, min_cost_ms=0.1)
    def _can_add_new_req(self, req, lora_ranks):
        # self.cache_len_list.append((req.input_len + 1, req.max_output_len - 1)) # hard to analysis
        self.cache_len_list.append((req.input_len + 1, req.max_new_token - 1)) # hard to analysis
        self.cache_len_list.sort(key=lambda x: -x[1])
        if req.adapter_dir not in self.adapters:
            self.adapter_size += lora_ranks[req.adapter_dir] * 4
            self.adapters.add(req.adapter_dir)
        
        left_out_len_array = np.array([e[1] for e in self.cache_len_list])
        # assert left_out_len_array.min() >= 0
        has_run_len_array = np.array([e[0] for e in self.cache_len_list])
        cum_run_len_array = np.cumsum(has_run_len_array)
        size_array = np.arange(1, len(self.cache_len_list) + 1, 1)
        
        need_max_token_num = (left_out_len_array * size_array + cum_run_len_array).max()
        if (need_max_token_num < self.max_total_tokens - self.adapter_size and
            len(self.cache_len_list) <= self.running_max_req_size):
            return True
        else:
            return False

    def _can_add_new_reqs(self, reqs, lora_ranks):
        # self.cache_len_list.append((req.input_len + 1, req.max_output_len - 1)) # hard to analysis
        for req in reqs:
            # self.cache_len_list.append((req.input_len + 1, req.max_output_len - 1)) # hard to analysis
            self.cache_len_list.append((req.input_len + 1, req.max_new_token - 1)) # hard to analysis
        self.cache_len_list.sort(key=lambda x: -x[1])
        
        for req in reqs:
            if req.adapter_dir not in self.adapters:
                self.adapter_size += lora_ranks[req.adapter_dir] * 4
                self.adapters.add(req.adapter_dir)
        if req.adapter_dir not in self.adapters:
            self.adapter_size += lora_ranks[req.adapter_dir] * 4
            self.adapters.add(req.adapter_dir)
        
        left_out_len_array = np.array([e[1] for e in self.cache_len_list])
        # assert left_out_len_array.min() >= 0
        has_run_len_array = np.array([e[0] for e in self.cache_len_list])
        cum_run_len_array = np.cumsum(has_run_len_array)
        size_array = np.arange(1, len(self.cache_len_list) + 1, 1)
        
        need_max_token_num = (left_out_len_array * size_array + cum_run_len_array).max()
        if (need_max_token_num < self.max_total_tokens - self.adapter_size and
            len(self.cache_len_list) <= self.running_max_req_size):
            return True
        else:
            return False
        
    @calculate_time(show=True, min_cost_ms=0.1)
    def generate_new_batch(self, current_batch:Batch, lora_ranks: dict[str, int]):
        if current_batch is not None and len(current_batch.reqs) >= self.running_max_req_size:
            return None
        
        self._init_cache_list(current_batch, lora_ranks)
        
        # removing aborted request
        self.waiting_req_list = [req for req in self.waiting_req_list if req.aborted == False]
        # print("length of waiting_req_list: ", len(self.waiting_req_list))
        # start_time = time.time()
        best_run_list = self.generate_best_run_list(current_batch, lora_ranks)
        # print("ILP cost time: %f" % ((time.time()-start_time)*1000))
        if len(best_run_list) != 0:
            new_batch = Batch(uuid.uuid4().hex, best_run_list)
            L = len(self.waiting_req_list)
            self.waiting_req_list = [req for req in self.waiting_req_list if req not in best_run_list]
            # print("removing %d from waiting_req_list, %d requests waiting. " % (L-len(self.waiting_req_list), len(self.waiting_req_list)))
            return new_batch
        else:
            return None

    # @calculate_time(show=True, min_cost_ms=0.01)
    def greedy_solve(self, serving_reqs: List[Req], waiting_reqs: List[Req], lora_ranks):
        ## 将adapter大小转换为Page的数量，并据此排序，选择靠前的请求
        
        cur_adapter_size = self.adapter_size
        cur_adapters = self.adapters
        
        # 初始化每个请求的cost = input_len + predicted_len + adapter_size
        waiting_req_costs = []
        for i, req in enumerate(waiting_reqs):
            if req.adapter_dir in cur_adapters:
                waiting_req_costs.append([i, req.input_len + req.predict_output_len])
            else:
                waiting_req_costs.append([i, req.input_len + req.predict_output_len + lora_ranks[req.adapter_dir] * 4])
        
        waiting_req_costs.sort(key=lambda x: x[1])
        
        new_batch_total_tokens = 0
        best_run_list = []
        # 添加请求，及时更新代价(贪心实现)
        while len(waiting_req_costs) > 0 and self._can_add_new_req(waiting_reqs[waiting_req_costs[0][0]], lora_ranks):
        # and new_batch_total_tokens + req.input_len <= self.batch_max_tokens:
            min_req_cost = waiting_req_costs.pop(0)
            req_id = min_req_cost[0]
            req = self.waiting_req_list[req_id]
            if req.aborted:
                aborted_count += 1
                continue
            best_run_list.append(waiting_reqs[req_id])
            if waiting_reqs[req_id].adapter_dir not in cur_adapters:
                cur_adapter_size += lora_ranks[waiting_reqs[req_id].adapter_dir] * 4
                cur_adapters.add(waiting_reqs[req_id].adapter_dir)
            # cur_adapter_size += lora_ranks[waiting_reqs[req_id].adapter_dir] * 4
            
            # 更新代价
            for i, req_cost in enumerate(waiting_req_costs):
                r_id = req_cost[0]
                if waiting_reqs[r_id].adapter_dir in cur_adapters:
                    waiting_req_costs[i][1] -= lora_ranks[waiting_reqs[r_id].adapter_dir] * 4
            
            waiting_req_costs.sort(key=lambda x: x[1])
        
        return best_run_list

    def dp_cal_max_need_pages(self, serving_reqs: List[Req], reqs: List[Req], lora_ranks):
        cache_len_list = self.cache_len_list[:]
        adapter_set  = set(self.adapters)
        adapter_size = self.adapter_size
        for req in reqs:
            cache_len_list.append((req.input_len + 1, req.predict_output_len - 1))
            if req.adapter_dir not in adapter_set:
                adapter_size += lora_ranks[req.adapter_dir] * 4
                adapter_set.add(req.adapter_dir)
        
        if len(cache_len_list) == 0:
            return adapter_size
        
        cache_len_list.sort(key=lambda x: -x[1])
        left_out_len_array = np.array([e[1] for e in cache_len_list])
        has_run_len_array = np.array([e[0] for e in cache_len_list])
        cum_run_len_array = np.cumsum(has_run_len_array)
        size_array = np.arange(1, len(cache_len_list) + 1, 1)
        need_max_token_num = (left_out_len_array * size_array + cum_run_len_array).max() + adapter_size
        
        return need_max_token_num
    def dp_solve(self, serving_reqs: List[Req], waiting_reqs: List[Req], lora_ranks):
        def get_added_reqs_by_state(req_state):
            return [waiting_reqs[i] for i, state_i in enumerate(req_state) if state_i]
        
        def get_adapter_set(added_reqs):
            return set(self.adapters).union([req.adapter_dir for req in added_reqs])
               
        if len(waiting_reqs) == 0:
            return []
        
        cur_adapter_set = set(self.adapters)
        for req in waiting_reqs:
            cur_adapter_set.add(req.adapter_dir)
        
        cur_adapter_list = list(cur_adapter_set)
        
        adapter_dir_to_index = {}
        for i, dir in enumerate(cur_adapter_list):
            adapter_dir_to_index[dir] = i        
        #  len(waiting_reqs) * Page_num * len(waiting_reqs), 大概是10000*100*100数量级
        selected_req_states = []
        dp = []
        # 初始化dp[i][j]
        for i in range(len(waiting_reqs)):
            dp.append([0] * (self.max_total_tokens + 1))
            selected_req_states.append([[False] * len(waiting_reqs) for _ in range(self.max_total_tokens + 1)])
            cur_req = waiting_reqs[i]
        
        req0 = waiting_reqs[0]
        max_need_mem_size_req0 = self.dp_cal_max_need_pages(serving_reqs, [req0], lora_ranks)
        for j in range(self.max_total_tokens, max_need_mem_size_req0 - 1, -1):
            dp[0][j] = 1
            selected_req_states[0][j][0] = True
        
        # O(n * m * nlogn)
        for i in range(1, len(waiting_reqs)):
            cur_req = waiting_reqs[i]
            for j in range(self.max_total_tokens, -1, -1):
                # 状态转移: dp[i-1][j] -> dp[i][max_need_mem_size]
                added_reqs = get_added_reqs_by_state(selected_req_states[i-1][j]) 
                added_reqs.append(cur_req)
                cur_max_need_mem_size = self.dp_cal_max_need_pages(serving_reqs, added_reqs, lora_ranks)
                if self.max_total_tokens >= cur_max_need_mem_size:
                    if dp[i][cur_max_need_mem_size] < dp[i-1][j] + 1:
                        dp[i][cur_max_need_mem_size] = dp[i-1][j] + 1
                        selected_req_states[i][cur_max_need_mem_size] = selected_req_states[i-1][j][:]
                        selected_req_states[i][cur_max_need_mem_size][i] = True
                    else:
                        continue
                
                
        max_batch_size = dp[len(waiting_reqs)-1][self.max_total_tokens]
        best_req_state = selected_req_states[len(waiting_reqs)-1][self.max_total_tokens]
        best_run_list = get_added_reqs_by_state(best_req_state)
        # print("max_batch_size: ", max_batch_size, "best_run_list: ", best_run_list)
        
        exact_max_need_mem_size = self.dp_cal_max_need_pages(serving_reqs, best_run_list, lora_ranks)
        assert exact_max_need_mem_size <= self.max_total_tokens, f"exact_max_need_mem_size > self.max_total_tokens, {exact_max_need_mem_size} vs {self.max_total_tokens}"
        # best_run_list = []
        return best_run_list



    def generate_best_run_list(self, current_batch:Batch, lora_ranks: dict[str, int]):
        if len(self.waiting_req_list) == 0:
            # print("waiting req list is empty, no request to serve. skip generating new batch")
            return []
        serving_reqs = current_batch.reqs if current_batch is not None else []
        waiting_reqs = self.waiting_req_list[:16]

        ## 将adapter大小转换为Page的数量，并据此排序，选择靠前的请求
        best_run_list = self.greedy_solve(serving_reqs, waiting_reqs, lora_ranks)
        
        # dp 求解问题
        # best_run_list = self.dp_solve(serving_reqs, waiting_reqs, lora_ranks)
        
        return best_run_list


    def next_batch(self):
        # use in prefetch
        next_batch = []
        new_batch_total_tokens = 0
        for req in self.waiting_req_list:
            if req.aborted:
                continue
            if new_batch_total_tokens + req.input_len <= self.batch_max_tokens:
                next_batch.append(req)
                new_batch_total_tokens += req.input_len
            else:
                break
        if len(next_batch) > 0:
            next_batch = Batch(uuid.uuid4().hex, next_batch)
            return next_batch
        else:
            return None
