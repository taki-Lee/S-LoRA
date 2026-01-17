import gc
import torch
from slora.utils.infer_utils import nvtx_decorator
from slora.server.router.model_infer.infer_batch import InferBatch, InferSamplingParams
from slora.server.io_struct import Req
from slora.common.configs.config import setting
import numpy as np
import collections
# TODO: will it slow down the program?
def suffix_cumsum(tensor, dim=-1, dtype=torch.int32):
    return torch.cumsum(tensor.flip(dim), dim, dtype=torch.int32).flip(dim)


class MemoryAllocator:
    def __init__(self, tot_size, cache_size, dtype, head_num, head_dim, layer_num):
        assert tot_size >= cache_size
        self.dtype = dtype
        self.head_num = head_num
        self.head_dim = head_dim
        self.layer_num = layer_num
        self.cell_size = head_num * head_dim

        self.tot_size = tot_size
        self.cache_size = cache_size

        self.reset_all_pool()


    def get_memory_size(self):
        dsize = 2 if self.dtype == torch.float16 else None
        return 2 * self.layer_num * self.tot_size * self.cell_size * dsize
  
    @nvtx_decorator('MemoryAllocator alloc')
    def alloc(self, need_size):
        if need_size > self.can_use_mem_size:
            raise Exception(f'warn no enough pool space: need_size {need_size} left_size {self.can_use_mem_size}')
        
        torch.cumsum(self.mem_state, dim=0, dtype=torch.int32, out=self._mem_cum_sum)
        select_index = torch.logical_and(self._mem_cum_sum <= need_size, self.mem_state == 1)
        select_index = self.indexes[select_index]
        self.mem_state[select_index] = 0
        self.can_use_mem_size -= len(select_index)
        return select_index


    def alloc_contiguous(self, need_size):
        if need_size > self.can_use_mem_size:
            raise Exception(f'warn no enough pool space: need_size {need_size} left_size {self.can_use_mem_size}')
        
        torch.cumsum(self.mem_state, dim=0, dtype=torch.int32, out=self._mem_cum_sum)
        loc_sums = self._mem_cum_sum[need_size - 1:self.tot_size] - self._mem_cum_sum[0:self.tot_size - need_size + 1] + self.mem_state[0:self.tot_size - need_size + 1]
        can_used_loc = self.indexes[0:self.tot_size - need_size + 1][loc_sums == need_size]
        if can_used_loc.shape[0] == 0:
            # print(f'warn no enough pool space: to contiguous need_size {need_size} left_size {self.can_use_mem_size}')
            return None
        start_loc = can_used_loc[0]
        select_index = self.indexes[start_loc : start_loc + need_size]
        
        self.mem_state[select_index] = 0
        self.can_use_mem_size -= need_size
        start = start_loc.item()
        end = start + need_size
        return select_index, start, end


    def alloc_strip(self, need_block, block_size):
        torch.cumsum(self.mem_state, dim=0, dtype=torch.int32, out=self._mem_cum_sum)
        loc_sums = self._mem_cum_sum[block_size - 1:self.tot_size] - self._mem_cum_sum[0:self.tot_size - block_size + 1] + self.mem_state[0:self.tot_size - block_size + 1]
        loc_use = (loc_sums == block_size)
        torch.cumsum(loc_use, dim=0, dtype=torch.int32, out=loc_sums)

        block_start = torch.empty((loc_use.shape[0]), dtype=torch.int32, device="cuda")
        block_start[0] = loc_use[0]
        block_start[1:] = (loc_use[:-1] == 0) & (loc_use[1:] == 1)

        cum_max, _ = torch.cummax(block_start, dim=0)
        # (diff % block_size == 0) & loc_use
        mask = block_size - 1
        loc_use = (((loc_sums - cum_max) & mask) == 0) & loc_use
        can_use_loc = self.indexes[0:self.tot_size - block_size + 1][loc_use == 1]
        if can_use_loc.shape[0] < need_block:
            raise Exception(f"no enough pool space for alloc_strip, "
                            f"need {need_block} blocks, {can_use_loc.shape[0]} left")
        can_use_loc = can_use_loc[:need_block]
        select_index = torch.empty((block_size, need_block), dtype=torch.int32, device="cuda")
        for i in range(block_size):
            select_index[i] = can_use_loc + i
        select_index = select_index.T.reshape(-1)

        self.mem_state[select_index] = 0
        self.can_use_mem_size -= select_index.shape[0]
        return select_index


    def alloc_grid(self, need_grid, grid_size):
        torch.cumsum(self.mem_state, dim=0, dtype=torch.int32, out=self._mem_cum_sum)
        loc_sums = self._mem_cum_sum[grid_size - 1:self.tot_size] - self._mem_cum_sum[0:self.tot_size - grid_size + 1] + self.mem_state[0:self.tot_size - grid_size + 1]
        loc_use = (loc_sums == grid_size)

        mask = grid_size - 1
        loc_use = ((self.indexes[:self.tot_size - grid_size + 1] & mask) == 0) & loc_use
        can_use_loc = self.indexes[0:self.tot_size - grid_size + 1][loc_use == 1]
        if can_use_loc.shape[0] < need_grid:
            raise Exception(f"no enough pool space for alloc_strip, "
                            f"need {need_grid} grids, {can_use_loc.shape[0]} left")
        can_use_loc = can_use_loc[:need_grid]
        select_index = torch.empty((grid_size, need_grid), dtype=torch.int32, device="cuda")
        for i in range(grid_size):
            select_index[i] = can_use_loc + i
        select_index = select_index.T.reshape(-1)

        self.mem_state[select_index] = 0
        self.can_use_mem_size -= select_index.shape[0]
        return select_index


    def alloc_prefix(self, need_size):
        assert False
        if need_size > self.can_use_mem_size_prefix:
            raise Exception(f'warn no enough pool space: need_size {need_size} left_size {self.can_use_mem_size_prefix}')
        
        torch.cumsum(self.mem_state, dim=0, dtype=torch.int32, out=self._mem_cum_sum)
        select_index = torch.logical_and(self._mem_cum_sum <= need_size, self.mem_state == 1)
        select_index = self.indexes[select_index]
        self.mem_state[select_index] = 0
        self.can_use_mem_size_prefix -= len(select_index)
        return select_index
    

    def alloc_contiguous_prefix(self, need_size):
        assert False
        if need_size > self.can_use_mem_size_prefix:
            raise Exception(f'warn no enough pool space: need_size {need_size} left_size {self.can_use_mem_size_prefix}')
        
        torch.cumsum(self.mem_state, dim=0, dtype=torch.int32, out=self._mem_cum_sum)
        loc_sums = self._mem_cum_sum[need_size - 1:self.cache_size] - self._mem_cum_sum[0:self.cache_size - need_size + 1] + self.mem_state[0:self.cache_size - need_size + 1]
        can_used_loc = self.indexes[0:self.cache_size - need_size + 1][loc_sums == need_size]
        if can_used_loc.shape[0] == 0:
            # print(f'warn no enough pool space: to contiguous need_size {need_size} left_size {self.can_use_mem_size_prefix}')
            return None
        start_loc = can_used_loc[0]
        select_index = self.indexes[start_loc : start_loc + need_size]
        
        self.mem_state[select_index] = 0
        self.can_use_mem_size_prefix -= need_size
        start = start_loc.item()
        end = start + need_size
        return select_index, start, end


    def alloc_suffix(self, need_size):
        assert False
        if need_size > self.can_use_mem_size_suffix:
            raise Exception(f'warn no enough pool space: need_size {need_size} left_size {self.can_use_mem_size_suffix}')
            return None
        
        self._mem_cum_sum = suffix_cumsum(self.mem_state, dim=0, dtype=torch.int32)
        select_index = torch.logical_and(self._mem_cum_sum <= need_size, self.mem_state == 1)
        select_index = self.indexes[select_index]
        self.mem_state[select_index] = 0
        self.can_use_mem_size_suffix -= len(select_index)
        return select_index
    

    def alloc_contiguous_suffix(self, need_size):
        assert False
        if need_size > self.can_use_mem_size_suffix:
            raise Exception(f'warn no enough pool space: need_size {need_size} left_size {self.can_use_mem_size_suffix}')
            return None
        
        self._mem_cum_sum = suffix_cumsum(self.mem_state, dim=0, dtype=torch.int32)
        assert len(self._mem_cum_sum) == self.cache_size
        loc_sums = (self._mem_cum_sum[0:self.cache_size - need_size + 1] - self._mem_cum_sum[need_size - 1:] +
                    self.mem_state[need_size - 1:])
        can_used_loc = self.indexes[0:self.cache_size - need_size + 1][loc_sums == need_size]
        if can_used_loc.shape[0] == 0:
            # print(f'warn no enough pool space: to contiguous need_size {need_size} left_size {self.can_use_mem_size_suffix}')
            return None
        start_loc = can_used_loc[0]
        select_index = self.indexes[start_loc : start_loc + need_size]
        
        self.mem_state[select_index] = 0
        self.can_use_mem_size_suffix -= need_size
        start = start_loc.item()
        end = start + need_size
        return select_index, start, end
 
    
    def free(self, free_index):
        """_summary_

        Args:
            free_index (torch.Tensor): _description_
        """
        self.can_use_mem_size += free_index.shape[0]
        # self.can_use_mem_size_prefix += torch.sum(free_index < self.cache_size)
        # self.can_use_mem_size_suffix += torch.sum(free_index >= self.cache_size)
        self.mem_state[free_index] = 1

        # if self.can_use_mem_size_prefix + self.can_use_mem_size_suffix == self.tot_size:
        #     print(f"freed all gpu mem size {self.tot_size}")
        # print(f"free state {self.can_use_mem_size_prefix} + {self.can_use_mem_size_suffix} all {self.tot_size}")
        return
    
    def free_all(self):
        self.mem_state[:] = 1
        self.can_use_mem_size = self.tot_size
        # self.can_use_mem_size_prefix = self.cache_size
        # self.can_use_mem_size_suffix = self.tot_size - self.cache_size
    

    def delete_all_pool(self):
        self.mem_state = None
        self._mem_cum_sum = None
        self.indexes = None
        self.can_use_mem_size = 0
        # self.can_use_mem_size_prefix = 0
        # self.can_use_mem_size_suffix = 0
        self.buffer = None
        gc.collect()

    def delete_all_cache(self):
        self.delete_all_pool()


    def reset_all_pool(self):
        # print("total size : ", self.tot_size) # 10000
        self.mem_state = torch.ones((self.tot_size,), dtype=torch.bool, device="cuda")
        self._mem_cum_sum = torch.empty((self.tot_size,), dtype=torch.int32, device="cuda")
        self.indexes = torch.arange(0, self.tot_size, dtype=torch.long, device="cuda")
        self.can_use_mem_size = self.tot_size
        # self.can_use_mem_size_prefix = self.cache_size
        # self.can_use_mem_size_suffix = self.tot_size - self.cache_size
        self.key_buffer = [torch.empty((self.tot_size, self.head_num, self.head_dim),
                                       dtype=self.dtype, device="cuda")
                           for _ in range(self.layer_num)]
        self.value_buffer = [torch.empty((self.tot_size, self.head_num, self.head_dim),
                                       dtype=self.dtype, device="cuda")
                           for _ in range(self.layer_num)]
        self.cpu_mem_manager = CPUMemoryManager(self.key_buffer, self.value_buffer)
 

    def reset_all_cache(self):
        self.reset_all_pool()

    def __repr__(self):
        return ("MemoryAllocator: \n"
                f"dtype = {self.dtype}, \n"
                f"head_num = {self.head_num}, \n"
                f"head_dim = {self.head_dim}, \n"
                f"layer_num = {self.layer_num}, \n"
                f"cell_size = {self.cell_size}, \n"
                f"tot_size = {self.tot_size}, \n"
                f"cache_size = {self.cache_size}, \n")
    
    def offload_req_to_cpu(self, req:Req, infer_batch:InferBatch):
        print("==========save kv cache to cpu ============")
        self.cpu_mem_manager.offload(req, infer_batch, self.key_buffer, self.value_buffer)

    def load_req_from_cpu(self, req:Req, infer_batch:InferBatch, vocab_size) -> InferBatch:
        # alloc memory
        return self.cpu_mem_manager.load(req, infer_batch, self, vocab_size)

class CPUMemoryManager:
    def __init__(self, gpu_key_buffer, gpu_value_buffer):
        self.key_buffer = [layer_buffer.to('cpu') for layer_buffer in gpu_key_buffer]
        self.value_buffer = [layer_buffer.to('cpu') for layer_buffer in gpu_value_buffer]
        self.request_to_buffer = {}
    
    def offload(self, req:Req, infer_batch:InferBatch, key_buffer, value_buffer):
        indices = infer_batch.get_indices(req)
        self.transfer_gpu_to_cpu(req, indices, key_buffer, value_buffer)
        infer_batch.mem_manager.free(indices)

    def load(self, req:Req, infer_batch:InferBatch, mem_manager:MemoryAllocator, vocab_size):
        # 模仿LoraUnorderedBatchInfer:: _prefill函数
        need_size = len(self.request_to_buffer[req.request_id]['cpu_key_buffer'][0])
        indices = mem_manager.alloc(need_size) # real blocks_idx
        new_infer_batch = self.transfer_cpu_to_gpu(req, indices, infer_batch, mem_manager.key_buffer, mem_manager.value_buffer, vocab_size)
        return new_infer_batch
        
    def transfer_gpu_to_cpu(self, req:Req, indices, key_buffer, value_buffer):
        
        cpu_key_buffer = [layer_buffer[indices, :, :].to('cpu') for layer_buffer in key_buffer]
        cpu_value_buffer = [layer_buffer[indices, :, :].to('cpu') for layer_buffer in value_buffer]

        self.request_to_buffer[req.request_id] = {
            "cpu_key_buffer": cpu_key_buffer,
            "cpu_value_buffer": cpu_value_buffer,
        }
    
    def transfer_cpu_to_gpu(self, req:Req, indices, infer_batch:InferBatch, key_buffer, value_buffer, vocab_size):
        cpu_buffer = self.request_to_buffer.pop(req.request_id)
        cpu_key_buffer = cpu_buffer['cpu_key_buffer']
        cpu_value_buffer = cpu_buffer['cpu_value_buffer']
        gpu_key_buffer = [layer_buffer.to('cuda') for layer_buffer in cpu_key_buffer]
        gpu_value_buffer = [layer_buffer.to('cuda') for layer_buffer in cpu_value_buffer]

        # maintain kv cache
        layer_num = len(gpu_key_buffer)
        for i in range(layer_num):
            key_buffer[i][indices, :, :] = gpu_key_buffer[i]
            value_buffer[i][indices, :, :] = gpu_value_buffer[i]

        # maintain infer_batch

        # init
        requests_idx_mapping = {}
        # print("infer_batch.requests", infer_batch.requests)
        requests = infer_batch.requests + [req.to_rpc_obj()]
        all_input_ids = []
        input_lengths = []

        nopad_total_token_num = 0
        nopad_max_len_in_batch = 0
        nopad_b_loc = torch.empty((len(requests), setting['max_req_total_len'] + 12),
                                  dtype=torch.long, device='cuda')
        nopad_b_start_loc = torch.zeros(len(requests), dtype=torch.int32, device='cuda')
        nopad_b_seq_len = torch.zeros(len(requests), dtype=torch.int32, device='cuda')
        input_ids = torch.zeros(len(requests), dtype=torch.int64, device='cuda')

        batch_id = infer_batch.batch_id
        requests_idx_mapping = infer_batch.requests_idx_mapping
        batch_size = len(requests)
        requests_idx_mapping[req.request_id] = batch_size - 1

        # print("infer_batch.all_input_ids", infer_batch.all_input_ids)
        all_input_ids = infer_batch.all_input_ids + [req.prompt_ids]
        # print("all_input_ids", all_input_ids)
        
        # 不同于prefill，从kv cache恢复后，只需要加入最后一个token，进行decode，而不是加入所有all_input_ids
        input_ids[:-1] = infer_batch.input_ids
        input_ids[-1] = req.prompt_ids[-1]
        # input_lengths = infer_batch.input_lengths.append(len(req.prompt_ids))
        input_lengths = infer_batch.input_lengths + [len(req.prompt_ids)]

        nopad_b_seq_len[:-1] = infer_batch.nopad_b_seq_len
        nopad_b_seq_len[-1] = len(req.prompt_ids)
        nopad_max_len_in_batch = torch.max(nopad_b_seq_len).item()
        nopad_b_start_loc[1:] = torch.cumsum(nopad_b_seq_len, dim=0, dtype=torch.int32)[0:-1]
        nopad_total_token_num = torch.sum(nopad_b_seq_len).item()

        assert nopad_max_len_in_batch >= infer_batch.nopad_max_len_in_batch, "Error in load kv cache"
        # nopad_b_loc[ : -1, 0 : (nopad_max_len_in_batch - 1)] = infer_batch.nopad_b_loc[:, (infer_batch.nopad_max_len_in_batch - 1) - (nopad_max_len_in_batch - 1): (infer_batch.nopad_max_len_in_batch - 1)]
        # nopad_b_loc[-1, 0 : (nopad_max_len_in_batch - 1)] = indices
        nopad_b_loc[:-1, (nopad_max_len_in_batch - 1) - (infer_batch.nopad_max_len_in_batch - 1) : (nopad_max_len_in_batch - 1)] = infer_batch.nopad_b_loc[:, : (infer_batch.nopad_max_len_in_batch - 1)]
        nopad_b_loc[-1, (nopad_max_len_in_batch - 1) - (len(indices)): (nopad_max_len_in_batch - 1)] = torch.tensor(indices, dtype=torch.long, device='cuda')
        # print("ssssssss ", (nopad_max_len_in_batch - 1) - len(indices), " : ", (nopad_max_len_in_batch - 1), " ,", len(indices))
        out_token_id_counts = infer_batch.out_token_id_counts + [collections.defaultdict(int)]
        
        sampling_param = req.to_rpc_obj()['sampling_param']
        sampling_param['vocab_size'] = vocab_size
        sampling_param_list = infer_batch.sampling_param_list + [InferSamplingParams(**sampling_param)]
        
        mem_manager = infer_batch.mem_manager
        adapter_dirs = infer_batch.adapter_dirs + [req.adapter_dir]

        # print("input_ids", input_ids.shape, " vs ", infer_batch.input_ids.shape)
        # print("nopad_b_loc", nopad_b_loc.shape, " vs ", infer_batch.nopad_b_loc.shape)
        # print("nopad_b_seq_len", nopad_b_seq_len.shape, " vs ", infer_batch.nopad_b_seq_len.shape)
        # print("nopad_max_len_in_batch", nopad_max_len_in_batch, " vs ", infer_batch.nopad_max_len_in_batch)
        # print("nopad_b_start_loc", nopad_b_start_loc.shape, " vs ", infer_batch.nopad_b_start_loc.shape)

        del cpu_buffer
        assert req.request_id not in self.request_to_buffer, f"{req.request_id} still in cpu kv cache"

        return InferBatch(
            batch_id=batch_id, #
            requests=requests, #
            requests_idx_mapping=requests_idx_mapping, #
            input_ids=input_ids, #
            input_lengths=input_lengths, #
            all_input_ids=all_input_ids, #
            nopad_total_token_num=nopad_total_token_num,  #
            nopad_max_len_in_batch=nopad_max_len_in_batch, #
            nopad_b_loc=nopad_b_loc, #???
            nopad_b_start_loc=nopad_b_start_loc, 
            nopad_b_seq_len=nopad_b_seq_len, 
            out_token_id_counts=out_token_id_counts,
            sampling_param_list=sampling_param_list,
            mem_manager=mem_manager, #
            adapter_dirs=adapter_dirs, #
        )