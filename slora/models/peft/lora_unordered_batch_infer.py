import numpy as np
import json
import time
import torch
import torch.nn as nn
from typing import final
import nvtx
import asyncio

from slora.common.infer_utils import init_bloc
from slora.models.llama.triton_kernel.context_flashattention_nopad import context_attention_fwd
from slora.models.llama.triton_kernel.rotary_emb import rotary_emb_fwd
from slora.models.peft.triton_kernel.lora.lora_prefill import lora_get_qkvo_fwd_shrink, lora_get_qkvo_fwd_expand
from slora.server.router.model_infer.naive_infer_adapter import NaiveInferAdapter
from slora.utils.infer_utils import mark_cost_time
from slora.utils.infer_utils import calculate_time, mark_start, mark_end
from slora._kernels import dispatch_bgmv
from slora.utils.infer_utils import nvtx_decorator, nvtx_decorator_async, use_stream, TORCH_STREAMS, stream_wrapper


class LoraUnorderedBatchInfer:

    @nvtx_decorator("PEFT __init__", 'skyblue')
    def __init__(self, base_model, adapters, infer_adapter=None):
        self.base_model = base_model

        lora_layer_dim = [adapter.r if adapter is not None else 0 for adapter in adapters]
        self.max_lora_dim = max(lora_layer_dim)

        self.req_bins = torch.zeros(len(adapters), dtype=torch.long, device="cuda")

        if infer_adapter is not None:
            self.infer_adapter = infer_adapter
            if isinstance(infer_adapter, NaiveInferAdapter):
                self.key_buffer = infer_adapter.key_buffer
                self.value_buffer = infer_adapter.value_buffer
            else:
                self.key_buffer = infer_adapter.mem_manager.key_buffer
                self.value_buffer = infer_adapter.mem_manager.value_buffer
            for i, adapter in enumerate(adapters):
                # FIX ME @TODO: currently not supporting adapter is None
                if adapter is None: continue
                idx = infer_adapter.adapter_dirs.index(adapter.lora_dir)
                self.req_bins[i] = idx
        
        self.kv_embed_dim = base_model.tp_k_head_num_ * base_model.head_dim_
        self.batch_size = None


    @torch.no_grad()
    @nvtx_decorator("PEFT forward", 'skyblue')
    def forward(
            self,
            batch_size, # number of request
            total_token_num,
            max_len_in_batch,
            input_ids, # 1D input tensor
            b_loc, # mapping to memory pool
            b_start_loc, # the start index of each request
            b_seq_len, # the current length of each request
            is_prefill=True,
            use_bmm=True,
            no_lora_compute=False,
            no_lora_copy=False):
        self.batch_size = batch_size
        # Notice that batch_lora only support decoding
        assert len(b_loc) == len(b_start_loc) == len(b_seq_len)
        self.delta = []

        self.max_b_seq_len = torch.max(b_seq_len).item()

        if is_prefill:
            assert(len(self.req_bins)==len(b_seq_len))
            self.batch_req_bins = torch.repeat_interleave(self.req_bins, b_seq_len)
            # self.b_start_loc = torch.cumsum(torch.cat([torch.tensor([0], dtype=torch.long, device="cuda"), b_seq_len[:-1]]), dim=0)
            for _ in range(3):
                self.delta.append(torch.zeros((len(self.batch_req_bins), self.max_lora_dim), dtype=torch.float16, device="cuda"))

            return self._prefill(batch_size, total_token_num, max_len_in_batch,
                                 input_ids,
                                 b_loc, b_start_loc, b_seq_len, no_lora_compute)
        else:
            for _ in range(3):
                self.delta.append(torch.zeros((len(b_seq_len), self.max_lora_dim), dtype=torch.float16, device="cuda"))
            return self._decode(batch_size, total_token_num, max_len_in_batch,
                                input_ids,
                                b_loc, b_start_loc, b_seq_len,
                                no_lora_compute, no_lora_copy)


    @nvtx_decorator("PEFT _prefill", 'skyblue')
    def _prefill(self, batch_size, total_token_num, max_len_in_batch,
                 input_ids,
                 b_loc, b_start_loc, b_seq_len, no_lora_compute=False):

        infer_state = self.base_model.infer_state_class()
        infer_state.is_prefill = True
        infer_state.batch_size = batch_size
        infer_state.total_token_num = total_token_num
        infer_state.max_len_in_batch = max_len_in_batch
        assert (input_ids.shape[0] == total_token_num)
        assert (b_loc.shape[0] == b_start_loc.shape[0] == b_seq_len.shape[0])

        b_seq_len_numpy = b_seq_len.cpu().numpy()
        position_ids = torch.from_numpy(np.concatenate([np.arange(0, b_seq_len_numpy[i])
                                        for i in range(len(b_seq_len_numpy))], axis=0)).cuda()
        infer_state.position_cos = torch.index_select(
                self.base_model._cos_cached, 0, position_ids).view(position_ids.shape[0], -1)
        infer_state.position_sin = torch.index_select(
                self.base_model._sin_cached, 0, position_ids).view(position_ids.shape[0], -1)
        position_ids = None

        infer_state.b_loc = b_loc
        infer_state.b_start_loc = b_start_loc
        infer_state.b_seq_len = b_seq_len
        infer_state.mem_manager = self.base_model.mem_manager
        infer_state.prefill_mem_index = self.base_model.mem_manager.alloc(infer_state.total_token_num)
        infer_state.prefill_key_buffer = torch.empty(
                (infer_state.total_token_num, self.base_model.tp_k_head_num_, self.base_model.head_dim_),
                dtype=torch.float16, device="cuda")
        infer_state.prefill_value_buffer = torch.empty(
                (infer_state.total_token_num, self.base_model.tp_k_head_num_, self.base_model.head_dim_),
                dtype=torch.float16, device="cuda")
        init_bloc(b_loc, b_seq_len, max_len_in_batch, infer_state.prefill_mem_index)
        
        predict_logics = self._context_forward(input_ids, infer_state, no_lora_compute)
        return predict_logics


    @nvtx_decorator("PEFT _decode", 'skyblue')
    def _decode(self, batch_size, total_token_num, max_len_in_batch,
                input_ids,
                b_loc, b_start_loc, b_seq_len, no_lora_compute=False, no_lora_copy=False):
        infer_state = self.base_model.infer_state_class()
        infer_state.is_prefill = False
        infer_state.batch_size = batch_size
        infer_state.total_token_num = total_token_num
        infer_state.max_len_in_batch = max_len_in_batch
        assert (b_loc.shape[0] == b_start_loc.shape[0] == b_seq_len.shape[0])

        infer_state.b_loc = b_loc
        infer_state.b_start_loc = b_start_loc
        infer_state.b_seq_len = b_seq_len
        
        infer_state.mem_manager = self.base_model.mem_manager

        alloc_mem = self.base_model.mem_manager.alloc_contiguous(batch_size)
        if alloc_mem is not None:
            infer_state.decode_is_contiguous = True
            infer_state.decode_mem_index = alloc_mem[0]
            infer_state.decode_mem_start = alloc_mem[1]
            infer_state.decode_mem_end = alloc_mem[2]
            b_loc[:, max_len_in_batch - 1] = infer_state.decode_mem_index
        else:
            infer_state.decode_is_contiguous = False
            alloc_mem = self.base_model.mem_manager.alloc(batch_size)
            infer_state.decode_mem_index = alloc_mem
            infer_state.decode_key_buffer = torch.empty(
                    (batch_size, self.base_model.tp_k_head_num_, self.base_model.head_dim_),
                    dtype=torch.float16, device="cuda")
            infer_state.decode_value_buffer = torch.empty(
                    (batch_size, self.base_model.tp_k_head_num_, self.base_model.head_dim_),
                    dtype=torch.float16, device="cuda")
            b_loc[:, max_len_in_batch - 1] = infer_state.decode_mem_index

        infer_state.init_some_extra_state(self.base_model, batch_size, total_token_num, max_len_in_batch,
                                          input_ids, b_loc, b_start_loc, b_seq_len, False)
        predict_logics = self._token_forward(input_ids, infer_state, no_lora_compute, no_lora_copy)
        return predict_logics


    @final
    @nvtx_decorator("PEFT _context_forward", 'skyblue')
    def _context_forward(self, input_ids, infer_state, no_lora_compute=False):
        cuda_input_ids = input_ids
        input_embs = self.base_model.pre_infer.context_forward(
                cuda_input_ids, infer_state, self.base_model.pre_post_weight)
        for i in range(self.base_model.layers_num):
            input_embs = self._lora_context_forward(i, input_embs, infer_state, no_lora_compute)
        predict_logics = self.base_model.post_infer.token_forward(
                input_embs, infer_state, self.base_model.pre_post_weight, return_logics=True)
        return predict_logics


    @final
    @nvtx_decorator("PEFT _token_forward", 'skyblue')
    def _token_forward(self, input_ids, infer_state, no_lora_compute=False, no_lora_copy=False):
        cuda_input_ids = input_ids
        input_embs = self.base_model.pre_infer.token_forward(
                cuda_input_ids, infer_state, self.base_model.pre_post_weight)
        for i in range(self.base_model.layers_num):
            input_embs = self._lora_token_forward(i, input_embs, infer_state, no_lora_compute, no_lora_copy)
        predict_logics = self.base_model.post_infer.token_forward(
                input_embs, infer_state, self.base_model.pre_post_weight, return_logics=True)
        return predict_logics


    @final
    @nvtx_decorator("PEFT _lora_context_forward", 'skyblue')
    def _lora_context_forward(self, layer_id, input_embs, infer_state, no_lora_compute=False):
        self._lora_context_attention(layer_id, input_embs, infer_state, no_lora_compute)
        layer_weight = self.base_model.trans_layers_weight[layer_id]
        layer_infer = self.base_model.layers_infer[layer_id]
        layer_infer._context_ffn(input_embs, infer_state, layer_weight)
        return input_embs


    @final
    # @calculate_time(show=True, min_cost_ms=0)
    @nvtx_decorator("PEFT _lora_token_forward", 'skyblue')
    def _lora_token_forward(self, layer_id, input_embs, infer_state, no_lora_compute=False, no_lora_copy=False):
        self._lora_token_attention(layer_id, input_embs, infer_state, no_lora_compute, no_lora_copy)
        layer_weight = self.base_model.trans_layers_weight[layer_id]
        layer_infer = self.base_model.layers_infer[layer_id]
        # mark_start("token_ffn")
        layer_infer._token_ffn(input_embs, infer_state, layer_weight)
        # mark_end("token_ffn")
        return input_embs


    # @mark_cost_time("trans context flash forward time cost")  # dont to remove this, will make performence down, did not know why
    @nvtx_decorator("PEFT _lora_context_attention", 'skyblue')
    def _lora_context_attention(self, layer_id, input_embs, infer_state, no_lora_compute=False):
        layer_weight = self.base_model.trans_layers_weight[layer_id]
        layer_infer = self.base_model.layers_infer[layer_id]
        # layer normalization
        input1 = layer_infer._att_norm(input_embs, infer_state, layer_weight)
        # fetch k, v
        cache_k, cache_v = layer_infer._pre_cache_kv(infer_state, layer_weight)
        # gen new q, k, v (batch different adapters)
        q = self._lora_get_qkv(layer_id, input1, cache_k, cache_v, infer_state, no_lora_compute)
        input1 = None
        layer_infer._post_cache_kv(cache_k, cache_v, infer_state, layer_weight)
        # compute attention
        o = layer_infer._context_attention_kernel(q, cache_k, cache_v, infer_state, layer_weight)
        q = None
        o = self._lora_get_o(layer_id, o, infer_state, no_lora_compute)
        # if self.world_size_ > 1:
        #     dist.all_reduce(o, op=dist.ReduceOp.SUM, async_op=False)
        # residual
        input_embs.add_(o.view(-1, layer_infer.embed_dim_))
        return


    # @calculate_time(show=True, min_cost_ms=0)
    # this impl dont to use @mark_cost_time
    @nvtx_decorator("PEFT _lora_token_attention", 'skyblue')
    def _lora_token_attention(self, layer_id, input_embs, infer_state, no_lora_compute=False, no_lora_copy=False):
        layer_weight = self.base_model.trans_layers_weight[layer_id]
        layer_infer = self.base_model.layers_infer[layer_id]
        # layer normalization
        input1 = layer_infer._att_norm(input_embs, infer_state, layer_weight)
        # fetch k, v
        cache_k, cache_v = layer_infer._pre_cache_kv(infer_state, layer_weight)
        # gen new q, k, v (batch different adapters)
        q = self._batch_lora_get_qkv(layer_id, input1, cache_k, cache_v, infer_state, no_lora_compute, no_lora_copy)
        input1 = None
        layer_infer._post_cache_kv(cache_k, cache_v, infer_state, layer_weight)
        # compute attention
        o = layer_infer._token_attention_kernel(q, infer_state, layer_weight)
        q = None
        o = self._batch_lora_get_o(layer_id, o, infer_state, no_lora_compute)
        # if self.world_size_ > 1:
        #     dist.all_reduce(o, op=dist.ReduceOp.SUM, async_op=False)
        input_embs.add_(o.view(-1, layer_infer.embed_dim_))
        return
    

    # @calculate_time(show=True, min_cost_ms=0)
    @nvtx_decorator("PEFT _batch_lora_get_qkv", 'skyblue')
    def _batch_lora_get_qkv(self, layer_id, input_embs, cache_k, cache_v, infer_state, no_lora_compute=False, no_lora_copy=False)->torch.Tensor:
        # if use_stream():
        #     loop = asyncio.get_event_loop()
        #     q = self._stream_batch_lora_get_qkv(layer_id, input_embs, cache_k, cache_v, infer_state, no_lora_compute, no_lora_copy)
        #     return q
        base_model = self.base_model
        base_layer_weight = base_model.trans_layers_weight[layer_id]
        base_layer_infer = base_model.layers_infer[layer_id]

        # q (bs, H)
        with nvtx.annotate("torch.mm get_q", color='green'):
            q = torch.mm(input_embs.view(-1, base_layer_infer.embed_dim_), base_layer_weight.q_weight_)
         # @TODO: fix me, filter requests querying only base model
        assert(len(q)==len(self.req_bins))

        if not no_lora_compute:
            # mark_start("get_q")
            # j_dict = {}
            # j_dict['input_embs'] = input_embs.tolist()
            # j_dict['base_layer_infer.embed_dim_'] = base_layer_infer.embed_dim_
            # j_dict['self.key_buffer[layer_id]'] = self.key_buffer[layer_id].tolist()
            # j_dict['self.value_buffer[layer_id]'] = self.value_buffer[layer_id].tolist()
            # j_dict['self.infer_adapter.a_start'] = self.infer_adapter.a_start.tolist()
            # j_dict['self.infer_adapter.a_len'] = self.infer_adapter.a_len.tolist()
            # j_dict['self.infer_adapter.a_loc'] = self.infer_adapter.a_loc.tolist()
            # j_dict['self.req_bins'] = self.req_bins.tolist()
            # j_dict['self.infer_adapter.a_scaling'] = self.infer_adapter.a_scaling.tolist()
            # j_dict['self.delta'] = [d.tolist() for d in self.delta]
            # with open(f"./rand_datas/kernel_inputs_{int(time.time())}.json", 'w') as f:
            #     json.dump(j_dict, f)
            
            
            delta_qA = self.delta[0]
            with nvtx.annotate("dispatch_bgmv_Ad_%d_bs_%d" % (len(self.infer_adapter.adapter_dirs), self.batch_size), color='red'):
                dispatch_bgmv(delta_qA, input_embs.view(-1, base_layer_infer.embed_dim_), 
                            self.key_buffer[layer_id], 
                            self.infer_adapter.a_start, self.infer_adapter.a_len, 
                            self.infer_adapter.a_loc, self.req_bins, 0, self.infer_adapter.a_scaling)
            with nvtx.annotate("dispatch_bgmv_Ad_%d_bs_%d" % (len(self.infer_adapter.adapter_dirs), self.batch_size), color='red'):
                dispatch_bgmv(q, delta_qA, self.value_buffer[layer_id], self.infer_adapter.a_start, 
                            self.infer_adapter.a_len, self.infer_adapter.a_loc, 
                            self.req_bins, 0, self.infer_adapter.a_scaling)
            # delta_qA = None
            # mark_end("get_q")

        rotary_emb_fwd(q.view(-1, base_layer_infer.tp_q_head_num_, base_model.head_dim_),
                          infer_state.position_cos, infer_state.position_sin)

        # k (bs, H)
        with nvtx.annotate("torch.mm get_k", color='green'):
            torch.mm(input_embs.view(-1, base_layer_infer.embed_dim_), base_layer_weight.k_weight_,
                 out=cache_k.view(-1, base_model.tp_k_head_num_ * base_model.head_dim_))

        if not no_lora_compute:
            # mark_start("get_k")
            delta_kA = self.delta[1]
            with nvtx.annotate("dispatch_bgmv_Ad_%d_bs_%d" % (len(self.infer_adapter.adapter_dirs), self.batch_size), color='red'):
                dispatch_bgmv(delta_kA, input_embs.view(-1, base_layer_infer.embed_dim_), 
                            self.key_buffer[layer_id], 
                            self.infer_adapter.a_start, self.infer_adapter.a_len, 
                            self.infer_adapter.a_loc, self.req_bins, 1, self.infer_adapter.a_scaling)
            with nvtx.annotate("dispatch_bgmv_Ad_%d_bs_%d" % (len(self.infer_adapter.adapter_dirs), self.batch_size), color='red'):
                dispatch_bgmv(cache_k.view(-1, base_model.tp_k_head_num_ * base_model.head_dim_), 
                            delta_kA, self.value_buffer[layer_id], self.infer_adapter.a_start, 
                            self.infer_adapter.a_len, self.infer_adapter.a_loc, 
                            self.req_bins, 1, self.infer_adapter.a_scaling)
            # delta_kA = None
            # mark_end("get_k")

        rotary_emb_fwd(cache_k, infer_state.position_cos, infer_state.position_sin)

        # v (bs, H)
        with nvtx.annotate("torch.mm get_v", color='green'):
            torch.mm(input_embs.view(-1, base_layer_infer.embed_dim_), base_layer_weight.v_weight_,
                 out=cache_v.view(-1, base_model.tp_k_head_num_ * base_model.head_dim_))

        if not no_lora_compute:
            # mark_start("get_v")
            delta_vA = self.delta[2]
            with nvtx.annotate("dispatch_bgmv_Ad_%d_bs_%d" % (len(self.infer_adapter.adapter_dirs), self.batch_size), color='red'):
                dispatch_bgmv(delta_vA, input_embs.view(-1, base_layer_infer.embed_dim_), 
                            self.key_buffer[layer_id], 
                            self.infer_adapter.a_start, self.infer_adapter.a_len, 
                            self.infer_adapter.a_loc, self.req_bins, 2, self.infer_adapter.a_scaling)
            with nvtx.annotate("dispatch_bgmv_Ad_%d_bs_%d" % (len(self.infer_adapter.adapter_dirs), self.batch_size), color='red'):
                dispatch_bgmv(cache_v.view(-1, base_model.tp_k_head_num_ * base_model.head_dim_), 
                            delta_vA, self.value_buffer[layer_id], self.infer_adapter.a_start, 
                            self.infer_adapter.a_len, self.infer_adapter.a_loc, 
                            self.req_bins, 2, self.infer_adapter.a_scaling)
            # delta_vA = None
            # mark_end("get_v")

        return q

    @nvtx_decorator("PEFT _stream_batch_lora_get_qkv", 'skyblue')
    def _stream_batch_lora_get_qkv(self, layer_id, input_embs, cache_k, cache_v, infer_state, no_lora_compute=False, no_lora_copy=False)->torch.Tensor:
        def get_q(self, layer_id, input_embs, infer_state, no_lora_compute=False, no_lora_copy=False):
            @stream_wrapper(TORCH_STREAMS[0])
            @nvtx_decorator("torch.mm", 'green')
            def get_base_q():
                q = torch.mm(input_embs.view(-1, base_layer_infer.embed_dim_), base_layer_weight.q_weight_)
                return q
            
            @stream_wrapper(TORCH_STREAMS[1])
            @nvtx_decorator("dispatch_bgmv", 'red')
            def lora_shrink():
                dispatch_bgmv(delta_qA, input_embs.view(-1, base_layer_infer.embed_dim_), 
                                self.key_buffer[layer_id], 
                                self.infer_adapter.a_start, self.infer_adapter.a_len, 
                                self.infer_adapter.a_loc, self.req_bins, 0, self.infer_adapter.a_scaling)
            @stream_wrapper(TORCH_STREAMS[1])
            @nvtx_decorator("dispatch_bgmv", 'red')
            def lora_expand():
                dispatch_bgmv(q, delta_qA, self.value_buffer[layer_id], self.infer_adapter.a_start, 
                                self.infer_adapter.a_len, self.infer_adapter.a_loc, 
                                self.req_bins, 0, self.infer_adapter.a_scaling)
            
            if not no_lora_compute:
                delta_qA = self.delta[0]
                # G = await asyncio.gather(
                #     asyncio.to_thread(get_base_q),
                #     asyncio.to_thread(lora_shrink),
                #     asyncio.to_thread(lora_expand),
                # )
                # q = G[0]
                # q = get_base_q
                q = get_base_q()
                lora_shrink()
                lora_expand()
            else:
                q = get_base_q()

            assert(len(q)==len(self.req_bins))
            rotary_emb_fwd(q.view(-1, base_layer_infer.tp_q_head_num_, base_model.head_dim_),
                          infer_state.position_cos, infer_state.position_sin)
            
            return q
        
        def get_k(self, layer_id, input_embs, cache_k, infer_state, no_lora_compute=False, no_lora_copy=False):
            @stream_wrapper(TORCH_STREAMS[2])
            @nvtx_decorator("torch.mm", 'green')
            def get_base_k():
                torch.mm(input_embs.view(-1, base_layer_infer.embed_dim_), base_layer_weight.k_weight_,
                    out=cache_k.view(-1, base_model.tp_k_head_num_ * base_model.head_dim_))

            @stream_wrapper(TORCH_STREAMS[3])
            @nvtx_decorator("dispatch_bgmv", 'red')
            def lora_shrink():
                dispatch_bgmv(delta_kA, input_embs.view(-1, base_layer_infer.embed_dim_), 
                                self.key_buffer[layer_id], 
                                self.infer_adapter.a_start, self.infer_adapter.a_len, 
                                self.infer_adapter.a_loc, self.req_bins, 1, self.infer_adapter.a_scaling)
            @stream_wrapper(TORCH_STREAMS[3])
            @nvtx_decorator("dispatch_bgmv", 'red')
            def lora_expand():
                dispatch_bgmv(cache_k.view(-1, base_model.tp_k_head_num_ * base_model.head_dim_), 
                                delta_kA, self.value_buffer[layer_id], self.infer_adapter.a_start, 
                                self.infer_adapter.a_len, self.infer_adapter.a_loc, 
                                self.req_bins, 1, self.infer_adapter.a_scaling)
            
            if not no_lora_compute:
                delta_kA = self.delta[1]
                
                # await asyncio.gather(
                #     asyncio.to_thread(get_base_k),
                #     asyncio.to_thread(lora_shrink),
                #     asyncio.to_thread(lora_expand),
                # )
                get_base_k()
                lora_shrink()
                lora_expand()
            else:
                get_base_k()
            rotary_emb_fwd(cache_k, infer_state.position_cos, infer_state.position_sin)
        
        def get_v(self, layer_id, input_embs, cache_v, no_lora_compute=False, no_lora_copy=False):
            @stream_wrapper(TORCH_STREAMS[4])
            @nvtx_decorator("torch.mm", 'green')
            def get_base_v():
                torch.mm(input_embs.view(-1, base_layer_infer.embed_dim_), base_layer_weight.v_weight_,
                    out=cache_v.view(-1, base_model.tp_k_head_num_ * base_model.head_dim_))
            
            @stream_wrapper(TORCH_STREAMS[5])
            @nvtx_decorator("dispatch_bgmv", 'red')
            def lora_shrink():
                dispatch_bgmv(delta_vA, input_embs.view(-1, base_layer_infer.embed_dim_), 
                                self.key_buffer[layer_id], 
                                self.infer_adapter.a_start, self.infer_adapter.a_len, 
                                self.infer_adapter.a_loc, self.req_bins, 2, self.infer_adapter.a_scaling)
            @stream_wrapper(TORCH_STREAMS[5])
            @nvtx_decorator("dispatch_bgmv", 'red')
            def lora_expand():
                dispatch_bgmv(cache_v.view(-1, base_model.tp_k_head_num_ * base_model.head_dim_), 
                                delta_vA, self.value_buffer[layer_id], self.infer_adapter.a_start, 
                                self.infer_adapter.a_len, self.infer_adapter.a_loc, 
                                self.req_bins, 2, self.infer_adapter.a_scaling)
            
            get_base_v()
            if not no_lora_compute:
                delta_vA = self.delta[1]

                # await asyncio.gather(
                #     asyncio.to_thread(get_base_v),
                #     asyncio.to_thread(lora_shrink),
                #     asyncio.to_thread(lora_expand),
                # )
                get_base_v()
                lora_shrink()
                lora_expand()
            else:
                get_base_v()
    
        base_model = self.base_model
        base_layer_weight = base_model.trans_layers_weight[layer_id]
        base_layer_infer = base_model.layers_infer[layer_id]

        # q (bs, H)
        q = get_q(self, layer_id, input_embs, infer_state, no_lora_compute=False, no_lora_copy=False)
        # k 
        get_k(self, layer_id, input_embs, cache_k, infer_state, no_lora_compute=False, no_lora_copy=False)
        # v
        get_v(self, layer_id, input_embs, cache_v, no_lora_compute=False, no_lora_copy=False)
         # @TODO: fix me, filter requests querying only base model
        
        torch.cuda.synchronize()
        return q
    
    @nvtx_decorator("PEFT _lora_get_qkv", 'skyblue')
    def _lora_get_qkv(self, layer_id, input_embs, cache_k, cache_v, infer_state, no_lora_compute=False)->torch.Tensor:
        base_model = self.base_model
        base_layer_weight = base_model.trans_layers_weight[layer_id]
        base_layer_infer = base_model.layers_infer[layer_id]
        # q (S, H)
        q = torch.mm(input_embs.view(-1, base_layer_infer.embed_dim_),
                     base_layer_weight.q_weight_)
        assert(len(q)==len(self.batch_req_bins))
        # q = q_base + input * A * B * scaling
        # input: (S, H) A: (H, R) B: (R, H)
        if not no_lora_compute:
            # fix me: @TODO we need to filter out requests querying only base model
            delta_qA = self.delta[0]
            if self.max_b_seq_len >= 200 and self.max_lora_dim >= 64  and len(infer_state.b_seq_len) >= 2:
            # if 1 == 0:
                lora_get_qkvo_fwd_shrink(input_embs.view(-1, base_layer_infer.embed_dim_), 
                                         self.key_buffer[layer_id].view(-1, self.kv_embed_dim), 
                                         delta_qA, self.infer_adapter.a_loc, self.infer_adapter.a_start, 
                                         self.infer_adapter.a_len, infer_state.b_start_loc, 
                                         infer_state.b_seq_len, self.req_bins, base_layer_infer.embed_dim_, 
                                         0, self.max_lora_dim, self.max_b_seq_len)
                lora_get_qkvo_fwd_expand(delta_qA, self.value_buffer[layer_id].view(-1, self.kv_embed_dim), 
                                         q, self.infer_adapter.a_scaling, 
                                         self.infer_adapter.a_loc, self.infer_adapter.a_start, 
                                         self.infer_adapter.a_len, infer_state.b_start_loc, 
                                         infer_state.b_seq_len, self.req_bins, self.kv_embed_dim, 
                                         0, self.max_lora_dim, self.max_b_seq_len)
            else:
                with nvtx.annotate("dispatch_bgmv_Ad_%d_bs_%d" % (len(self.infer_adapter.adapter_dirs), self.batch_size), color='red'):
                    dispatch_bgmv(delta_qA, input_embs.view(-1, base_layer_infer.embed_dim_), 
                                self.key_buffer[layer_id],
                                self.infer_adapter.a_start, self.infer_adapter.a_len, 
                                self.infer_adapter.a_loc, self.batch_req_bins, 0, self.infer_adapter.a_scaling)
                with nvtx.annotate("dispatch_bgmv_Ad_%d_bs_%d" % (len(self.infer_adapter.adapter_dirs), self.batch_size), color='red'):
                    dispatch_bgmv(q, delta_qA, self.value_buffer[layer_id], self.infer_adapter.a_start, 
                                self.infer_adapter.a_len, self.infer_adapter.a_loc, 
                                self.batch_req_bins, 0, self.infer_adapter.a_scaling)
            # delta_qA = None

        rotary_emb_fwd(q.view(-1, base_layer_infer.tp_q_head_num_, base_model.head_dim_),
                       infer_state.position_cos, infer_state.position_sin)

        # k (S, H)
        torch.mm(input_embs.view(-1, base_layer_infer.embed_dim_), base_layer_weight.k_weight_,
                 out=cache_k.view(-1, base_model.tp_k_head_num_ * base_model.head_dim_))
        if not no_lora_compute:
            delta_kA = self.delta[1]
            if self.max_b_seq_len >= 200 and self.max_lora_dim >= 64  and len(infer_state.b_seq_len) >= 2:
            # if 1 == 0:
                lora_get_qkvo_fwd_shrink(input_embs.view(-1, base_layer_infer.embed_dim_), 
                                         self.key_buffer[layer_id].view(-1, self.kv_embed_dim), 
                                         delta_kA, self.infer_adapter.a_loc, self.infer_adapter.a_start, 
                                         self.infer_adapter.a_len, infer_state.b_start_loc, 
                                         infer_state.b_seq_len, self.req_bins, base_layer_infer.embed_dim_, 
                                         1, self.max_lora_dim, self.max_b_seq_len)
                lora_get_qkvo_fwd_expand(delta_kA, self.value_buffer[layer_id].view(-1, self.kv_embed_dim), 
                                         cache_k.view(-1, base_model.tp_k_head_num_ * base_model.head_dim_), 
                                         self.infer_adapter.a_scaling, 
                                         self.infer_adapter.a_loc, self.infer_adapter.a_start, 
                                         self.infer_adapter.a_len, infer_state.b_start_loc, 
                                         infer_state.b_seq_len, self.req_bins, self.kv_embed_dim, 
                                         1, self.max_lora_dim, self.max_b_seq_len)
            else:
                with nvtx.annotate("dispatch_bgmv_Ad_%d_bs_%d" % (len(self.infer_adapter.adapter_dirs), self.batch_size), color='red'):
                    dispatch_bgmv(delta_kA, input_embs.view(-1, base_layer_infer.embed_dim_), 
                                self.key_buffer[layer_id], 
                                self.infer_adapter.a_start, self.infer_adapter.a_len, 
                                self.infer_adapter.a_loc, self.batch_req_bins, 1, self.infer_adapter.a_scaling)
                with nvtx.annotate("dispatch_bgmv_Ad_%d_bs_%d" % (len(self.infer_adapter.adapter_dirs), self.batch_size), color='red'):
                    dispatch_bgmv(cache_k.view(-1, base_model.tp_k_head_num_ * base_model.head_dim_), 
                                delta_kA, self.value_buffer[layer_id], self.infer_adapter.a_start, 
                                self.infer_adapter.a_len, self.infer_adapter.a_loc, 
                                self.batch_req_bins, 1, self.infer_adapter.a_scaling)
            # delta_kA = None

        rotary_emb_fwd(cache_k, infer_state.position_cos, infer_state.position_sin)

        # v (S, H)
        torch.mm(input_embs.view(-1, base_layer_infer.embed_dim_), base_layer_weight.v_weight_,
                 out=cache_v.view(-1, base_model.tp_k_head_num_ * base_model.head_dim_))
        if not no_lora_compute:
            delta_vA = self.delta[2]
            if self.max_b_seq_len >= 200 and self.max_lora_dim >= 64 and len(infer_state.b_seq_len) >= 2:
            # if 1 ==0:
                lora_get_qkvo_fwd_shrink(input_embs.view(-1, base_layer_infer.embed_dim_), 
                                         self.key_buffer[layer_id].view(-1, self.kv_embed_dim), 
                                         delta_vA, self.infer_adapter.a_loc, self.infer_adapter.a_start, 
                                         self.infer_adapter.a_len, infer_state.b_start_loc, 
                                         infer_state.b_seq_len, self.req_bins, base_layer_infer.embed_dim_, 
                                         2, self.max_lora_dim, self.max_b_seq_len)
                lora_get_qkvo_fwd_expand(delta_vA, self.value_buffer[layer_id].view(-1, self.kv_embed_dim), 
                                         cache_v.view(-1, base_model.tp_v_head_num_ * base_model.head_dim_), 
                                         self.infer_adapter.a_scaling, 
                                         self.infer_adapter.a_loc, self.infer_adapter.a_start, 
                                         self.infer_adapter.a_len, infer_state.b_start_loc, 
                                         infer_state.b_seq_len, self.req_bins, self.kv_embed_dim, 
                                         2, self.max_lora_dim, self.max_b_seq_len)
            else:
                with nvtx.annotate("dispatch_bgmv_Ad_%d_bs_%d" % (len(self.infer_adapter.adapter_dirs), self.batch_size), color='red'):
                    dispatch_bgmv(delta_vA, input_embs.view(-1, base_layer_infer.embed_dim_), 
                                self.key_buffer[layer_id], 
                                self.infer_adapter.a_start, self.infer_adapter.a_len, 
                                self.infer_adapter.a_loc, self.batch_req_bins, 2, self.infer_adapter.a_scaling)
                with nvtx.annotate("dispatch_bgmv_Ad_%d_bs_%d" % (len(self.infer_adapter.adapter_dirs), self.batch_size), color='red'):
                    dispatch_bgmv(cache_v.view(-1, base_model.tp_k_head_num_ * base_model.head_dim_), 
                                delta_vA, self.value_buffer[layer_id], self.infer_adapter.a_start, 
                                self.infer_adapter.a_len, self.infer_adapter.a_loc, 
                                self.batch_req_bins, 2, self.infer_adapter.a_scaling)
            # delta_vA = None
        return q
    

    # @calculate_time(show=True, min_cost_ms=0)
    @nvtx_decorator("PEFT _batch_lora_get_o", 'skyblue')
    def _batch_lora_get_o(self, layer_id, input, infer_state, no_lora_compute=False)->torch.Tensor:
        base_model = self.base_model
        base_layer_weight = base_model.trans_layers_weight[layer_id]
        base_layer_infer = base_model.layers_infer[layer_id]
        with nvtx.annotate("torch.mm get_o", color='green'):
            o = torch.mm(input.view(-1, base_layer_infer.embed_dim_),
                          base_layer_weight.o_weight_)
        
        if not no_lora_compute:
            # mark_start("get_o")
            delta_oA = self.delta[0]
            with nvtx.annotate("dispatch_bgmv_Ad_%d_bs_%d" % (len(self.infer_adapter.adapter_dirs), self.batch_size), color='red'):
                dispatch_bgmv(delta_oA, input.view(-1, base_layer_infer.embed_dim_), 
                            self.key_buffer[layer_id], 
                            self.infer_adapter.a_start, self.infer_adapter.a_len, 
                            self.infer_adapter.a_loc, self.req_bins, 3, self.infer_adapter.a_scaling)
            with nvtx.annotate("dispatch_bgmv_Ad_%d_bs_%d" % (len(self.infer_adapter.adapter_dirs), self.batch_size), color='red'):
                dispatch_bgmv(o, delta_oA, self.value_buffer[layer_id], self.infer_adapter.a_start, 
                            self.infer_adapter.a_len, self.infer_adapter.a_loc, 
                            self.req_bins, 3, self.infer_adapter.a_scaling)
            # delta_oA = None
            # mark_end("get_o")
        return o


    @nvtx_decorator("PEFT _lora_get_o", 'skyblue')
    def _lora_get_o(self, layer_id, input, infer_state, no_lora_compute=False)->torch.Tensor:
        base_model = self.base_model
        base_layer_weight = base_model.trans_layers_weight[layer_id]
        base_layer_infer = base_model.layers_infer[layer_id]

        with nvtx.annotate("torch.mm get_o", color='green'):
            o = torch.mm(input.view(-1, base_layer_infer.embed_dim_),
                          base_layer_weight.o_weight_)
        if not no_lora_compute:
            delta_oA = self.delta[0]
            if self.max_b_seq_len >= 200 and self.max_lora_dim >= 64  and len(infer_state.b_seq_len) >= 2:
            # if 1 == 0:
                lora_get_qkvo_fwd_shrink(input.view(-1, base_layer_infer.embed_dim_), 
                                         self.key_buffer[layer_id].view(-1, self.kv_embed_dim), 
                                         delta_oA, self.infer_adapter.a_loc, self.infer_adapter.a_start, 
                                         self.infer_adapter.a_len, infer_state.b_start_loc, 
                                         infer_state.b_seq_len, self.req_bins, base_layer_infer.embed_dim_, 
                                         3, self.max_lora_dim, self.max_b_seq_len)
                lora_get_qkvo_fwd_expand(delta_oA, self.value_buffer[layer_id].view(-1, self.kv_embed_dim), 
                                         o, self.infer_adapter.a_scaling, 
                                         self.infer_adapter.a_loc, self.infer_adapter.a_start, 
                                         self.infer_adapter.a_len, infer_state.b_start_loc, 
                                         infer_state.b_seq_len, self.req_bins, base_layer_infer.embed_dim_, 
                                         3, self.max_lora_dim, self.max_b_seq_len)
            else:
                with nvtx.annotate("dispatch_bgmv_Ad_%d_bs_%d" % (len(self.infer_adapter.adapter_dirs), self.batch_size), color='red'):
                    dispatch_bgmv(delta_oA, input.view(-1, base_layer_infer.embed_dim_), 
                                self.key_buffer[layer_id], 
                                self.infer_adapter.a_start, self.infer_adapter.a_len, 
                                self.infer_adapter.a_loc, self.batch_req_bins, 3, self.infer_adapter.a_scaling)
                with nvtx.annotate("dispatch_bgmv_Ad_%d_bs_%d" % (len(self.infer_adapter.adapter_dirs), self.batch_size), color='red'):
                    dispatch_bgmv(o, delta_oA, self.value_buffer[layer_id], self.infer_adapter.a_start, 
                                self.infer_adapter.a_len, self.infer_adapter.a_loc, 
                                self.batch_req_bins, 3, self.infer_adapter.a_scaling)
            # delta_oA = None
        return o

