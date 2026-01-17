import uvloop
import asyncio
asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
import os
import pickle
import time
import torch
import zmq
import zmq.asyncio
from typing import Dict, List, Optional
import nvtx

from ..sampling_params import SamplingParams
from ..io_struct import Req, Batch, BatchAbortReq
from .model_infer.model_rpc import start_model_process, ModelRpcClient
from .req_queue import ReqQueue
from rpyc.utils.classic import obtain
from slora.utils.infer_utils import calculate_time
from ..io_struct import BatchTokenIdOut, AbortReq
from .stats import Stats

from slora.server.input_params import InputParams
from slora.models.peft.lora_adapter import get_lora_config
from slora.server.router.profiler import AlphaModel, BetaModel
from slora.server.router.pets_req_queue import PETSReqQueue
from slora.server.router.peft_req_queue import PEFTReqQueue
from slora.server.router.cluster_req_queue import ClusterReqQueue
from slora.server.router.abort_req_queue import AbortReqQueue
from slora.server.router.ILP_req_queue import ILPReqQueue
from slora.server.router.mess_req_queue import MessReqQueue
from slora.server.router.predictor import Predictor
from slora.server.router.lora_predictor import LoRAPredictor

from slora.utils.infer_utils import (get_profiler, nvtx_decorator_async, nvtx_decorator, 
                                     use_predictor, use_scheduler, use_recovery,
                                     calculate_time_async,
                                     load_percentiles)


class RouterManager:

    def __init__(self, weightdir, adapter_dirs, load_way, world_size, eos_id,
                 router_port, detokenization_port, model_rpc_ports,
                 input_params,
                 mode=[], log_stats=True, log_stats_interval=10):
        self.model_weightdir = weightdir
        self.adapter_dirs = adapter_dirs
        self.world_size = world_size
        self.load_way = load_way
        self.mode = mode
        self.input_params = input_params

        if self.input_params.prefetch:
            self.prefetch_stream = torch.cuda.Stream()
        else:
            self.prefetch_stream = None

        # get adapter rank
        self.lora_ranks = {}
        for lora_dir in adapter_dirs:
            config, _ = get_lora_config(lora_dir, input_params.dummy)
            self.lora_ranks[lora_dir] = config["r"]
        self.lora_ranks[None] = 0
        print("lora_ranks: ", self.lora_ranks)
        # exit()
        print("input_params:\n", input_params)
        if input_params.scheduler == "pets":
            print("Using PETSReqQueue")
            self.req_queue = PETSReqQueue(input_params.max_total_token_num, input_params.batch_max_tokens,
                                      input_params.running_max_req_size)
        elif input_params.scheduler == "peft":
            print("Using PEFTReqQueue")
            self.req_queue = PEFTReqQueue(input_params.max_total_token_num, input_params.batch_max_tokens,
                                      input_params.running_max_req_size)
        elif input_params.scheduler == 'ILP':
            print("Using ILPReqQueue")
            self.req_queue = ILPReqQueue(input_params.max_total_token_num, input_params.batch_max_tokens,
                                    input_params.running_max_req_size)
        elif input_params.scheduler == 'mess':
            print("Using MessReqQueue")
            self.req_queue = MessReqQueue(input_params.max_total_token_num, input_params.batch_max_tokens,
                                    input_params.running_max_req_size)
            
        elif input_params.batch_num_adapters is not None:
            print("Using ClusterReqQueue")
            self.req_queue = ClusterReqQueue(input_params.max_total_token_num, input_params.batch_max_tokens,
                                    input_params.running_max_req_size, input_params.batch_num_adapters)
        elif input_params.enable_abort:
            print("Using AbortReqQueue")
            self.req_queue = AbortReqQueue(input_params.max_total_token_num, input_params.batch_max_tokens,
                                      input_params.running_max_req_size)
        else:
            print("Using ReqQueue")
            self.req_queue = ReqQueue(input_params.max_total_token_num, input_params.batch_max_tokens,
                                    input_params.running_max_req_size)

        self.running_batch: Batch = None
        self.eos_id = eos_id
        self.has_wait_tokens = 0
        self.max_wait_tokens = 10
        
        context = zmq.asyncio.Context(2)
        self.recv_from_httpserver = context.socket(zmq.PULL)
        self.recv_from_httpserver.bind(f"tcp://127.0.0.1:{router_port}")
        
        self.send_to_detokenization = context.socket(zmq.PUSH)
        self.send_to_detokenization.connect(f"tcp://127.0.0.1:{detokenization_port}")
        self.model_rpc_ports = model_rpc_ports

        self.stats_tool = Stats(log_stats, log_stats_interval)
        self.is_offload_request = False

        # self.predictor = Predictor("/home/hadoop-hdp/codes/train_predictor/lslee/alpaca-llama-2-13b/distill-bert-extended-mixed-60/checkpoint-5800")
        use_lora_predictor = True
        if use_lora_predictor:
            lmsys_model_names = ['vicuna-13b', 'wizardlm-13b', 'palm-2', 'llama-2-13b-chat', 'koala-13b',
                   'claude-instant-1', 'oasst-pythia-12b', 'alpaca-13b', 'mpt-7b-chat',
                    'vicuna-7b', 'dolly-v2-12b', 'mpt-30b-chat', 'fastchat-t5-3b', 'chatglm-6b',
                    'claude-1', 'gpt-4', 'vicuna-33b', 'guanaco-33b', 'RWKV-4-Raven-14B',
                    'stablelm-tuned-alpha-7b', 'llama-13b', 
                    # 'gpt-3.5-turbo', 
                    'llama-2-7b-chat',
                    'claude-2', 'gpt4all-13b-snoozy'
                    ]
            predictor_dir='/workspace/distill-bert/power-aware-model-serving/output-token-len-prediction/results'
            LORA_DIR = {
                name:f"{predictor_dir}/{name}" for name in lmsys_model_names
            }
            lora_dirs = LORA_DIR.values()

            # load lora mapping
            with open("/workspace/S-LoRA/benchmarks/real_trace/lora_mapping/lmsys_trace_S2_a100-req-rate.pkl", "rb") as f:
                mapping_dict = pickle.load(f)
            adapter_dir_to_lmsys_model_mapping = mapping_dict['adapter_dir_to_lmsys_model_mapping']

            percentiles_dir = '/workspace/distill-bert/power-aware-model-serving/output-token-len-prediction/percentiles'
            percentiles = load_percentiles(percentiles_dir, lmsys_model_names)
            # print(percentiles)
            # exit()
            self.predictor = LoRAPredictor(input_params.predictor_path[0],
                                           input_params.bucket_max_output_length[0], 
                                   input_params.bucket_num[0],
                                   lora_dirs,
                                   adapter_dir_to_lmsys_model_mapping,
                                   percentiles)
        else:
            self.predictor = Predictor(input_params.predictor_path[0],
                                   input_params.bucket_max_output_length[0], 
                                   input_params.bucket_num[0])

        self.enable_recovery = use_recovery()
        # self.enable_recovery = False

        print("use_scheduler: ", use_scheduler())
        print("use_predictor: ", use_predictor())
        print("enable_recovery: ", use_recovery())

    async def wait_to_model_ready(self):
        self.model_rpcs: List[ModelRpcClient] = []
        for rank_id in range(self.world_size):
            rpc_model = await start_model_process(port=self.model_rpc_ports[rank_id], world_size=self.world_size)
            self.model_rpcs.append(rpc_model)

        init_model_ret = []
        for rank_id in range(self.world_size):  # async init model process
            init_model_ret.append(
                self.model_rpcs[rank_id].init_model(
                    rank_id,
                    self.world_size,
                    self.model_weightdir,
                    self.adapter_dirs,
                    self.input_params.max_total_token_num,
                    self.load_way,
                    self.mode,
                    input_params=self.input_params,
                    prefetch_stream=self.prefetch_stream,
                ))
        # 并发执行任务
        await asyncio.gather(*init_model_ret)
        return
    
    async def profile_prefill(self):
        res = []
        for rank_id in range(self.world_size):  # async init model process
            res.append(
                self.model_rpcs[rank_id].profile_prefill())

        results = await asyncio.gather(*res)
        self.alpha_model = AlphaModel(results[0])
        self.beta_model = BetaModel(results[0])
        # check if the path exists else create it
        cache_dir = os.path.expanduser("~/.cache/slora")
        if not os.path.exists(cache_dir):
            os.makedirs(cache_dir)
        with open(cache_dir+"/profile_results.pkl", "wb") as f:
            pickle.dump(results[0], f)
        return


    def add_req(
        self,
        adapter_dir: str,
        prompt_ids: List[int],
        sampling_params: SamplingParams,
        request_id: str
    ):
        predict_output_len = 1000
        if use_predictor():
            # predict_output_len = (self.predictor.predict(prompt_ids, sampling_params.output_len) + 1) * PER_BUCKET_LENGTH
            if isinstance(self.predictor, LoRAPredictor):
                lora_name = self.predictor.adapter_dir_to_lmsys_model_mapping[adapter_dir]
                predict_output_len = self.predictor.predict(prompt_ids, sampling_params.output_len, lora_name)
            else:
                predict_output_len = self.predictor.predict(prompt_ids, sampling_params.output_len)
        req = Req(adapter_dir, request_id, prompt_ids, sampling_params, predict_output_len)
        # print("predict_output_len:", req.predict_output_len) # 200 / 300
        self.req_queue.append(req)
        self.send_to_detokenization.send_pyobj(req.to_req_detokenization_state())
        return

    async def abort(self, request_id):
        if self.running_batch is not None:
            for req in self.running_batch.reqs:
                if req.request_id == request_id:
                    req.has_generate_finished = True
                    req.aborted = True
        for req in self.req_queue.waiting_req_list:
            if req.request_id == request_id:
                req.has_generate_finished = True
                req.aborted = True
        return

    async def loop_for_fwd(self,):
        counter_count = 0
        while True:
            await self._step()
            counter_count += 1
            if self.running_batch is not None:
                if counter_count % 10 == 0:
                    print("counter_count: ", counter_count,
                          "current_batch_size:", len(self.running_batch.reqs), 
                          "token_used_ratio:", self.running_batch.calcu_used_tokens() / self.input_params.max_total_token_num, 
                          "total_input_tokens:", self.running_batch.calcu_input_tokens(),
                          "total_output_tokens:" , self.running_batch.calcu_output_tokens(),
                          "total_used_tokens:", self.running_batch.calcu_input_tokens() + self.running_batch.calcu_output_tokens(),
                          "max_need_tokens:", self.running_batch.calcu_max_need_tokens(),
                          "predictor_accuracy:", self.predictor.cal_accuracy(),
                          "Adapters_total_size:", self.model_rpcs[0].model.get_all_adapter_size(self.running_batch.adapter_dirs),
                          "Internel_fragment:", self.running_batch.calcu_memory_fragment(),
                          "Reserved_memory:", self.running_batch.calcu_memory_reserved(self.model_rpcs[0].model.get_all_adapter_size(self.running_batch.adapter_dirs),
                                                                                       self.model_rpcs[0].model.model.mem_manager.tot_size),
                        #   "max token num:" , self.input_params.max_total_token_num,
                        #   "max token used ratio:", self.running_batch.calcu_max_tokens() / self.input_params.max_total_token_num,
                          "can_use_mem_size:", self.model_rpcs[0].model.model.mem_manager.can_use_mem_size,
                        #   "requests in current batch: ", self.running_batch.id_to_reqs.keys(),

                          )
                    
                    pass
                self.stats_tool.print_stats()
                
            if self.running_batch is None:
                await asyncio.sleep(0.01)  # 10ms

    async def _step(self):
        """
        事件处理循环
        """
        # 删除所有已经 finished 的 req
        if self.running_batch is None:
            new_batch = self.req_queue.generate_new_batch(self.running_batch, self.lora_ranks)
            if self.input_params.enable_abort and len(self.req_queue.abort_req_list) > 0:
                self.send_to_detokenization.send_pyobj(BatchAbortReq(self.req_queue.abort_req_list))
                self.req_queue.reset_abort_list()
            if new_batch is not None:
                self.stats_tool.count_prompt_tokens(new_batch)
                self.running_batch = new_batch

                # load adapters
                ret = []
                for tp_rank in range(self.world_size):
                    ret.append(self.model_rpcs[tp_rank].load_adapters(new_batch.adapter_dirs))
                await asyncio.gather(*ret)

                
                # merge adapter to base model
                if self.input_params.scheduler == "peft":
                    torch.cuda.synchronize()
                    ret = []
                    for tp_rank in range(self.world_size):
                        ret.append(self.model_rpcs[tp_rank].merge_adapter())
                    await asyncio.gather(*ret)
            
                torch.cuda.synchronize()
                # print("_prefile_batch") # print only at beginning
                await self._prefill_batch(self.running_batch)
                await self._filter_runing_batch()
                self.has_wait_tokens = 0
            return

        if self.has_wait_tokens < self.max_wait_tokens:
        # if False:
            self.stats_tool.count_output_tokens(self.running_batch)
            # prefetch
            if (self.input_params.prefetch and (self.has_wait_tokens == self.max_wait_tokens // 2 or
                self.has_wait_tokens == self.max_wait_tokens - 3) and self.input_params.scheduler != "peft"):
                next_batch = self.req_queue.next_batch()
                if next_batch is not None:
                    ret = []
                    for tp_rank in range(self.world_size):
                        ret.append(self.model_rpcs[tp_rank].load_adapters(
                            next_batch.adapter_dirs, prefetch=True))
                    await asyncio.gather(*ret)
            await self._decode_batch(self.running_batch)
            await self._filter_runing_batch()

            self.has_wait_tokens += 1
            return
        else:
            # schedule requests when reqs arrive/complete
            if use_scheduler():
                if self.req_queue.is_new_req_come == True or self.is_offload_request == True:
                    new_mini_batch = self.req_queue.generate_new_batch(self.running_batch, self.lora_ranks)
                    self.req_queue.is_new_req_come = False
                    self.is_offload_request = False
                else:
                    new_mini_batch = None
            else:
                # schedule after every decode
                new_mini_batch = self.req_queue.generate_new_batch(self.running_batch, self.lora_ranks)

            
            if self.input_params.enable_abort and len(self.req_queue.abort_req_list) > 0:
                self.send_to_detokenization.send_pyobj(BatchAbortReq(self.req_queue.abort_req_list))
                self.req_queue.reset_abort_list()
            if new_mini_batch is not None:
                prefill_batch, cpu_load_batch = new_mini_batch.split_by_recovery_strategy()

                if prefill_batch is not None:
                    await self._recovery_by_prefill(prefill_batch, token_num=prefill_batch.input_tokens())
                if cpu_load_batch is not None:
                    # load kv cache, 直接在running_batch中合并
                    print("========> loading kv cache from cpu")
                    await self._load_kv_cache_from_cpu(cpu_load_batch, token_num=cpu_load_batch.input_tokens())
                    self.stats_tool.count_output_tokens(self.running_batch)
                    # load adapter
                    await self._decode_batch(self.running_batch)
                    await self._filter_runing_batch()
                    print("======> finish cpu_load and decode")
                # self.stats_tool.count_prompt_tokens(new_mini_batch)

                # ret = []
                # for tp_rank in range(self.world_size):
                #     ret.append(self.model_rpcs[tp_rank].load_adapters(new_mini_batch.adapter_dirs))
                # await asyncio.gather(*ret)
                # # print("_prefill_batch new_mini_batch") # print when loading Adapters
                # await self._prefill_batch(new_mini_batch, minibatch=True)
                # if not new_mini_batch.is_clear():
                #     await self._merge_batch(self.running_batch, new_mini_batch)
                #     self.running_batch.merge(new_mini_batch)
                # self.has_wait_tokens = 0
            else:
                self.stats_tool.count_output_tokens(self.running_batch)
                await self._decode_batch(self.running_batch)
                await self._filter_runing_batch()
        

    async def _init_batch(self, batch: Batch):
        reqs = [r.to_rpc_obj() for r in batch.reqs]
        rets = [self.model_rpcs[tp_rank].init_batch(batch.batch_id, reqs) for tp_rank in range(self.world_size)]
        await asyncio.gather(*rets)
        return
    
    @nvtx_decorator_async("_prefill_batch", "purple")
    async def _prefill_batch(self, batch, minibatch=True):
        await self._init_batch(batch)
        rets = [self.model_rpcs[tp_rank].prefill_batch(batch.batch_id) for tp_rank in range(self.world_size)]
        ans = await asyncio.gather(*rets)
        if self.world_size != 1:
            req_to_out_token_id = obtain(ans[0])
        else:
            req_to_out_token_id = ans[0]
        self._add_token_id_to_req(batch, req_to_out_token_id)
        has_new_finished_req = batch.mark_finished_req(self.eos_id)
        self._send_to_detokenization_proc(batch, req_to_out_token_id)
        await self._handle_finish_req(batch, has_new_finished_req, minibatch=True)
        return
    
    @nvtx_decorator_async("_decode_batch", "blue")
    async def _decode_batch(self, batch:Batch):
        rets = [self.model_rpcs[tp_rank].decode_batch(batch.batch_id) for tp_rank in range(self.world_size)]
        ans = await asyncio.gather(*rets)
        if self.world_size != 1:
            req_to_out_token_id = obtain(ans[0])
        else:
            req_to_out_token_id = ans[0]
        self._add_token_id_to_req(batch, req_to_out_token_id)
        has_new_finished_req = batch.mark_finished_req(self.eos_id)
        self._send_to_detokenization_proc(batch, req_to_out_token_id)
        await self._handle_finish_req(batch, has_new_finished_req)
        return
    @nvtx_decorator_async("_filter_batch", "green")
    async def _filter_batch(self, batch: Batch):
        req_id_list = [r.request_id for r in batch.reqs]
        rets = [self.model_rpcs[tp_rank].filter_batch(batch.batch_id, req_id_list) for tp_rank in range(self.world_size)]
        await asyncio.gather(*rets)
        return

    @nvtx_decorator_async("_merge_batch", "green")
    async def _merge_batch(self, batch1, batch2):
        rets = [self.model_rpcs[tp_rank].merge_batch(batch1.batch_id, batch2.batch_id) for tp_rank in range(self.world_size)]
        await asyncio.gather(*rets)
        return

    @nvtx_decorator_async("_remove_batch", "green")
    async def _remove_batch(self, batch):
        rets = [self.model_rpcs[tp_rank].remove_batch(batch.batch_id) for tp_rank in range(self.world_size)]
        await asyncio.gather(*rets)
        return

    @nvtx_decorator_async("_handle_finish_req", "green")
    async def _handle_finish_req(self, batch: Batch, has_new_finished_req, minibatch=False):
        if has_new_finished_req:
            # batch.filter_finished()
            exceed_prediction_len_req = batch.filter_finished()
            if self.input_params.scheduler=="ILP" and self.enable_recovery and len(exceed_prediction_len_req) > 0:
                await self._recovery_req_to_wating_list(exceed_prediction_len_req, batch.batch_id)

            # unmerge adapter from base model
            if self.input_params.scheduler == "peft" and batch.is_clear():
                ret = []
                for tp_rank in range(self.world_size):
                    ret.append(self.model_rpcs[tp_rank].unmerge_adapter())
                await asyncio.gather(*ret)

            if not minibatch:
                ret = []
                for tp_rank in range(self.world_size):
                    ret.append(self.model_rpcs[tp_rank].offload_adapters(batch.adapter_dirs))
                await asyncio.gather(*ret)

            if batch.is_clear():
                await self._remove_batch(batch)
            else:
                await self._filter_batch(batch)

            if self.input_params.scheduler=="ILP" and self.enable_recovery and len(exceed_prediction_len_req) > 0:
                for req in exceed_prediction_len_req:
                    req.has_generate_finished = False
                    req.aborted = False
            self.is_offload_request = True
        return

    async def _recovery_req_to_wating_list(self, exceed_prediction_len_req: List[Req], batch_id):
        for req in exceed_prediction_len_req:
            req.reset_recovery_state(self.predictor)
            # TODO: auto select recovery strategy. 1: recomputation, 2: load kv cache from cpu to gpu
            if len(req.prompt_ids) < 723:
                req.recovery_strategy = 1
            else:
                req.recovery_strategy = 2
            req.recovery_strategy = 1
            # print("after reset_recovery_state, ", req)
            self.req_queue.waiting_req_list.append(req)

            if req.recovery_strategy == 1:
                # recomputation
                print("adding recompute request to waiting list")
                # print("before adding to waiting_req_list, len(waiting_req_list) = ", len(self.req_queue.waiting_req_list))
                # print("after adding to waiting_req_list, len(waiting_req_list) = ", len(self.req_queue.waiting_req_list))

            elif req.recovery_strategy == 2:
                # TODO: load kv cache from cpu to gpu, need to save kv cache to cpu
                # 现在只有单卡运行
                # mem_manager = self.model_rpcs[0].model.model.mem_manager
                # infer_batch = self.model_rpcs[0].model.cache[batch_id]
                # mem_manager.offload_req_to_cpu(req, infer_batch)

                infer_batch = self.model_rpcs[0].model.cache[batch_id]
                self._offload_kv_cache_to_cpu(req, infer_batch, token_num=len(req.prompt_ids))
    
    # @calculate_time_async(show=True, min_cost_ms=0.0)
    async def _recovery_by_prefill(self, prefill_batch: Batch, **kwargs):
        self.stats_tool.count_prompt_tokens(prefill_batch)
        ret = []
        for tp_rank in range(self.world_size):
            ret.append(self.model_rpcs[tp_rank].load_adapters(prefill_batch.adapter_dirs))
        await asyncio.gather(*ret)
        await self._prefill_batch(prefill_batch, minibatch=True)
        if not prefill_batch.is_clear():
            await self._merge_batch(self.running_batch, prefill_batch)
            self.running_batch.merge(prefill_batch)
        self.has_wait_tokens = 0

    # @calculate_time_async(show=True, min_cost_ms=0.0)
    async def _load_kv_cache_from_cpu(self, cpu_load_batch: Batch, **kwargs):
        mem_manager = self.model_rpcs[0].model.model.mem_manager
        infer_batch = self.model_rpcs[0].model.cache.pop(self.running_batch.batch_id)
        # load kv cache
        for req in cpu_load_batch.reqs:
            new_infer_batch = mem_manager.load_req_from_cpu(req, infer_batch, self.model_rpcs[0].model.model.vocab_size)
        print("========> finish loading kv cache")
        # merge running_batch
        self.model_rpcs[0].model.cache[new_infer_batch.batch_id] = new_infer_batch
        self.running_batch.merge(cpu_load_batch)
        print("========> finish merging cpu_load_batch into running_batch")
        # load adapters
        ret = []
        for tp_rank in range(self.world_size):
            ret.append(self.model_rpcs[tp_rank].load_adapters(self.running_batch.adapter_dirs))
        await asyncio.gather(*ret)

    # @calculate_time(show=True, min_cost_ms=0.0)
    def _offload_kv_cache_to_cpu(self, req, infer_batch, **kwargs):
        mem_manager = infer_batch.mem_manager
        mem_manager.offload_req_to_cpu(req, infer_batch)
        pass

    @nvtx_decorator_async("_filter_running_batch", "green")
    async def _filter_runing_batch(self):
        if self.running_batch is not None and self.running_batch.is_clear():
            # offload model and adapters
            ret = []
            for tp_rank in range(self.world_size):
                ret.append(self.model_rpcs[tp_rank].offload_adapters())
            await asyncio.gather(*ret)

            self.running_batch = None
            return
    
    def _add_token_id_to_req(self, batch: Batch, req_ans):
        for req_id, (new_token_id, new_gen_metadata) in req_ans.items():
            req = batch.id_to_reqs[req_id]
            req.output_ids.append(new_token_id)
            req.output_metadata_list.append(new_gen_metadata)
        return
        
    def _send_to_detokenization_proc(self, batch: Batch, req_ans):
        batch_out = BatchTokenIdOut()
        for req_id, (new_token_id, new_gen_metadata) in req_ans.items():
            req = batch.id_to_reqs[req_id]
            batch_out.reqs_infs.append((req_id, new_token_id, new_gen_metadata, req.has_generate_finished, req.aborted))
    
        self.send_to_detokenization.send_pyobj(batch_out)
        return

    async def loop_for_netio_req(self):
        while True:
            # print(self.running_batch)
            recv_req = await self.recv_from_httpserver.recv_pyobj()
            if isinstance(recv_req, tuple) and len(recv_req) == 4:
                adapter_dir, prompt_ids, sampling_params, request_id = recv_req
                self.add_req(adapter_dir, prompt_ids, sampling_params, request_id)
            elif isinstance(recv_req, AbortReq):
                abort_req = recv_req
                request_id = abort_req.req_id
                await self.abort(request_id)
                self.send_to_detokenization.send_pyobj(abort_req)
            else:
                assert False, f"Error Req Inf {recv_req}"

    def clean_up(self):
        for model_rpc in self.model_rpcs:
            model_rpc.rpc_server_process.kill()
        for model_rpc in self.model_rpcs:
            model_rpc.rpc_server_process.join()
        return


def start_router_process(args, router_port, detokenization_port, model_rpc_ports, mode, pipe_writer):
    input_params = InputParams(max_req_total_len=args.max_req_total_len,
                               # kv cache manager parameters
                               max_total_token_num=args.max_total_token_num,
                               pool_size_lora=args.pool_size_lora,
                               batch_max_tokens=args.batch_max_tokens,
                               running_max_req_size=args.running_max_req_size,
                               # heuristic
                               swap=args.swap,
                               prefetch=args.prefetch,
                               prefetch_size=args.prefetch_size,
                               scheduler=args.scheduler,
                               profile=args.profile,
                               batch_num_adapters=args.batch_num_adapters,
                               enable_abort=args.enable_abort,
                               # mem_ratio=args.mem_ratio,
                               dummy=args.dummy,
                               no_lora_swap=args.no_lora_swap,
                               no_lora_compute=args.no_lora_compute,
                               no_kernel=args.no_kernel,
                               no_mem_pool=args.no_mem_pool,
                               dataset=args.dataset,
                               predictor_path=args.predictor_path,
                               bucket_max_output_length=args.bucket_max_output_length,
                               bucket_num=args.bucket_num,
                               bmm=args.bmm,
                              )

    try:
        print()
        router = RouterManager(
            args.model_dir,
            args.lora_dirs,
            load_way="HF",
            world_size=args.tp,
            eos_id=args.eos_id,
            router_port=router_port,
            detokenization_port=detokenization_port,
            model_rpc_ports=model_rpc_ports,
            input_params=input_params,
            mode=mode,
            log_stats = not args.disable_log_stats,
            log_stats_interval = args.log_stats_interval,
        )
    
        asyncio.run(router.wait_to_model_ready())
        if input_params.profile:
            asyncio.run(router.profile_prefill())
        if input_params.scheduler == "pets" and input_params.profile:
            router.req_queue.alpha = router.alpha_model
            router.req_queue.beta = router.beta_model
        elif input_params.scheduler == "pets":
            # loading from file
            cache_dir = os.path.expanduser("~/.cache/slora")
            router.req_queue.alpha = AlphaModel.from_file(cache_dir+"/profile_results.pkl")
            router.req_queue.beta = BetaModel.from_file(cache_dir+"/profile_results.pkl")
    
    except Exception as e:
        import traceback
        err_str = '\n'.join(traceback.format_exception(e))
        pipe_writer.send(err_str)
        router.clean_up()
        raise

    pipe_writer.send('init ok')
    
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.create_task(router.loop_for_fwd())
    loop.run_until_complete(router.loop_for_netio_req())
    return
