import uvloop
import asyncio
asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
import os
import json
import pickle
import time
import torch
import zmq
import zmq.asyncio
import uuid
import argparse

import torch
import transformers

from slora.server.input_params import InputParams
from slora.server.router.manager import start_router_process, RouterManager
from slora.models.peft.lora_adapter import get_lora_config
from slora.server.router.profiler import AlphaModel, BetaModel
from slora.server.router.pets_req_queue import PETSReqQueue
from slora.server.router.peft_req_queue import PEFTReqQueue
from slora.server.router.cluster_req_queue import ClusterReqQueue
from slora.server.router.abort_req_queue import AbortReqQueue
from slora.server.router.ILP_req_queue import ILPReqQueue
from slora.server.router.predictor import Predictor
from slora.server.io_struct import Batch, Req
from slora.server.sampling_params import SamplingParams


from slora.utils.net_utils import alloc_can_use_network_port

LORA_RANKS=[8,16,32,64,128]
RANK2PATH={
    8:"/workspace/LLM-models/LLaMA-2-7b/Adapters/lora_dummy/llama-2-dummy-lora-r8/",
    16:"/workspace/LLM-models/LLaMA-2-7b/Adapters/lora_dummy/llama-2-dummy-lora-r16/",
    32:"/workspace/LLM-models/LLaMA-2-7b/Adapters/lora_dummy/llama-2-dummy-lora-r32/",
    64:"/workspace/LLM-models/LLaMA-2-7b/Adapters/lora_dummy/llama-2-dummy-lora-r64/",
    128:"/workspace/LLM-models/LLaMA-2-7b/Adapters/lora_dummy/llama-2-dummy-lora-r128/",
}

LORA_SETTINGS={
    "max_rank_16-1": [16,8,8,8],
    "max_rank_16-2": [16,16,16,16],
    
    "max_rank_32-1": [32,8,8,8],
    "max_rank_32-2": [32,16,16,16],
    "max_rank_32-3": [32,32,32,32],
    
    "max_rank_64-1": [64,8,8,8],
    "max_rank_64-2": [64,16,16,16],
    "max_rank_64-3": [64,32,32,32],
    "max_rank_64-4": [64,64,64,64],

    "max_rank_128-1": [128,8,8,8],
    "max_rank_128-2": [128,16,16,16],
    "max_rank_128-3": [128,32,32,32],
    "max_rank_128-4": [128,64,64,64],
    "max_rank_128-5": [128,128,128,128],
}


def init(args):
    args.model_dir = '/workspace/LLM-models/LLaMA-2-7b/Llama-2-7b-hf'
    
    args.lora_dirs = [
        '/workspace/LLM-models/LLaMA-2-7b/Adapters/lora_dummy/llama-2-dummy-lora-r8/',
        '/workspace/LLM-models/LLaMA-2-7b/Adapters/lora_dummy/llama-2-dummy-lora-r16/',
        '/workspace/LLM-models/LLaMA-2-7b/Adapters/lora_dummy/llama-2-dummy-lora-r32/',
        '/workspace/LLM-models/LLaMA-2-7b/Adapters/lora_dummy/llama-2-dummy-lora-r64/',
        '/workspace/LLM-models/LLaMA-2-7b/Adapters/lora_dummy/llama-2-dummy-lora-r128/',
    ]
    # args.bmm = True
    # args.dummy = True
    args.swap = True
    args.batch_num_adapters = 8
    
    if args.batch_max_tokens is None:
        batch_max_tokens = int(1 / 6 * args.max_total_token_num)
        batch_max_tokens = max(batch_max_tokens, args.max_req_total_len)
        args.batch_max_tokens = batch_max_tokens
    else:
        assert (
            args.batch_max_tokens >= args.max_req_total_len
        ), "batch_max_tokens must >= max_req_total_len"

def create_waiting_list(args, lora_setting) -> Batch:
    
    lora_ranks = LORA_SETTINGS[lora_setting]
    
    lora_adapter_dirs = [
        RANK2PATH[r] for r in lora_ranks
    ]
    max_new_tokens = 128
    
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_dir)
    # sample_str = "[user] Write a SQL query to answer the question based on the table schema.\n\n context: CREATE TABLE table_name_74 (icao VARCHAR, airport VARCHAR)\n\n question: Name the ICAO for lilongwe international airport [/user] [assistant]"
    sample_str = "Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.\n\n### Instruction:\nDetermine which statement is true.\n\n### Input:\nAmerica is the third largest country in the world\nAustralia is the second largest country in the world\n\n### Response:"
    prompt_ids = tokenizer(sample_str)
    
    sampling_params = SamplingParams(
        do_sample=False,
        ignore_eos=True,
        output_len=max_new_tokens,
        max_new_tokens=max_new_tokens,
        stop_sequences=[],
    )
    
    
    requests = []
    
    for i, adapter_dir in enumerate(lora_adapter_dirs):
        requests.append(
            Req(
                adapter_dir = adapter_dir,
                request_id = i,
                # prompt_ids = prompt_ids,
                prompt_ids = prompt_ids['input_ids'],
                sample_params = sampling_params,
                predict_output_len=max_new_tokens,
            )
        )
    print(requests)
    
    return requests
    # can_run_list = []
    # new_batch = Batch(uuid.uuid4().hex, requests)
    
    # return new_batch

def main(args):
    
    init(args)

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

    can_use_ports = alloc_can_use_network_port(
        num=3 + args.tp, used_nccl_port=args.nccl_port
    )
    router_port, detokenization_port, httpserver_port = can_use_ports[0:3]
    model_rpc_ports = can_use_ports[3:]
    mode = []
    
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
    # print(args.model_dir)
    # print(args.lora_dirs)
    # exit()
    try:
        # waiting loading
 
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
        print(err_str)
        router.clean_up()
        raise
    
    # create running batch
    waiting_list = create_waiting_list(args, args.setting)
    router.req_queue.waiting_req_list = waiting_list
    # router.running_batch = running_batch
    # forward
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.create_task(router.loop_for_fwd())
    loop.run_until_complete(router.loop_for_netio_req())
    
    return 

def get_parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--max_lora_rank', type=int, default=64)
    parser.add_argument('--setting', type=str,default='max_rank_64-1')
    

    ##########
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)

    parser.add_argument("--model_dir", type=str, default=None,
                        help="the model weight dir path, the app will load config, weights and tokenizer from this dir")
    parser.add_argument("--tokenizer_mode", type=str, default="slow",
                        help="""tokenizer load mode, can be slow or auto, slow mode load fast but run slow, slow mode is good for debug and test, 
                        when you want to get best performance, try auto mode""")
    parser.add_argument("--max_total_token_num", type=int, default=6000,
                        help="the total token nums the gpu and model can support, equals = max_batch * (input_len + output_len)")
    parser.add_argument("--batch_max_tokens", type=int, default=None,
                        help="max tokens num for new cat batch, it control prefill batch size to Preventing OOM") # new cat batch max_token_size
    parser.add_argument("--eos_id", type=int, default=0,
                        help="eos stop token id")
    parser.add_argument("--running_max_req_size", type=int, default=1000,
                        help="the max size for forward requests in the same time")
    parser.add_argument("--tp", type=int, default=1,
                        help="model tp parral size, the default is 1")
    parser.add_argument("--max_req_input_len", type=int, default=2048,
                        help="the max value for req input tokens num")
    parser.add_argument("--max_req_total_len", type=int, default=2048 + 1024,
                        help="the max value for req_input_len + req_output_len")
    parser.add_argument("--nccl_port", type=int, default=28765,
                        help="the nccl_port to build a distributed environment for PyTorch")
    parser.add_argument("--mode", type=str, default=[], nargs='+',
                        help="Model mode: [int8kv] [int8weight | int4weight]")
    parser.add_argument("--trust_remote_code", action='store_true',
                        help="Whether or not to allow for custom models defined on the Hub in their own modeling files.")
    parser.add_argument("--disable_log_stats", action='store_true',
                        help="disable logging throughput stats.")
    parser.add_argument("--log_stats_interval", type=int, default=10,
                        help="log stats interval in second.")

    ''' slora arguments '''
    parser.add_argument("--lora-dirs", type=str, default=[], action="append",
                        help="the adapter weight dirs associate with base model dir")
    parser.add_argument("--dummy", action="store_true")
    parser.add_argument("--swap", action="store_true")
    parser.add_argument("--pool-size-lora", type=int, default=0)
    parser.add_argument("--prefetch", action="store_true")
    parser.add_argument("--prefetch-size", type=int, default=0)
    parser.add_argument("--scheduler", type=str, default="slora")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--batch-num-adapters", type=int, default=None)
    parser.add_argument("--enable-abort", action="store_true")
    
    # debug parameters
    # do not use, does not rule out the swap over MemAllocator
    parser.add_argument("--no-lora-swap", action="store_true")
    parser.add_argument("--no-lora-compute", action="store_true")
    parser.add_argument("--no-kernel", action="store_true")
    parser.add_argument("--no-mem-pool", action="store_true")
    parser.add_argument("--bmm", action="store_true")
    parser.add_argument("--dataset", type=str, default="alpaca")
    parser.add_argument("--predictor_path", type=str, default="/workspace/distill-bert/train_predictor/lslee/lmsys-chat-1m-alpaca/alpaca-20-20240506-154347-step1/checkpoint-5200")
    parser.add_argument("--bucket_max_output_length", type=int, default=500)
    parser.add_argument("--bucket_num", type=int, default=10)
    
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    args = get_parser_args()
    
    main(args)
