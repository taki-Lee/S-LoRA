import os
import json

def function_time_cost(func_name, log_path):
    with open(log_path, 'r') as f:
        lines = f.readlines()
    
    times = []
    for line in lines:
        if line.startswith(f'Function {func_name}'):
            tmp = line.split(' ')
            if tmp[1] == func_name:
                time = float(tmp[3])
                times.append(time)
    avg_time = sum(times) / len(times)
    total_time = sum(times)
    print(f'{func_name} avg time: {avg_time}, total time: {total_time}')
    # return sum(times) / len(times)
# function_time_cost('generate_new_batch', '/workspace/S-LoRA/benchmarks/logs/test/real_server_ILP_predictor_recovery.log')
# function_time_cost('generate_new_batch', '/workspace/S-LoRA/benchmarks/logs/test/real_server_Mess_predictor_recovery.log')

def queue_time_cost(log_path):
    def parse_req_info(line):
        # req_id 118 prompt_len 116 output_len 39 request_latency 0.78 s, first_token_latency 0.07 s
        req_info = {}
        tmp = line.strip().split(' ')
        req_info['req_id'] = int(tmp[1])
        req_info['prompt_len'] = int(tmp[3])
        req_info['output_len'] = int(tmp[5])
        req_info['request_latency'] = float(tmp[7])
        req_info['first_token_latency'] = float(tmp[10])
        return req_info
    
    with open(log_path, 'r') as f:
        lines = f.readlines()
    
    queue_time_costs = []
    total_latencies = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith('parse into reqs:'):
            j = i
            queue_time_cost = 0
            total_latency = 0
            while not lines[j].startswith('Total time:'):
                if lines[j].startswith('req_id'):
                    req_info = parse_req_info(lines[j])
                    queue_time_cost += req_info['first_token_latency']
                    total_latency += req_info['request_latency']
                j+=1
            print(f'queue time cost: {queue_time_cost}, total latency: {total_latency}')
            queue_time_costs.append(queue_time_cost)
            total_latencies.append(total_latency)
            i = j
        i+=1
    
    # 绘制queue time cost堆叠柱状图

    import matplotlib.pyplot as plt
    import numpy as np

    req_rates = [4, 8, 12, 16, 20, 22, 24]

    # --- 画 100% 堆叠柱状图 ---
    x = np.arange(len(req_rates))
    width = 0.7

    queue_ratio = np.array(queue_time_costs) / np.array(total_latencies)
    other_ratio = np.ones(len(req_rates)) - queue_ratio

    plt.figure(figsize=(12, 6))
    plt.bar(x, queue_ratio * 100, width=width, label="Queue")
    plt.bar(x, other_ratio * 100, width=width, bottom=queue_ratio * 100, label="Non-Queue")

    plt.xticks(x, req_rates)
    plt.xlabel("Request rate (req/s)")
    plt.ylabel("Time breakdown (%)")
    plt.title("Queue time ratio under different request rates")
    plt.ylim(0, 100)
    plt.legend()
    plt.tight_layout()
    plt.savefig('figures/queue_time_ratio.pdf')


queue_time_cost('/workspace/S-LoRA/benchmarks/logs-old/req_rate/alpaca-7b/real_run_FCFS.log')