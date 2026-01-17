import os
import matplotlib.pyplot as plt
import numpy as np

from slora.models.llama.triton_kernel import rotary_emb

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

def draw_lora_compute_results():
    results={
        'max_lora_rank=16':[
            ('[16,8,8,8]', 27.488293),
            ('[16,16,16,16]', 27.68118),
        ],
        
        'max_lora_rank=32':[
            ('[32,8,8,8]', 31.199176),
            ('[32,16,16,16]', 32.579841),
            ('[32,32,32,32]', 33.180756),
        ],
        
        'max_lora_rank=64':[
            ('[64,8,8,8]', 38.68983),
            ('[64,16,16,16]', 40.026562),
            ('[64,32,32,32]', 43.025217),
            ('[64,64,64,64]', 46.376402),
        ],
        
        'max_lora_rank=128':[
            ('[128,8,8,8]', 54.661923),
            ('[128,16,16,16]', 55.297232),
            ('[128,32,32,32]', 58.047274),
            ('[128,64,64,64]', 63.902143),
            ('[128,128,128,128]', 73.355406),
        ],
    }
    
    for name, data in results.items():
        # x = range(len(data))
        x = [np.average([int(rank_str) for rank_str in setting[1:-1].split(',')])
                for setting, _ in data]
        # x_ticks = [d[0] for d in data]
        y = [d[1] for d in data]
        
        plt.figure(figsize=(12, 6))
        plt.plot(x, y, marker="o")
        plt.xlabel("different lora rank settings.")
        plt.ylabel("Adapter compute latency")
        # plt.ylim(0,500)
        # plt.xticks(x, x_ticks, rotation=20)
        plt.savefig(f"figures/{name}.pdf")
        plt.close()
    
    x = []
    y = []
    cache_list = []
    for name, data in results.items():
        for setting, time in data:
            tmp_x = np.average([int(rank_str) for rank_str in setting[1:-1].split(',')])
            tmp_y = time
            x.append(
                np.average([int(rank_str) for rank_str in setting[1:-1].split(',')])
            )
            y.append(
                time
            )
            cache_list.append([tmp_x, tmp_y])
    
    cache_list.sort(key=lambda x: x[0])
    print(cache_list)
    x = [d[0] for d in cache_list]
    y = [d[1] for d in cache_list]
    
    plt.figure()
    plt.plot(x, y, marker="o")
    plt.xlabel("different lora rank settings.")
    plt.ylabel("Adapter compute latency")
    plt.xticks(x, x, rotation=90)
    # plt.ylim(0,500)
    plt.savefig(f"figures/global.pdf")
    plt.close()
    
if __name__ == '__main__':
    draw_lora_compute_results()