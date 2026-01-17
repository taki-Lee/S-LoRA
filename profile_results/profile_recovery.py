import numpy as np
import os
import json
import matplotlib.pyplot as plt # type: ignore
import pandas as pd
from pandas import DataFrame

def profile(path):
    swap_in = []
    swap_out = []
    prefill = []
    with open(path, 'r') as f:
        lines = f.readlines()
    for line in lines:
        if line.startswith("Function"):
            tmp = line.split(' ')
            func_name = tmp[1]
            time = float(tmp[3])
            token_num = int(tmp[-1].split('=')[-1][:-1])
            print(func_name, token_num, time)
            if func_name == "_recovery_by_prefill":
                prefill.append((token_num, time))
            if func_name == "_load_kv_cache_from_cpu":
                swap_in.append((token_num, time)) 
            if func_name == "_offload_kv_cache_to_cpu":
                swap_out.append((token_num, time))
    return swap_in, swap_out, prefill

def draw_raw_data(save_dir, swap_in, swap_out, prefill):
    swap = []
    swap_in.sort(key = lambda x: x[0])
    swap_out.sort(key = lambda x: x[0])
    prefill.sort(key = lambda x: x[0])
    print(len(swap_in))
    print(len(swap_out))
    i = 0
    j = 0
    while (i < len(swap_in) and j < len(swap_out)):
        while(i < len(swap_in) and swap_in[i][0] < swap_out[j][0]):
            i+=1
        # print(i, j)
        # swap_out[31][0]
        while(j < len(swap_out) and swap_in[i][0] > swap_out[j][0]):
            print(swap_out[j])
            j+=1
            print(j)

        # print(swap_in[i], swap_out[i])
        if i >= len(swap_in) or j >= len(swap_out):
            break
        swap.append((swap_in[i][0], swap_in[i][1] + swap_out[i][1]))
        
        i+=1
        j+=1
    print("len(swap)", len(swap))
    marker = 'o'
    line_style = '--'
    plt.figure()

    # swap_in
    x = [i[0] for i in swap_in]
    y = [i[1] for i in swap_in]
    color = 'sandybrown'
    plt.plot(x, y, linestyle=line_style, color=color, label='swap_in', marker=marker)
    # swap_out
    x = [i[0] for i in swap_out]
    y = [i[1] for i in swap_out]
    color = 'darkgoldenrod'
    plt.plot(x, y, linestyle=line_style, color=color, label='swap_out', marker=marker)
    # prefill
    x = [i[0] for i in prefill]
    y = [i[1] for i in prefill]
    color = 'darkgreen'
    plt.plot(x, y, linestyle=line_style, color=color, label='prefill', marker=marker)
    # swap
    x = [i[0] for i in swap]
    y = [i[1] for i in swap]
    color = 'cornflowerblue'
    plt.plot(x, y, linestyle=line_style, color=color, label='swap', marker=marker)
    plt.legend()
    plt.savefig(os.path.join(save_dir, 'recovery_times.png'))

    return swap_in, swap_out, prefill, swap
    
def fit_data(save_dir, swap_in, swap_out, prefill, swap):
    
    # marker = 'o'
    line_style = '--'
    plt.figure()
    # swap
    x = [i[0] for i in swap]
    y = [i[1] for i in swap]

    # swap_in
    x = [i[0] for i in swap_in]
    y = [i[1] for i in swap_in]
    color = 'sandybrown'
    fits1 = np.polyfit(x, y, 1)
    print("swap_in params, ", fits1)
    p1 = np.polynomial.Polynomial(coef=np.flip(fits1))
    x = range(1, 1024)
    y = [p1(x_i) for x_i in x]
    plt.plot(x, y, linestyle=line_style, color=color, label='swap_in', )

    # swap_out
    x = [i[0] for i in swap_out]
    y = [i[1] for i in swap_out]
    color = 'darkgoldenrod'
    fits2 = np.polyfit(x, y, 1)
    print("swap_out params, ", fits2)
    p2 = np.polynomial.Polynomial(coef=np.flip(fits2))
    x = range(1, 1024, )
    y = [p2(x_i) for x_i in x]
    plt.plot(x, y, linestyle=line_style, color=color, label='swap_out', )

    # prefill
    x = [i[0] for i in prefill]
    y = [i[1] for i in prefill]
    color = 'darkgreen'
    fits3 = np.polyfit(x, y, 1)
    print("prefill params, ", fits3)
    p3 = np.polynomial.Polynomial(coef=np.flip(fits3))
    x = range(1, 1024)
    y = [p3(x_i) for x_i in x]
    plt.plot(x, y, linestyle='-', color=color, label='prefill', )

    # swap
    x = [i[0] for i in swap]
    y = [i[1] for i in swap]
    color = 'cornflowerblue'
    fits4 = np.polyfit(x, y, 1)
    print("swap params, ", fits4)
    p4 = np.polynomial.Polynomial(coef=np.flip(fits4))
    x = range(1, 1024)
    # y = [p4(x_i) for x_i in x]
    y = [p1(x_i) + p2(x_i) for x_i in x]
    plt.plot(x, y, linestyle='-', color=color, label='swap', )
    plt.legend()
    # plt.savefig('./figures/polyfit.png')
    plt.savefig(os.path.join(save_dir, 'polyfit.png'))

    # get root
    sub_fits = fits1 + fits2 - fits3
    sub_p = np.polynomial.Polynomial(coef = np.flip(sub_fits))
    roots = np.roots(sub_fits)
    print("corss point", roots)

def save_to_excel(save_dir, swap_in, swap_out, prefill, swap):
    def _save(save_dir, datas, name):
        writer = pd.ExcelWriter(os.path.join(save_dir, f"{name}.xlsx"))
        token_nums = [e[0] for e in datas]
        times = [e[1] for e in datas]
        df = DataFrame(
            {
                "token_nums": token_nums,
                name: times,
            }
        )
        df.to_excel(writer, sheet_name=name, index=False)
        # writer._save()
        writer.close()

    _save(save_dir, swap_in, "swap_in")
    _save(save_dir, swap_out, "swap_out")
    _save(save_dir, prefill, "prefill")
    # 获取默认的工作表


    pass
def main():
    swap_in = []
    swap_out = []
    prefill = []

    # server_log_paths = [
    #     "/home/hadoop-hdp/codes/S-LoRA/profile_results/datas/server_recovery_times.log",
    #     '/home/hadoop-hdp/codes/S-LoRA/profile_results/datas/server_recovery_times_1.log',
    # ]

    # server_dir = "/home/hadoop-hdp/codes/S-LoRA/profile_results/datas/recovery_1"
    # server_dir = '/home/hadoop-hdp/codes/S-LoRA/profile_results/datas/recovery_2'
    # server_dir = '/home/hadoop-hdp/codes/S-LoRA/profile_results/datas/recovery_3'
    server_dir = '/home/hadoop-hdp/codes/S-LoRA/benchmarks/logs/test_recovery_overhead'
    log_names = os.listdir(server_dir)
    server_log_paths = [
        os.path.join(server_dir, name) for name in log_names if name.endswith(".log")
    ]
    for path in server_log_paths:
        s_i, s_o, pre = profile(path)
        swap_in.extend(s_i)
        swap_out.extend(s_o)
        prefill.extend(pre)
    
    with open('./datas/recovery_times.json', 'w') as f:
        json.dump({
            "swap_in": swap_in,
            "swap_out": swap_out,
            "prefill": prefill,
        }, f)

    swap_in, swap_out, prefill, swap = draw_raw_data(server_dir, swap_in, swap_out, prefill)
    fit_data(server_dir, swap_in, swap_out, prefill, swap)
    save_to_excel(server_dir, swap_in, swap_out, prefill, swap)

    pass

main()