#!/bin/bash

CUDA_VISIBLE_DEVICES='0'
export CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES

settings=( 
    'max_rank_16-1' 'max_rank_16-2' 
    'max_rank_32-1' 'max_rank_32-2' 'max_rank_32-3' 
    'max_rank_64-1' 'max_rank_64-2' 'max_rank_64-3' 'max_rank_64-4' 
    'max_rank_128-1' 'max_rank_128-2' 'max_rank_128-3' 'max_rank_128-4' 'max_rank_128-5' 
    )

# settings=( 
#     'max_rank_64-1' 
#     )

for s in "${settings[@]}"; do
    setting=$s
    max_lora_rank="${s#*rank_}"
    max_lora_rank="${max_lora_rank%%-*}"     
    echo "$s"
    echo "max_lora_rank=$max_lora_rank"
    nsys profile -t cuda,nvtx --gpu-metrics-devices=$CUDA_VISIBLE_DEVICES -f true -o nsys_results/setting_slora_$setting \
        python multi_lora_inference.py --max_lora_rank $max_lora_rank --setting $setting
    nsys stats --force-export true nsys_results/setting_slora_$setting.nsys-rep
    nsys stats --report cuda_gpu_kern_sum:base --format csv   nsys_results/setting_slora_$setting.sqlite > nsys_results/$setting.csv
done



# max_lora_rank=64
# setting='max_rank_64-1'
# nsys profile -t cuda,nvtx --gpu-metrics-devices=$CUDA_VISIBLE_DEVICES -f true -o nsys_results/setting_$setting \
#     python test_lora_inference.py --max_lora_rank $max_lora_rank --setting $setting
# nsys stats --force-export true nsys_results/setting_$setting.nsys-rep
# nsys stats --report cuda_gpu_kern_sum:base --format csv   nsys_results/setting_$setting.sqlite > nsys_results/$setting.csv

# max_lora_rank=64
# setting='max_rank_64-2'
# nsys profile -t cuda,nvtx --gpu-metrics-devices=$CUDA_VISIBLE_DEVICES -f true -o nsys_results/setting_$setting \
#     python test_lora_inference.py --max_lora_rank $max_lora_rank --setting $setting
# nsys stats --force-export true nsys_results/setting_$setting.nsys-rep
# nsys stats --report cuda_gpu_kern_sum:base --format csv   nsys_results/setting_$setting.sqlite > nsys_results/$setting.csv

# max_lora_rank=64
# setting='max_rank_64-3'
# nsys profile -t cuda,nvtx --gpu-metrics-devices=$CUDA_VISIBLE_DEVICES -f true -o nsys_results/setting_$setting \
#     python test_lora_inference.py --max_lora_rank $max_lora_rank --setting $setting
# nsys stats --force-export true nsys_results/setting_$setting.nsys-rep
# nsys stats --report cuda_gpu_kern_sum:base --format csv   nsys_results/setting_$setting.sqlite > nsys_results/$setting.csv


# max_lora_rank=64
# setting='max_rank_64-4'
# nsys profile -t cuda,nvtx --gpu-metrics-devices=$CUDA_VISIBLE_DEVICES -f true -o nsys_results/setting_$setting \
#     python test_lora_inference.py --max_lora_rank $max_lora_rank --setting $setting
# nsys stats --force-export true nsys_results/setting_$setting.nsys-rep
# nsys stats --report cuda_gpu_kern_sum:base --format csv   nsys_results/setting_$setting.sqlite > nsys_results/$setting.csv