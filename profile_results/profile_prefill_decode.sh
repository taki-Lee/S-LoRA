#! /bin/bash

# configs
CUDA_VISIBLE_DEVICES="0,1"
nsys_file_name="profile_prefill_decode"

# taskset -c 0-31  

cmd="nsys profile -t cuda,nvtx -s none --show-output=true --gpu-metrics-device=$CUDA_VISIBLE_DEVICES --force-overwrite true \
    -o ${nsys_file_name}  python test_prefill_decode.py"

# cmd="nsys profile  -s none --show-output=true  --force-overwrite true \
    # -o ${nsys_file_name}  python test_prefill_decode.py"

# cmd="python test_prefill_decode.py"

$cmd &> ./profile_prefill_decode.log