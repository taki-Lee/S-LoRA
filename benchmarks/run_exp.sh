#! /bin/bash

suite="a100-req-rate"
# suite="a100-motivation"
# suite="a100-overhead"
# suite="a100-num-adapter"
# suite='a100-max-new-token'

# logs_dir="logs/recovery_alpaca"
# logs_dir="logs/req_rate"
# logs_dir="logs/overhead"
# logs_dir="logs/ablation"

# logs_dir="logs/req_rate/alpaca-7b"
# logs_dir='logs/max_output_token/alpaca-7b'
logs_dir='logs/test_lmsys'

# dataset="alpaca-7b"
# dataset="alpaca-13b"
dataset="lmsys-chat-7b"
# dataset="lmsys-chat-13b"

model_setting="debug" 
# model_setting="debug-13b"

python run_exp.py --my-exp \
    --suite ${suite} \
    --model-setting ${model_setting} \
    --mode real \
    --set-max-new-token \
    --dataset ${dataset} \
    &> ${logs_dir}/real_run_${suite}.log