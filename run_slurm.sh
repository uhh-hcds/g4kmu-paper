#!/bin/bash
echo "ready ... go"
source .venv/bin/activate
# export 'PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512'
# export 'CUDA_VISIBLE_DEVICES=0'
python start_vllm_server_as_process.py &
# wait for server to start
sleep 50
python src/g4k/evaluation/qa_evaluation.py
echo "done"