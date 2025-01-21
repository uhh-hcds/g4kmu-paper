#!/bin/bash
echo "wait ..."
srun --nodelist=markov --gres=gpu:2 --cpus-per-task=10 --pty run_slurm.sh