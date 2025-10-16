#!/bin/bash
#SBATCH --job-name=moe_test
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4        # 4 GPUs per node
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --time=00:10:00
#SBATCH --output=moe_%j.out

# 设置 MASTER_ADDR（Slurm 会自动设置，但显式指定更安全）
export MASTER_ADDR=$(scontrol show hostname $SLURM_JOB_NODELIST | head -n1)
export MASTER_PORT=12345

# 激活你的 conda 环境（如果有）
# source ~/.bashrc
# conda activate your_env

# 使用 srun 启动（自动设置 SLURM_PROCID, SLURM_LOCALID 等）
srun python test.py