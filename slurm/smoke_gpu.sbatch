#!/bin/bash
# Quick check that training and distillation run on Ruche's GPUs before the long jobs.
# Reads the dataset straight from GPFS (no packing needed). Submit from the repo root:
#   sbatch slurm/smoke_gpu.sbatch
#
#SBATCH --job-name=ns-smoke         # name shown by `squeue -u $USER`; also used in the log file name (%x)
#SBATCH --partition=gpu_test        # same V100 nodes as `gpu`, max 1 h and 1 job per user, usually starts fast
#SBATCH --gres=gpu:1                # one GPU
#SBATCH --nodes=1                   # one machine
#SBATCH --ntasks=1                  # one process
#SBATCH --cpus-per-task=10          # Ruche reserves 10 cores per V100; used as data-loader workers
#SBATCH --mem=32G                   # RAM for the job
#SBATCH --time=00:30:00             # wall-clock limit
#SBATCH --output=logs/%x-%j.out     # stdout+stderr file: %x = job name, %j = job id

set -euo pipefail
module purge
cd "$SLURM_SUBMIT_DIR"
DATA=data/processed/dv320
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
.venv/bin/python -c "import torch; print('torch', torch.__version__, 'cuda ok:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

echo "== Ultralytics training: 1 epoch on 5% of the training set"
.venv/bin/yolo obb train data="$DATA/rgb.yaml" model=weights/yolo11n-obb.pt imgsz=320 epochs=1 batch=64 \
    fraction=0.05 device=0 workers="$SLURM_CPUS_PER_TASK" project="$PWD/runs/smoke" name=cuda_train exist_ok=True plots=False

echo "== distillation loop: 1 epoch on the KD subset, YOLO11s-OBB (DOTA) as a stand-in teacher"
.venv/bin/nightsight kd --data-root "$DATA" --subset "$DATA/kd_subset_rgb.txt" --student weights/yolo11n-obb.pt \
    --teacher weights/yolo11s-obb.pt --epochs 1 --batch 32 --workers "$SLURM_CPUS_PER_TASK" --out runs/smoke/cuda_kd

echo "== evaluation on the val split"
.venv/bin/nightsight eval runs/smoke/cuda_kd/weights/last.pt --data-root "$DATA" --split val
echo "SMOKE OK"
