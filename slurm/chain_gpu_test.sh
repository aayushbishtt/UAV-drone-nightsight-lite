#!/bin/bash
# Run the whole training plan on the gpu_test partition as a chain of 1-hour jobs.
#
# Why: the normal `gpu` partition can have a long queue, while gpu_test usually has a free
# V100 but limits each job to 1 hour and runs only one job per user at a time.
# Every job here is resumable, so the chain simply continues where the previous job stopped:
#   student (up to 2 h) -> IR teacher (up to 3 h) -> KD sweep (up to 2 h)
# Jobs that find their work already done exit at once.
#
# Run from the repo root on the Ruche login node:   bash slurm/chain_gpu_test.sh
set -euo pipefail

# Options added to every sbatch call (they override the #SBATCH lines inside the scripts):
#   --partition=gpu_test   the 1-hour test partition
#   --time=00:59:00        just under its limit, so Slurm accepts the job
#   --dependency=afterany  start after the previous job ends, whether it finished or timed out
#   --kill-on-invalid-dep  drop the job instead of waiting forever if its dependency disappears
TEST="--partition=gpu_test --time=00:59:00 --kill-on-invalid-dep=yes"

prev=""
submit() {  # submit <count> <script> [sbatch options...]
    local n=$1 script=$2; shift 2
    for _ in $(seq "$n"); do
        dep=${prev:+--dependency=afterany:$prev}
        prev=$(sbatch --parsable $TEST $dep "$@" "$script")
        echo "submitted $prev: $script $*"
    done
}

submit 2 slurm/train.sbatch                                                            # RGB student
submit 3 slurm/train.sbatch --export=ALL,MOD=ir,MODEL=yolo11s-obb.pt,NAME=teacher_ir   # IR teacher
submit 2 slurm/kd.sbatch --export=ALL,TEACHER=runs/train/teacher_ir/weights/best.pt    # KD sweep
squeue -u "$USER" -o "%.10i %.12j %.10P %.8T %.10M %R"
