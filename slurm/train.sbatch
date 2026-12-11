#!/bin/bash
# Train one detector on Ruche's V100 GPUs with Ultralytics.
# Submit from the repo root, choosing what to train with environment variables:
#
#   sbatch slurm/train.sbatch                                              # RGB student, YOLO11n-OBB
#   MOD=ir MODEL=yolo11s-obb.pt NAME=teacher_ir sbatch slurm/train.sbatch  # IR teacher
#   (re-submitting with the same NAME continues an interrupted run, or does nothing if it finished)
#
#SBATCH --job-name=ns-train         # name shown by `squeue -u $USER`; also used in the log file name (%x)
#SBATCH --partition=gpu             # V100 32 GB nodes, max 24 h per job (gpu_test: same nodes, max 1 h)
#SBATCH --gres=gpu:1                # one GPU; YOLO11n at 320 px does not benefit from more
#SBATCH --nodes=1                   # one machine
#SBATCH --ntasks=1                  # one training process
#SBATCH --cpus-per-task=10          # Ruche reserves 10 cores per V100; they become data-loader workers
#SBATCH --mem=64G                   # RAM for the job (images are decoded and augmented in RAM)
#SBATCH --tmp=20G                   # node-local SSD space; Slurm then sets $TMPDIR and deletes it at the end
#SBATCH --time=08:00:00             # wall-clock limit; Ultralytics saves last.pt every epoch, so RESUME=1 continues
#SBATCH --output=logs/%x-%j.out     # stdout+stderr file: %x = job name, %j = job id

set -euo pipefail
module purge                        # clean module environment; the uv venv brings its own CUDA libraries
cd "$SLURM_SUBMIT_DIR"

MOD=${MOD:-rgb}                     # rgb or ir
MODEL=${MODEL:-yolo11n-obb.pt}
NAME=${NAME:-student_${MOD}}
EPOCHS=${EPOCHS:-60}
BATCH=${BATCH:-64}

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# Copy the dataset (13 tar files, unpacked in parallel) to the node-local SSD:
# thousands of small reads per epoch are much faster there than on shared GPFS.
for t in data/packs/*.tar; do tar -xf "$t" -C "$TMPDIR" & done; wait
sed -i "s|^path: .*|path: $TMPDIR/dv320/$MOD|" "$TMPDIR/dv320/$MOD.yaml"

# Resumable in chunks: on gpu_test (1 h limit) submit this script several times in a row
# (see slurm/chain_gpu_test.sh). A run that already finished is skipped; a run that was
# cut off by the time limit continues from its last epoch checkpoint (last.pt).
RUN=runs/train/$NAME
if [[ -f "$RUN/.done" ]]; then
    echo "$NAME already finished, nothing to do"
    exit 0
fi
# Pretrained weights are fetched on the login node beforehand (compute nodes may have no internet).
if [[ -f "$RUN/weights/last.pt" ]]; then
    echo "resuming $NAME from $RUN/weights/last.pt"
    .venv/bin/nightsight train --data "$TMPDIR/dv320/$MOD.yaml" --project runs/train --name "$NAME" --resume
else
    .venv/bin/nightsight train --data "$TMPDIR/dv320/$MOD.yaml" --model "weights/$MODEL" \
        --project runs/train --name "$NAME" --epochs "$EPOCHS" --batch "$BATCH" --workers "$SLURM_CPUS_PER_TASK"
fi
touch "$RUN/.done"   # only reached when training ran to the end
