#!/bin/bash
# Distillation experiment on the ~2,000 darkest training pairs: one student per lambda.
# lambda = 0 is the no-KD baseline (same loop, same data, same seed); the others add
# channel-wise distillation from the frozen IR teacher.
# Needs the IR teacher first (MOD=ir ... sbatch slurm/train.sbatch). Submit from the repo root:
#
#   TEACHER=runs/train/teacher_ir/weights/best.pt sbatch slurm/kd.sbatch
#
#SBATCH --job-name=ns-kd            # name shown by `squeue -u $USER`; also used in the log file name (%x)
#SBATCH --partition=gpu             # V100 32 GB nodes, max 24 h per job
#SBATCH --gres=gpu:1                # one GPU; the runs below go one after another on it
#SBATCH --nodes=1                   # one machine
#SBATCH --ntasks=1                  # one process at a time
#SBATCH --cpus-per-task=10          # Ruche reserves 10 cores per V100; used as data-loader workers
#SBATCH --mem=64G                   # RAM for the job
#SBATCH --tmp=20G                   # node-local SSD; Slurm sets $TMPDIR and deletes it at the end
#SBATCH --time=06:00:00             # wall-clock limit for all runs together
#SBATCH --output=logs/%x-%j.out     # stdout+stderr file: %x = job name, %j = job id

set -euo pipefail
module purge
cd "$SLURM_SUBMIT_DIR"

TEACHER=${TEACHER:?set TEACHER=path/to/ir_teacher/best.pt}
LAMBDAS=${LAMBDAS:-"0 3 10 30"}
SEEDS=${SEEDS:-"0"}            # several seeds measure run-to-run noise, e.g. SEEDS="0 1 2"
EPOCHS=${EPOCHS:-60}

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
for t in data/packs/*.tar; do tar -xf "$t" -C "$TMPDIR" & done; wait   # dataset -> node-local SSD
DATA="$TMPDIR/dv320"

for SEED in $SEEDS; do
for L in $LAMBDAS; do
    OUT=runs/kd/student_l${L}$([[ $SEED != 0 ]] && echo "_s$SEED")
    if [[ -f "$OUT/.done" ]]; then      # trained in an earlier job: skip training (lets the sweep run in 1 h chunks)
        echo "== lambda=$L already trained"
    else
        rm -rf "$OUT"                   # a run cut off mid-way restarts cleanly (each run is ~10 min)
        echo "== lambda=$L -> $OUT"
        .venv/bin/nightsight kd --data-root "$DATA" --subset "$DATA/kd_subset_rgb.txt" \
            --student weights/yolo11n-obb.pt --teacher "$TEACHER" --lambda-kd "$L" \
            --epochs "$EPOCHS" --batch 32 --workers "$SLURM_CPUS_PER_TASK" --seed "$SEED" --out "$OUT"
        touch "$OUT/.done"
    fi
    # Model selection uses the validation split only (all / real day / real night);
    # the test split is scored once, at the end, for the README.
    .venv/bin/nightsight eval "$OUT/weights/last.pt" --data-root "$DATA" --split val --json "$OUT/val.json"
done
done
