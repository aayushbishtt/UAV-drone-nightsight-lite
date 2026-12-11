#!/bin/bash
# Build the degraded 320x256 DroneVehicle dataset on a Ruche CPU node.
# Expects data/raw/train.zip and data/raw/val.zip (downloaded on the login node).
# Submit from the repo root:   sbatch slurm/prepare_data.sbatch
#
#SBATCH --job-name=ns-data          # name shown by `squeue -u $USER`; also used in the log file name (%x)
#SBATCH --partition=cpu_short       # CPU partition, 1 h limit, usually has idle nodes (cpu_med: 4 h, often full)
#SBATCH --nodes=1                   # everything runs on one machine
#SBATCH --ntasks=1                  # one process; it starts its own worker pool
#SBATCH --cpus-per-task=32          # cores for that pool (the converter runs one image per core)
#SBATCH --mem=64G                   # RAM for the whole job; 32 workers x ~1 GB plus headroom
#SBATCH --time=01:00:00             # wall-clock limit (partition max); the job is killed after this. Re-submit to continue.
#SBATCH --output=logs/%x-%j.out     # stdout+stderr file: %x = job name, %j = job id

set -euo pipefail
module purge                        # start from a clean module environment (Ruche docs advise this)
cd "$SLURM_SUBMIT_DIR"              # the folder `sbatch` was run from (the repo root)
NS=.venv/bin/nightsight
RAW=data/raw
OUT=data/processed/dv320

if [[ ! -f "$RAW/.extracted" ]]; then   # skipped when a previous run already got this far
    echo "== checksum (Hugging Face lists d22eccae...614f for train.zip)"
    sha256sum "$RAW/train.zip" "$RAW/val.zip"

    echo "== extract (damaged entries are skipped and listed)"
    $NS extract "$RAW/val.zip" "$RAW/train.zip" --dest "$RAW" | tee logs/extract-$SLURM_JOB_ID.txt
    touch "$RAW/.extracted"
fi

if [[ ! -f "$OUT/meta.csv" ]]; then     # meta.csv is written last, so it marks a finished build
    echo "== degrade"
    rm -rf "$OUT"
    $NS degrade --raw "$RAW" --out "$OUT" --seed 0 --workers "$SLURM_CPUS_PER_TASK"
fi

# Pack into a few tar files so training jobs can copy the data to the node-local SSD quickly.
# One tar per folder, all running at once: GPFS is slow at reading many small files one
# after another (a single tar of ~77k files did not finish in 20 min) but fast in parallel.
echo "== pack"
PACKS=data/packs
rm -rf "$PACKS" && mkdir -p "$PACKS"
for mod in rgb ir; do
    for kind in images labels; do
        for split in train val test; do
            tar -cf "$PACKS/${mod}_${kind}_${split}.tar" -C data/processed "dv320/$mod/$kind/$split" &
        done
    done
done
tar -cf "$PACKS/meta.tar" -C data/processed --exclude=dv320/rgb --exclude=dv320/ir dv320 &
wait
ls -la "$PACKS"
