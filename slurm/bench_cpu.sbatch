#!/bin/bash
# CPU latency of the exported ONNX models on a Ruche x86 node (Intel Xeon Gold 6230, AVX-512 VNNI).
# Submit from the repo root after copying models/*.onnx here:   sbatch slurm/bench_cpu.sbatch
#
#SBATCH --job-name=ns-bench         # name shown by `squeue -u $USER`; also used in the log file name (%x)
#SBATCH --partition=cpu_short       # CPU partition, 1 h limit
#SBATCH --nodes=1                   # one machine
#SBATCH --ntasks=1                  # one process
#SBATCH --cpus-per-task=4           # 4 dedicated cores: enough for the 1- and 4-thread runs, no sharing within the job
#SBATCH --mem=8G                    # RAM for the job
#SBATCH --time=00:30:00             # wall-clock limit
#SBATCH --output=logs/%x-%j.out     # stdout+stderr file: %x = job name, %j = job id

set -euo pipefail
module purge
cd "$SLURM_SUBMIT_DIR"
lscpu | grep -E "Model name|Flags" | sed -E 's/(Flags:).*(avx512_vnni).*/\1 ... \2 .../'
# FP32, INT8 with signed activations (S8S8) and unsigned activations (U8S8, ONNX Runtime's x86 VNNI path),
# each as Conv-only and all-ops quantization.
.venv/bin/nightsight bench models/student_fp32.onnx models/student_int8.onnx models/student_int8_allops.onnx \
    models/student_int8_u8.onnx models/student_int8_u8_allops.onnx \
    --threads 1 4 --runs 300 --repeats 5 --json results/bench_xeon6230.json
