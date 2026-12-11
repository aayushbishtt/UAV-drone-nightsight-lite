# NightSight-Lite — project brief

Portfolio proof of concept for ML Engineer roles (model compression + edge deployment), aimed at UAV / drone vision.
Delivered as a public GitHub repo whose README shows real, reproducible numbers and a demo video.

## Problem

Detect vehicles seen from a drone in **low-light, low-resolution (320×256) RGB** frames, fast on a CPU.
Thesis: a cheap RGB camera plus a tiny model can work at night if training borrows what a thermal camera sees.

## Decisions (settled in the grilling session, 10 Dec 2026)

| Topic | Decision |
|---|---|
| Data | **DroneVehicle** (VisDrone), unofficial Hugging Face mirror `McCheng/DroneVehicle`: `train.zip` + `val.zip`. The official val set is our **test** set; a held-out part of train is our val set. Data is never committed to git. |
| Classes | car, truck, bus, van, freight_car (labels spell it `feright_car` / `feright car`; normalise). |
| Modalities | `*img` = RGB, `*imgr` = infrared; each has its own labels (`*label`, `*labelr`). IR labels contain ~8% more objects (vehicles invisible in RGB are not labelled in RGB). |
| Geometry | Images are 840×712 with a 100 px white border → crop to 640×512. Labels are 4-point polygons in 840×712 pixel coordinates. |
| Model | **YOLO11n-OBB** (Ultralytics, DOTA-pretrained, rotated boxes). Fallback: axis-aligned YOLO11n if INT8 breaks the angle output. |
| Input size | **320×256** RGB. Optional extra run at 640×512 to show what low resolution costs. |
| Degradation | Deterministic and seedable: synthetic darkening (bright images only, exposure ×1/2…×1/16 in linear light) → blur → downsample to 320×256 → Poisson–Gaussian sensor noise → JPEG. Train images draw random parameters; val/test use one fixed preset and **no synthetic darkening** (real night stays real). Built once on the Mac, rsynced to Ruche. |
| Distillation | IR teacher (YOLO11s-OBB trained on IR images + IR labels) → RGB student (YOLO11n-OBB on degraded RGB). Loss = detection loss + channel-wise distillation (CWD) on the neck features P3/P4/P5 through 1×1 adapters. No logit KD. Own small paired training loop (Ultralytics augmentation would break RGB–IR pairing). |
| KD experiment | ~2,000 darkest training pairs (by mean RGB brightness). Teacher, student without KD and student with KD all use that subset, same epochs, same seed. |
| Evaluation | Same degraded test set for every row; report all, real-day and real-night (split by brightness). |
| README table | Pretrained (not fine-tuned) / fine-tuned FP32 / fine-tuned INT8 / student ± KD. Columns: mAP50, mAP50-95, size MB, p50/p95 latency with ONNX Runtime on the M4 CPU at 1 and 4 threads. |
| Compression | ONNX export → ONNX Runtime static INT8 (QDQ), calibrated on ~200 training frames. If accuracy drops too much, keep the last head layers in FP32 and say so. |
| Soft goals | INT8 loses ≤ 2 mAP50 points and is ≥ 1.5× faster than FP32; fine-tuned beats pretrained. Reported honestly, not gates. |
| Order | Main pipeline first (degrade → train → ONNX → INT8 → bench → demo → README); KD runs in parallel on Ruche. |
| Engineering | `uv` project, `src/nightsight` package with CLI (`degrade`, `export`, `quantize`, `bench`, `demo`), plain YAML/argparse configs, no W&B/MLflow (Ultralytics CSV + plots), `pytest`, a tiny overfit smoke test (< 1 min on MPS), SLURM scripts in `slurm/` with every `#SBATCH` line explained. |
| Training compute | Ruche (Paris-Saclay mesocentre, SLURM). Mac M4 for development, tests, smoke tests, export, benchmarks, demo. |
| Demo | One OpenCV window, four panels, recorded on the Mac: (1) dark 320×256 input, upscaled; (2) student detections; (3) IR frame + ground truth, "not used by the model"; (4) live stats: FPS, p50/p95, model size, runtime; keys F / I switch FP32 / INT8. |
| README order | Demo GIF → problem → results table → KD result → degradation figure → reproduce (Mac + Ruche) → roadmap → citations and licences. |

## Licences and citations

- DroneVehicle: Sun et al., "Drone-based RGB-Infrared Cross-Modality Vehicle Detection via Uncertainty-Aware Learning", IEEE T-CSVT 2022 (arXiv 2003.02437). No licence in the official repo; a derivative card states CC BY-NC-SA 3.0. Non-commercial portfolio use only.
- Ultralytics: AGPL-3.0, so this repo is AGPL-3.0.

## Ruche notes

- Batch jobs only, never on login nodes: `#SBATCH --partition=gpu --gres=gpu:1`; check GPU types/limits with `sinfo`.
- Conda env and datasets live in `$WORKDIR`; copy the dataset to the job's local SSD `$TMPDIR` at job start; copy results back before the job ends.
- Checkpoint every epoch and support `--resume`.
- Workflow: code on the Mac → push to GitHub → on Ruche `git pull` and `sbatch` the scripts in `slurm/`.

## Roadmap (README only, not built in the PoC)

- More object types from drones (e.g. VisDrone2019-DET: people, bicycles, tricycles, motors; RGBT-Tiny: ships, planes, drones)
- YOLA illumination-invariant front end; MobileNetV4 / EfficientViT backbones; D-FINE NMS-free head
- Logit and box-distribution KD after Hungarian matching; exposure-consistency loss
- RL-guided structured pruning with a measured latency lookup table
- INT8 QAT with KD, per-layer sensitivity sweep, mixed precision
- TensorRT INT8, OpenVINO, CoreML EP
- FastAPI service, Docker (amd64/arm64), CI accuracy/latency gates, Hugging Face Hub weights, Gradio Space
