## Accuracy (test set)

| Model | Format | Size | Any vehicle mAP50: all | day | **night** | 5-class mAP50: all | night | 5-class mAP50-95: all |
|---|---|---|---|---|---|---|---|---|
| Pretrained YOLO11n-OBB (DOTA), not fine-tuned | PyTorch | 5.8 MB | 0.393 | 0.572 | **0.161** | n/a | n/a | n/a |
| NightSight-Lite student | ONNX FP32 | 10.8 MB | 0.836 | 0.942 | **0.684** | 0.626 | 0.512 | 0.363 |
| NightSight-Lite student | ONNX INT8, all ops | 3.2 MB | 0.835 | 0.942 | **0.684** | 0.623 | 0.509 | 0.359 |
| NightSight-Lite student | ONNX INT8, Conv only | 3.1 MB | 0.835 | 0.942 | **0.682** | 0.622 | 0.506 | 0.358 |

Test set: 1469 frames (885 real day, 584 real night). "Any vehicle" = class-agnostic mAP (the pretrained model predicts DOTA classes, so this is the only fair comparison for it).

## Latency

**Apple M4 (MacBook Air, fanless)** · ONNX Runtime 1.32.0 · CPU execution provider · batch 1 · 256×320 input · 5 sessions × 300 timed runs (after warm-up)

| Model | Size | Threads | p50 | p95 | spread of per-session p50 |
|---|---|---|---|---|---|
| student_fp32.onnx | 10.8 MB | 1 | 4.56 ms | 4.70 ms | 4.55–4.57 ms |
| student_fp32.onnx | 10.8 MB | 4 | 3.54 ms | 4.21 ms | 3.50–3.68 ms |
| student_int8.onnx | 3.1 MB | 1 | 7.32 ms | 7.53 ms | 7.31–7.33 ms |
| student_int8.onnx | 3.1 MB | 4 | 4.48 ms | 6.86 ms | 4.00–5.02 ms |
| student_int8_allops.onnx | 3.2 MB | 1 | 6.45 ms | 7.80 ms | 6.30–6.72 ms |
| student_int8_allops.onnx | 3.2 MB | 4 | 4.04 ms | 5.26 ms | 3.96–4.11 ms |
| student_int8_u8.onnx | 3.1 MB | 1 | 7.98 ms | 8.53 ms | 7.81–8.17 ms |
| student_int8_u8.onnx | 3.1 MB | 4 | 4.77 ms | 6.68 ms | 4.56–5.73 ms |
| student_int8_u8_allops.onnx | 3.2 MB | 1 | 6.72 ms | 7.63 ms | 6.51–6.90 ms |
| student_int8_u8_allops.onnx | 3.2 MB | 4 | 4.16 ms | 6.86 ms | 3.87–4.95 ms |

**Intel Xeon Gold 6230 (Ruche CPU node, AVX-512 VNNI)** · ONNX Runtime 1.32.0 · CPU execution provider · batch 1 · 256×320 input · 5 sessions × 300 timed runs (after warm-up)

| Model | Size | Threads | p50 | p95 | spread of per-session p50 |
|---|---|---|---|---|---|
| student_fp32.onnx | 10.8 MB | 1 | 18.04 ms | 18.92 ms | 18.00–18.90 ms |
| student_fp32.onnx | 10.8 MB | 4 | 8.95 ms | 9.02 ms | 8.94–8.98 ms |
| student_int8.onnx | 3.1 MB | 1 | 37.42 ms | 38.50 ms | 37.40–37.69 ms |
| student_int8.onnx | 3.1 MB | 4 | 21.45 ms | 21.57 ms | 21.29–21.49 ms |
| student_int8_allops.onnx | 3.2 MB | 1 | 41.52 ms | 41.60 ms | 41.47–41.56 ms |
| student_int8_allops.onnx | 3.2 MB | 4 | 24.31 ms | 24.45 ms | 24.12–24.36 ms |
| student_int8_u8.onnx | 3.1 MB | 1 | 17.36 ms | 17.42 ms | 17.34–17.40 ms |
| student_int8_u8.onnx | 3.1 MB | 4 | 12.23 ms | 12.32 ms | 12.13–12.28 ms |
| student_int8_u8_allops.onnx | 3.2 MB | 1 | 15.26 ms | 15.30 ms | 15.25–15.29 ms |
| student_int8_u8_allops.onnx | 3.2 MB | 4 | 10.60 ms | 10.65 ms | 10.59–10.61 ms |

## Distillation sweep (validation set, 2,000 darkest training pairs)

| λ (KD weight) | seeds | val mAP50 all | val mAP50 night |
|---|---|---|---|
| 0 | 3 | 0.183 ± 0.010 | 0.232 ± 0.011 |
| 3 | 1 | 0.165 | 0.212 |
| 10 | 1 | 0.164 | 0.204 |
| 30 | 3 | 0.196 ± 0.015 | 0.249 ± 0.018 |

## Distillation, test set (scored once, after choosing lambda on validation)

| λ | seeds | test mAP50 all | test mAP50 day | test mAP50 night |
|---|---|---|---|---|
| 0 | 3 | 0.190 ± 0.009 | 0.147 ± 0.008 | 0.236 ± 0.009 |
| 30 | 3 | 0.200 ± 0.010 | 0.161 ± 0.004 | 0.247 ± 0.009 |
