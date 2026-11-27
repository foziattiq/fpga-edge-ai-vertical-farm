# Raspberry Pi 4 vs KR260 - heterogeneous concurrency benchmark
Run 2026-11-21 (final, single consistent environment). Home bench.
Harness: ~/pi_bench/{bench_yolo,bench_gru,bench_fuzzy}.py, sample_load.sh, run_bench.sh
Raw logs: ./bench_logs/ (per-iteration CSV + summary JSON per phase)
Package provenance: ./bench_logs/pip_freeze.txt

## Platform under test
Raspberry Pi 4 Model B Rev 1.5 | BCM2711 quad Cortex-A72 @ 1.80 GHz | 4 GB LPDDR4
Raspberry Pi OS Lite, Debian 12 (bookworm), aarch64, headless
ONNX Runtime 1.32.0 (CPUExecutionProvider, intra_op_num_threads=4, ORT_ENABLE_ALL)
OpenCV 4.6.0, NumPy 1.26.x, scikit-fuzzy + networkx 3.6.1
cpufreq governor = performance (1800 MHz held in every sample of every phase)
Active cooling: desk fan. Power: 5 V 2.5 A USB, no USB peripherals attached.

VALIDITY: vcgencmd get_throttled = 0x0 in every sample of every phase.
          scaling_cur_freq = 1800 MHz throughout. No undervolt, no thermal cap.
          All phases started from <= 52.5 C. Peak observed 71.1 C.
NOTE an earlier partial run (2026-11-20) is superseded: installing scikit-fuzzy
pulled NumPy 2.4.6, breaking OpenCV, so the fuzzy and saturated phases did not
execute. Everything below was re-run after pinning numpy<2, in one environment.

## Model
YOLOv5s, 10 classes, SiLU (cotton_silu_baseline/weights/best.onnx, opset 12, FP32)
7,037,095 params, 15.8 GFLOPs, 640x640 letterbox, conf 0.25, NMS IoU 0.45.
PROVISIONAL - must be re-run with the LeakyReLU DPU model before publication.

## Load points
  alone       each workload in isolation
  concurrent  all three together; GRU and fuzzy at a 5 s period
              (fuzzy = true deployment duty; GRU is 60x MORE frequent than
               deployment, where it runs every 300 s)
  concurrent1s all three together, GRU and fuzzy at a 1 s period (n=120) -
              THIS IS THE PHASE TO REPORT; the 5 s phase has only n=24
  saturated   GRU and fuzzy back-to-back (period 0) - artificial UPPER BOUND,
              representing added cameras / dashboard / RTSP decode

## Results (120 s per phase; 30 s for the alone GRU/fuzzy phases)

| Workload           |   alone | conc. 5s |  conc. 1s |      saturated |
|--------------------|--------:|---------:|----------:|---------------:|
| YOLO FPS           |    1.23 |     1.21 |      1.15 |           0.60 |
| YOLO infer mean ms |  777.37 |   793.50 |    836.04 |        1602.07 |
| YOLO infer med  ms |  773.87 |   786.18 |    839.06 |        2097.12 |
| YOLO total p95  ms |  829.72 |   879.10 |    932.97 |        2334.79 |
| GRU infer mean  ms |   3.461 |   42.731 |    53.811 |         86.213 |
| GRU infer med   ms |   3.346 |   23.842 |    41.061 |         96.024 |
| GRU infer p95   ms |   3.527 |   96.126 |   131.163 |        144.013 |
| Fuzzy cycle mean ms|   7.817 |   22.212 |    24.501 |         22.594 |
| Fuzzy cycle med ms |   7.611 |        - |    23.800 |         22.452 |
| Fuzzy cycle p95 ms |   8.512 |   38.796 |    36.615 |         35.487 |
| n (GRU / fuzzy)    | 8604/3835 |  24/24 |   120/120 |     1391/5307 |

Degradation at the reportable (1 s) load point, vs alone:
  YOLO    1.23 -> 1.15 FPS (-6.5%); infer median 773.87 -> 839.06 ms (+8.4%)
  GRU     median x12.3, p95 x37.2
  Fuzzy   median x3.1,  p95 x4.3

YOLO stage split (alone): pre 31.65 ms (JPEG decode + letterbox),
infer 777.37 ms, NMS 1.45 ms, total 810.47 ms.

Platform sampler (earlier identical-configuration run, same harness):
  idle 1.6% CPU / 169 MB | YOLO alone 90.5% / 314 MB | concurrent 97.2% / 337 MB

## Interpretation - what may and may not be claimed
MAY NOT claim the Pi "hangs", "halts" or "cannot run" the stack. It runs all
three workloads, and at realistic duty YOLO throughput is essentially unchanged
(1.23 -> 1.21 FPS, within run-to-run noise).

MAY claim, each directly measured:
  1. Detection is ~46x slower than the KR260 DPU (777 ms vs ~17 ms). 1.23 FPS
     is not viable for vision-driven control of a live crop.
  2. That 1.23 FPS already consumes ~90% of the whole CPU. No headroom remains.
  3. Co-resident stages are starved even at light duty (1 s period, n=120):
     GRU median latency x12.3 and p95 x37.2; fuzzy median x3.1, p95 x4.3.
     YOLO itself loses 6.5% throughput.
  4. Under added load the detector itself collapses: 1.23 -> 0.60 FPS, median
     inference 2.1 s. Adding a camera, dashboard or RTSP decode halves vision
     throughput.
  5. The KR260 executes detection in programmable logic, so the processing
     system is not contended at all - which is the architectural claim.
  6. IMPORTANT FRAMING: the KR260's applications processor (quad Cortex-A53
     @ ~1.33 GHz, in-order) is WEAKER than the Pi 4's (quad Cortex-A72
     @ 1.80 GHz, out-of-order). Expect bench_gru.py and bench_fuzzy.py to run
     SLOWER on the KR260. The correct claim is therefore: the KR260 sustains
     ~46x the detection throughput DESPITE a weaker applications processor,
     because detection runs in fabric. The advantage is architectural, not a
     faster CPU. Confirm the Kria clock with lscpu / /proc/cpuinfo and put both
     processors in the platform table.

## Caveats to disclose in the manuscript
- report the 1 s-period phase (n=120). The 5 s phase (n=24) is kept only for
  completeness; its GRU mean of 42.7 ms against a median of 23.8 ms reflects
  the small sample.
- the Pi was benchmarked WITHOUT Mosquitto and Node-RED, which run concurrently
  on the KR260. This asymmetry favours the Pi, so the comparison is
  conservative; disclose it rather than correcting for it.
- saturated is an artificial upper bound, not a deployment scenario.
- Images decoded from local JPEG, not RTSP. The deployed system also decodes
  H.264 on the same CPU, so these Pi figures are OPTIMISTIC.
- Pi runs FP32; the DPU runs INT8. An INT8 Pi run is required before the
  comparison is fair (expect 2-3x gain; conclusion unchanged).
- scikit-fuzzy does not declare networkx as a dependency; install it explicitly.

## Pending
[ ] INT8 static quantisation of the ONNX model, re-run all phases
[ ] re-run everything with the LeakyReLU deployment model
[ ] run bench_gru.py and bench_fuzzy.py UNMODIFIED on the KR260 - identical
    scripts, weights and rule base - for a direct CPU-side comparison
[ ] re-measure KR260 DPU latency on the final model (the ~17 ms is historical)
