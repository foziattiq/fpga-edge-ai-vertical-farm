# KR260 vs Raspberry Pi 4 - heterogeneous concurrency benchmark (FINAL)
Measured 2026-11-21/22, home bench. Answers Reviewer 2 #2.
Raw logs: ./bench_logs (Pi), ./bench_logs_kria (KR260). Per-iteration CSV + summary
JSON for every phase; platform sampler CSV for every phase.

## Platforms
Pi 4 Model B Rev 1.5 | BCM2711 quad Cortex-A72 @1.80 GHz (out-of-order) | 4 GB
  Raspberry Pi OS Lite, Debian 12 bookworm, aarch64, headless
  ONNX Runtime 1.32.0 CPUExecutionProvider, intra_op=4, ORT_ENABLE_ALL, FP32
  governor=performance (1800 MHz held); active cooling; 5V 2.5A supply
  VALIDITY: vcgencmd get_throttled = 0x0 in every sample of every phase

KR260 (Kria K26 SOM) | quad Cortex-A53 @1.33 GHz (in-order) + DPUCZDX8G_ISA1_B4096
  Ubuntu 22.04.5 LTS arm64, Kria-PYNQ 3.0.1 (VART + xir), INT8
  DPU fingerprint 0x0101000016010407, stock pynq_dpu overlay
  Power from the on-board INA260 on the VCC_SOM rail; temps from AMS hwmon

NOTE the KR260's applications processor is WEAKER than the Pi's. In isolation the
Pi runs the same GRU 2.54x faster and the same fuzzy controller 2.21x faster.
The comparison is therefore conservative: the FPGA platform wins DESPITE a
slower CPU, because the detector does not execute on it.

## Model
YOLOv5s, 10 classes, LeakyReLU, 7,037,095 params, 15.8 GFLOPs, 640x640 letterbox.
Pi: FP32 ONNX (opset 12). KR260: INT8, calibrated on 500 images.
Same weights, same images (430-image de-duplicated test split), same conf 0.25 /
NMS IoU 0.45, same letterbox preprocessing, same NumPy NMS implementation.

## Thread configuration (applies to BOTH platforms)
NumPy BLAS was oversubscribing cores: the GRU spawned 4 threads for small matrix
products, which thrashed under any co-resident load. OMP_NUM_THREADS=1 and
OPENBLAS_NUM_THREADS=1 were set for the GRU stage on BOTH platforms. Effect on
the KR260: GRU concurrent latency 84.04 -> 7.41 ms (11.3x). On the Pi it also
raised vision throughput 1.15 -> 1.22 FPS. Both platforms were tuned before
being compared. ONNX Runtime kept its 4 threads (the Pi's best case).

## RESULTS - all three workloads, alone vs concurrent (1 s duty, n=120)

| Metric                         |      Pi 4 |     KR260 |
|--------------------------------|----------:|----------:|
| Vision FPS, alone              |      1.23 |      9.84 |
| Vision FPS, concurrent         |      1.22 |      9.87 |
| Vision total latency med (ms)  |    818.01 |    101.00 |
| Inference stage med (ms)       |    783.48 |     26.51 |
| Inference stage p95 (ms)       |    808.24 |     26.72 |
| GRU alone med (ms)             |     2.700 |     6.854 |
| GRU concurrent med (ms)        |    10.627 |     7.411 |
| GRU degradation                |    3.94x  |    1.08x  |
| Fuzzy alone med (ms)           |     7.611 |    16.835 |
| Fuzzy concurrent med (ms)      |    19.524 |    18.758 |
| Fuzzy degradation              |    2.56x  |    1.11x  |
| CPU concurrent (mean / max)    | 90.7/100% | 29.3/66.8%|
| Memory concurrent              |    375 MB |   1015 MB |
| Power concurrent               |       n/m | 5.71 W mean, 8.58 W peak |
| Peak temperature               |   71.5 C  | PS 35.4 C, PL 34.2 C |

KR260 stage split (concurrent): pre 46.88, DPU 26.51, decode+NMS 27.29 ms.
Pi stage split  (concurrent): pre 33.28, ONNX infer 783.48, NMS 1.22 ms.
(The Pi's ONNX graph performs the anchor decode inside `infer`; the DPU emits raw
feature maps so the decode is counted in post. TOTAL is the comparable figure.)

## Claims this supports
1. 8.1x detection throughput (9.87 vs 1.22 FPS) at ONE THIRD the CPU
   (29.3% vs 90.7%), despite a 2.2-2.5x slower applications processor.
2. DPU inference is UNAFFECTED by co-resident load (26.59 -> 26.51 ms median,
   p95 26.70 -> 26.72). The Pi's detector is CPU-bound and saturates all 4 cores.
3. DPU latency is essentially deterministic: p95/median = 1.008, spread 0.26 ms
   over 1,181 frames. This matters more than raw speed for a deadline-driven
   control loop.
4. Co-resident stages degrade 1.08-1.11x on the KR260 vs 2.56-3.94x on the Pi.
5. Headroom: the DPU alone is capable of 1000/26.5 = 37.7 FPS. The deployed
   9.87 FPS is limited by ARM-side pre/post-processing (74% of the frame time),
   not by the fabric - so ~3.8x more throughput is available through C++ /
   Vitis-AI-Library post-processing. The Pi has NO headroom at 90.7% CPU.

## Claims this does NOT support - do not make them
* The Pi "cannot run" or "hangs" on the stack. It runs all three workloads.
  Its detector is simply 8x slower and leaves no CPU headroom.
* That the KR260 is a faster computer. Its CPU is slower. The advantage is
  architectural: the convolutions do not execute on the CPU.
* Power superiority. The Pi was not instrumented; the KR260's 5.71 W is not
  compared against a measured Pi figure.

## Caveats to disclose
* Pi was benchmarked WITHOUT Mosquitto and Node-RED, which run on the KR260.
  The asymmetry favours the Pi, so the comparison is conservative.
* Images decoded from local JPEG, not RTSP. Both platforms would additionally
  decode H.264 in deployment.
* Pi FP32 vs KR260 INT8. An INT8 Pi run is still pending; expect 2-3x gain,
  which does not change the conclusion.
* The 5 s-duty concurrent phase (n=24) is superseded by the 1 s phase (n=120).
* A saturated upper-bound run on the Pi (GRU+fuzzy flat out) gave 0.60 FPS.


================================================================================
## WALL-PLUG POWER  (added 2026-11-22)

Instrument: Sonoff POW R2 (CSE7766), stock firmware, measuring at the MAINS
INPUT - i.e. including the power-supply conversion losses of each platform.
Reports real power with power-factor correction (at ~6 W it showed ~0.04 A at
~239 V = ~9.6 VA, so it is not reporting apparent power).
Supply voltage observed 225.5-239.9 V (local mains variation; real-power
measurement is unaffected).

LIMITATION, STATE IT: the CSE7766 loses accuracy below ~3 W, so the IDLE figures
are indicative only. A headless Pi 4 is normally cited around 2.5-3 W, and this
meter read ~1.7 W, consistent with under-reading at the low end. The LOADED
figures (~6 W) are within the instrument's usable range.

### Raspberry Pi 4 - measured
  idle (settled)                    ~1.7 W   (1.56-1.85 W; indicative only)
  detector running, thermally clean  6.12 W  (5.96 / 6.15 / 6.25 W)
  all three concurrent              ~5.9 W   (5.13 / 6.20 / 6.31 W)
  -> energy per frame  6.12 W / 1.24 FPS = 4.94 J/frame

Validity of the power_clean run: rebooted first to clear the sticky throttle
bits; vcgencmd get_throttled = 0x0 BEFORE and AFTER; 50.6 -> 64.7 C; 1.24 FPS
and median inference 772.76 ms, matching the clean 2-minute benchmark
(1.23 FPS, 773.87 ms) to within 1 ms.

### KR260 - measured 2026-11-23, same instrument, same measurement point
  idle (settled, 8 min)             ~8.7 W   (8.64-9.12 W; 9.7-9.8 W during boot)
  detector running                  11.72 W  (11.75 / 11.78 / 11.63 W)
  immediately after the run         ~10.2 W  (fan remained at elevated speed)
  powered off                        0.00 W
  -> energy per frame  11.72 W / 9.70 FPS = 1.21 J/frame
  Validity: dpu_power_clean 1747 frames in 180 s, 9.70 FPS, DPU median
  26.550 ms (matches the 2-minute benchmark 26.546 ms), PS 31.2 -> 31.9 C.

### ENERGY PER INFERENCE - the headline efficiency figure
                        Pi 4        KR260      ratio
  gross (total draw)    4.94 J      1.21 J     4.1x
  marginal (- idle)     3.56 J      0.31 J    11.4x
Report the GROSS figure as primary; it is the honest one. Report the marginal
figure alongside, and explain the difference: the KR260 carries much higher
fixed overhead (MPSoC, DDR, four Ethernet PHYs, USB3, PMICs, board fan).
The KR260 draws roughly TWICE the absolute power of the Pi. It is not a
low-power platform; it is a high-throughput-per-joule platform. Do not claim
power superiority - claim efficiency per unit of work.

### ASYMMETRIES - disclose both
1. The Pi required an EXTERNAL desk fan to avoid thermal throttling, and that
   fan was NOT measured. The KR260's fan is on its own supply and IS included
   in its 11.72 W. This asymmetry favours the Pi; a deployed Pi would need
   active cooling and its figure would rise.
2. The Pi was benchmarked without Mosquitto and Node-RED, which run on the
   KR260 (already noted above). Also favours the Pi.

### Board-level vs wall-plug on the KR260
INA260 (VCC_SOM rail) read 4.55 W during the same run while the wall showed
11.72 W. ~7 W is therefore carrier board, peripherals, fan and adapter losses.
Useful deployment context: on this platform the compute is a minority of the
system draw.

### TOTAL INSTALLATION  (separate figure - NOT the platform comparison)
KR260 + 2x ESP32 nodes + sensors + 2x Mean Well S-350-5 supplies, all on one
extension cord, settled after ~5 min: 17.82-18.19 W at 226 V (19.95 W at
switch-on).
Observation worth reporting: the KR260 alone accounts for ~9 W, so the
remaining ~9 W is largely the two S-350-5 units - 350 W / 60 A supplies feeding
a handful of 5 V sensors. Heavily oversized supplies are inefficient at low
load; right-sizing them would cut total installation draw by roughly a third.
This is a concrete, actionable deployment finding and costs nothing to state.

## THERMAL FINDING - Raspberry Pi under sustained load (disclose)
Two 10-minute runs reached the soft temperature limit under the available
cooling (a desk fan): 83.7 C with throttled=0xe0008 (bit 3 = soft limit ACTIVE,
bits 17-19 = capped/throttled/soft-limit HAS OCCURRED; bit 16 under-voltage NOT
set, so thermal, not supply). Throughput fell to 1.16 FPS and median inference
rose to 829.74 ms during that run, and measured power DECLINED from 6.40 to
5.46 W as the clock was capped - which is why the loaded power must be taken
from a thermally clean run.

The "has occurred" bits are STICKY until reboot. Every reported benchmark run
shows throttled=0x0, which therefore means no throttle event had occurred since
boot at all - stronger validity evidence than "not throttling at this instant".

The KR260 under the same continuous detection load reached PS 35.4 C / PL 34.2 C,
nowhere near any limit. Worth one sentence: the Pi requires active cooling to
sustain this workload and still reaches its soft limit within ten minutes.
