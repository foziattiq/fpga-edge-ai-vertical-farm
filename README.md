# Edge-AI for closed-loop control in a cotton vertical farm

Code and measurements from a 13.5-month deployment of an AMD Kria KR260 edge-AI
system in a commercial indoor vertical farm growing cotton, in Hyderabad, Sindh,
Pakistan. A quantized YOLOv5s detector runs in the programmable logic; GRU
forecasting, Mamdani fuzzy control, logging and actuator coordination run on the
processing system.

Everything reported as "measured" in the associated article is derived from the
files here.

**Associated article:** submitted to IEEE Access, manuscript ID Access-2026-48867.

## Layout

```
code/                  controller, quantization and benchmark scripts
data/environmental/    raw sensor time series (zipped)
data/results/          forecasting and architecture-screening outputs
data/insitu_images/    48 farm images with annotations
data/platform/         Raspberry Pi 4 vs KR260 benchmarks, actuator energy
data/model/            compiled INT8 detector and its build logs
```

The code carries no inline comments by design. What each file does, and the
format of every data file, is documented here instead.

## code/

| File | Purpose |
|---|---|
| `fuzzy_controller_v2.py` | Deployed Mamdani controller: crop-threat mapping, fan and nutrient-pump rule bases, three-tier detector-availability policy |
| `replay_energy.py` | Reproduces the actuator-energy comparison from the logged series |
| `quantize_yolo_v2.py` | Vitis AI INT8 quantization and `vai_c_xir` compilation |
| `bench_dpu.py` | DPU inference latency over consecutive frames |
| `bench_yolo.py` | End-to-end detection pipeline throughput |
| `bench_gru.py` | GRU forecasting latency |
| `bench_fuzzy.py` | Fuzzy inference latency |
| `run_controller.sh` | Service launcher |
| `esp32/env_node/env_node.ino` | Environmental node firmware: DHT22, BH1750, DS18B20 and CO2 sampling, relay control for the ventilation fan, nutrient pump and grow lights, MQTT publishing every 10 s, Wi-Fi failover, OTA |
| `esp32/frame_node/frame_node.ino` | Motor node firmware: forward, reverse and stop relays for the inspection carriage, 20 s pass, motor stopped on loss of the broker connection |

The two ESP32 sketches are the firmware that produced the environmental series and
switched the actuators, so the sampling cadence and the relay behaviour behind the
energy figures are both here rather than described second hand.

No credentials are stored in this repository. `run_controller.sh` reads `MQTT_USER`
and `MQTT_PASS` from the environment. Each ESP32 sketch includes a `secrets.h` that
is not published; copy the `secrets.h.example` beside it, fill in your own Wi-Fi,
MQTT and OTA values, and rename it to `secrets.h` before building.

## data/environmental/

One file per measured variable, gzipped. Every file has the same three columns:

```
timestamp,source,value
2026-02-10T13:25:00+05:00,location_2,25
```

`timestamp` is local time, Pakistan Standard Time, UTC+05:00, with no daylight
saving. `source` says which installation produced the reading. `value` is degrees
Celsius for `temp` and `nutrient_temp`, percent relative humidity for `humidity`,
ppm for `co2`, lux for `lux`.

| File | Rows | Sources |
|---|---|---|
| `temp.csv.gz` | 1,261,492 | location_1, location_2, frame_mounted |
| `humidity.csv.gz` | 1,261,484 | location_1, location_2, frame_mounted |
| `nutrient_temp.csv.gz` | 345,787 | location_2 |
| `co2.csv.gz` | 345,787 | location_2 |
| `lux.csv.gz` | 345,787 | location_2 |

Read them without unpacking:

```python
import pandas as pd
t = pd.read_csv("data/environmental/temp.csv.gz", parse_dates=["timestamp"])
rule_base = t[t.source == "location_2"]
```

The two largest files hold more than 1.26 million rows, past the row limit of
most spreadsheet software, so use pandas, R or a database rather than Excel.

### The three sources

`location_2` is the installation whose series drive the actuator rule base:
relative humidity drives the fan rule and nutrient-solution temperature drives the
pump rule. It spans 276 calendar days and carries 345,780 humidity samples and
345,787 nutrient-temperature samples at roughly 10 s resolution. Excluding
intervals longer than 120 s leaves 40.6 days of continuous valid coverage, which
is the basis of every actuator-energy figure in the article.

`location_1` is a second installation logging temperature and humidity, giving
52.5 days of valid coverage over 107 logging days.

`frame_mounted` is the earlier frame-mounted DHT22 sensor from the first months of
the deployment, giving 27.4 days of valid coverage over 66 logging days. It
recorded in UTC and has been converted to UTC+05:00 so that all three sources
share one clock.

### Data quality

Gaps are real and have not been patched. Logging ran on commodity hardware with no
uninterruptible supply at a site with routine grid interruptions, so missing
intervals, duplicate timestamps and irregular sampling are all present. Exclude
intervals longer than 120 s, as the article does.

Power loss during a write left trailing null bytes at the end of some daily log
files. These were stripped during consolidation, and two rows whose timestamp did
not survive were dropped, both from `location_2` humidity. No other row was
altered, reordered or interpolated.

## data/results/

`architecture_screening.csv` — four recurrent configurations over three random
seeds. Columns: `task, model, seed, best_val_mse, best_epoch, epochs_run, train_s`.

`forecast_results.csv` — 30-minute-ahead accuracy for every model against
persistence and ordinary linear regression on the chronologically held-out test
partition. Columns: `task, split, model, variable, n, MAE, RMSE, R2,
skill_vs_persistence, RMSE_sd_seeds, seeds`. Errors are in physical units after
inverse transformation. Skill is `1 - RMSE_model / RMSE_persistence`, so positive
means better than persistence and negative means worse. Several values are
negative; this is reported rather than hidden.

`air_temp_humidity_scaler.json`, `nutrient_temp_scaler.json` — fitted scalers.
`air_gru_meta.json` — description of the deployed 128-unit GRU.

## data/insitu_images/

48 images captured at the installation under operational lighting and canopy
conditions, with YOLO-format annotations. Withheld from training and validation
entirely and used only for the in-situ evaluation. No farm image was used to fit
any model at any stage.

Annotations are one object per line: class index, normalised centre x, centre y,
width, height.

```
0 Aphids            5 Healthy
1 Armyworm          6 Leaf Curl
2 Bacterial Blight  7 Leaf Spot
3 Fusarium Wilt     8 Powdery Mildew
4 Grey Mildew       9 Whitefly
```

Training and validation images are not here. They come from three publicly
licensed collections released under CC BY 4.0, identified with their sources in
the article's dataset-construction subsection.

## data/platform/

`PI_BENCH_RESULTS.md`, `PLATFORM_COMPARISON_FINAL.md` — Raspberry Pi 4 and KR260
runs of the identical pipeline, with throughput and processor utilization.
`dpu_preds.json` — DPU predictions used for the detection evaluation.

`energy_replay.csv` — actuator-energy comparison across control laws, from measured
device power and commanded runtime over the 40.6 days of valid coverage. Produced by
`code/replay_energy.py`, which replays the deployed rule base over the logged humidity
and nutrient-temperature series. The fan runs 15 s per activation and the grower
schedule 180 s, so the grower column is not comparable like for like and the duty-cycle
column is given alongside the energy for that reason. Regenerate with:

```
python3 code/replay_energy.py --logs <logs> --controller <fuzzy_controller_v2.py> \
  --start 2026-02-10 --end 2026-11-12 \
  --fan-on-w 58.04 --fan-off-w 0.0 --pump-on-w 35.28 --pump-standby-w 2.93 \
  --fan-on-s 15 --grower-fan-on-s 180
```

`control_logs/` — three days of the deployed controller's own per-cycle decision log,
written by `fuzzy_controller_v2.py`. The `switched` column records every actuator
transition, and the interval from each `fan:ON` to the following `fan:OFF` is the
measured fan activation time: 18 intervals, 16 at 15 s and 2 at 16 s from loop jitter.
This is the evidence for the 15 s figure used in the energy comparison.

## data/model/

`cotton_yolo_v2.xmodel` — deployed INT8 detector compiled for the DPUCZDX8G B4096
configuration, with `md5sum.txt` and `meta.json`. `compile_v2.log` is the Vitis AI
compiler report showing 448 operators and five device subgraphs, one on the DPU.
`calib.log` is the quantization calibration log. `arch.json` is the target
architecture description.

## Reuse notes

The environmental series come from a working commercial facility and reflect its
operating conditions rather than a controlled experiment. The detector was trained
for cotton under this facility's lighting and canopy geometry; transfer to another
crop or site would need retraining, a new site-specific forecasting model, and
recalibration of the fuzzy membership ranges.

## Licence

Code under `code/` is MIT. Data under `data/` is CC BY 4.0.
