
"""Mamdani fuzzy inference benchmark.

Imports build() from the deployed fuzzy_controller_v2.py when it is present, so
the benchmarked rule base is byte-identical to the one running on the KR260.
Falls back to an embedded replica only if that file is absent (it will say so).

  python bench_fuzzy.py --duration 120 --label fuzzy_alone
"""
import argparse, csv, json, os, statistics as st, subprocess, sys, time
import numpy as np

def hw():
    def sh(c):
        try:
            return subprocess.run(c, shell=True, capture_output=True, text=True,
                                  timeout=5).stdout.strip()
        except Exception:
            return "n/a"
    return {"temp": sh("vcgencmd measure_temp"), "throttled": sh("vcgencmd get_throttled")}

def load_build(path):
    src = os.path.expanduser(path)
    if os.path.exists(src):
        sys.path.insert(0, os.path.dirname(os.path.abspath(src)))
        mod = __import__(os.path.splitext(os.path.basename(src))[0])
        return mod.build, "deployed fuzzy_controller_v2.build()"
    import skfuzzy as fuzz
    from skfuzzy import control as ctrl

    def build():
        hum = ctrl.Antecedent(np.arange(0, 101, 1), "humidity")
        thr = ctrl.Antecedent(np.arange(0, 101, 1), "yolo_threat")
        frest = ctrl.Consequent(np.arange(1, 11, 1), "fan_rest")
        hum["dry"] = fuzz.trapmf(hum.universe, [0, 0, 30, 50])
        hum["optimal"] = fuzz.trimf(hum.universe, [40, 55, 70])
        hum["wet"] = fuzz.trapmf(hum.universe, [60, 80, 100, 100])
        thr["safe"] = fuzz.trapmf(thr.universe, [0, 0, 10, 30])
        thr["danger"] = fuzz.trapmf(thr.universe, [20, 60, 100, 100])
        frest["short"] = fuzz.trimf(frest.universe, [1, 3, 5])
        frest["normal"] = fuzz.trimf(frest.universe, [4, 5, 7])
        frest["long"] = fuzz.trimf(frest.universe, [6, 8, 10])
        fan = ctrl.ControlSystemSimulation(ctrl.ControlSystem([
            ctrl.Rule(hum["wet"] | thr["danger"], frest["short"]),
            ctrl.Rule(hum["optimal"] & thr["safe"], frest["normal"]),
            ctrl.Rule(hum["dry"] & thr["safe"], frest["long"])]))
        wt = ctrl.Antecedent(np.arange(0, 51, 1), "water_t")
        prest = ctrl.Consequent(np.arange(5, 46, 1), "pump_rest")
        wt["cold"] = fuzz.trimf(wt.universe, [0, 0, 20])
        wt["optimal"] = fuzz.trimf(wt.universe, [18, 22, 26])
        wt["hot"] = fuzz.trapmf(wt.universe, [24, 30, 50, 50])
        prest["short"] = fuzz.trimf(prest.universe, [5, 5, 15])
        prest["medium"] = fuzz.trimf(prest.universe, [10, 20, 30])
        prest["long"] = fuzz.trimf(prest.universe, [25, 45, 45])
        pump = ctrl.ControlSystemSimulation(ctrl.ControlSystem([
            ctrl.Rule(wt["hot"], prest["short"]),
            ctrl.Rule(wt["optimal"], prest["medium"]),
            ctrl.Rule(wt["cold"], prest["long"])]))
        return fan, pump, (hum, thr, frest, wt, prest)
    return build, "EMBEDDED REPLICA (deployed file not found)"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", default="~/fuzzy_controller_v2.py")
    ap.add_argument("--duration", type=float, default=120.0)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--period", type=float, default=0.0,
                    help="0 = back-to-back; use 5 to mirror the real control cycle")
    ap.add_argument("--label", default="fuzzy")
    ap.add_argument("--outdir", default=os.path.expanduser("~/bench_logs"))
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    build, provenance = load_build(a.controller)
    print("rule base:", provenance)
    fan_sim, pump_sim, _ = build()
    rng = np.random.default_rng(0)

    def cycle():
        fan_sim.input["humidity"] = float(rng.uniform(20, 95))
        fan_sim.input["yolo_threat"] = float(rng.uniform(0, 100))
        fan_sim.compute()
        _ = fan_sim.output["fan_rest"]
        pump_sim.input["water_t"] = float(rng.uniform(10, 40))
        pump_sim.compute()
        _ = pump_sim.output["pump_rest"]

    for _ in range(a.warmup):
        cycle()

    hw0 = hw()
    rows, t_start = [], time.perf_counter()
    while time.perf_counter() - t_start < a.duration:
        t0 = time.perf_counter(); cycle(); t1 = time.perf_counter()
        rows.append((time.time(), (t1 - t0) * 1e3))
        if a.period:
            time.sleep(max(0.0, a.period - (t1 - t0)))
    wall = time.perf_counter() - t_start
    hw1 = hw()

    csv_path = os.path.join(a.outdir, f"fuzzy_{a.label}.csv")
    with open(csv_path, "w", newline="") as f:
        cw = csv.writer(f); cw.writerow(["unix_ts", "cycle_ms"]); cw.writerows(rows)

    v = sorted(r[1] for r in rows)
    summ = {"label": a.label, "platform": os.uname().machine, "rule_base": provenance,
            "cycles": len(rows), "wall_s": round(wall, 2),
            "cycle_ms": {"mean": st.mean(v), "median": st.median(v),
                         "p95": v[int(.95 * (len(v) - 1))], "min": v[0], "max": v[-1],
                         "stdev": st.pstdev(v) if len(v) > 1 else 0.0},
            "hw_start": hw0, "hw_end": hw1}
    with open(os.path.join(a.outdir, f"fuzzy_{a.label}.json"), "w") as f:
        json.dump(summ, f, indent=2)

    d = summ["cycle_ms"]
    print(f"\n=== FUZZY [{a.label}] {len(rows)} cycles in {wall:.1f}s")
    print(f"  cycle_ms  mean {d['mean']:7.3f}  med {d['median']:7.3f}  "
          f"p95 {d['p95']:7.3f}  max {d['max']:7.3f}")
    print(f"  thermal {hw0['temp']} -> {hw1['temp']} | {hw1['throttled']}")
    print(f"  csv: {csv_path}")

if __name__ == "__main__":
    main()
