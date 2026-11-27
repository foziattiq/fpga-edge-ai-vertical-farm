
"""NumPy GRU forecast-stage benchmark. Same forward pass as gru_forecast_service.py.

  python bench_gru.py --model-dir ~/deploy --duration 120 --label gru_alone
"""
import argparse, csv, json, os, statistics as st, subprocess, time
import numpy as np

def hw():
    def sh(c):
        try:
            return subprocess.run(c, shell=True, capture_output=True, text=True,
                                  timeout=5).stdout.strip()
        except Exception:
            return "n/a"
    return {"temp": sh("vcgencmd measure_temp"), "throttled": sh("vcgencmd get_throttled")}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.path.expanduser("~/deploy"))
    ap.add_argument("--duration", type=float, default=120.0)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--period", type=float, default=0.0,
                    help="seconds between calls; 0 = back-to-back (stress). "
                         "Use 300 to mirror the real 5-minute duty cycle.")
    ap.add_argument("--label", default="gru")
    ap.add_argument("--outdir", default=os.path.expanduser("~/bench_logs"))
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    md = os.path.expanduser(a.model_dir)
    meta = json.load(open(os.path.join(md, "air_gru_meta.json")))
    w = np.load(os.path.join(md, "air_gru.npz"))
    W, U, B, Wd, Bd = w["W"], w["U"], w["B"], w["Wd"], w["Bd"]
    UNITS = meta["units"]
    RESET_AFTER = meta.get("reset_after", True)
    LOOK, FEATS = meta["look"], meta["feats"]

    def gru_forward(x):
        sig = lambda z: 1.0 / (1.0 + np.exp(-z))
        b_in, b_rec = (B[0], B[1]) if B.ndim == 2 else (B, np.zeros_like(B))
        h = np.zeros(UNITS)
        for t in range(x.shape[0]):
            xz = x[t] @ W + b_in
            if RESET_AFTER:
                hz = h @ U + b_rec
                z = sig(xz[:UNITS] + hz[:UNITS])
                r = sig(xz[UNITS:2 * UNITS] + hz[UNITS:2 * UNITS])
                hh = np.tanh(xz[2 * UNITS:] + r * hz[2 * UNITS:])
            else:
                z = sig(xz[:UNITS] + h @ U[:, :UNITS] + b_rec[:UNITS])
                r = sig(xz[UNITS:2 * UNITS] + h @ U[:, UNITS:2 * UNITS] + b_rec[UNITS:2 * UNITS])
                hh = np.tanh(xz[2 * UNITS:] + (r * h) @ U[:, 2 * UNITS:] + b_rec[2 * UNITS:])
            h = z * h + (1 - z) * hh
        return h @ Wd + Bd

    rng = np.random.default_rng(0)
    make = lambda: rng.random((LOOK, len(FEATS)))

    for _ in range(a.warmup):
        gru_forward(make())

    hw0 = hw()
    rows, t_start = [], time.perf_counter()
    while time.perf_counter() - t_start < a.duration:
        x = make()
        t0 = time.perf_counter()
        gru_forward(x)
        t1 = time.perf_counter()
        rows.append((time.time(), (t1 - t0) * 1e3))
        if a.period:
            time.sleep(max(0.0, a.period - (t1 - t0)))
    wall = time.perf_counter() - t_start
    hw1 = hw()

    csv_path = os.path.join(a.outdir, f"gru_{a.label}.csv")
    with open(csv_path, "w", newline="") as f:
        cw = csv.writer(f); cw.writerow(["unix_ts", "infer_ms"]); cw.writerows(rows)

    v = sorted(r[1] for r in rows)
    summ = {"label": a.label, "platform": os.uname().machine,
            "units": UNITS, "look": LOOK, "feats": FEATS,
            "calls": len(rows), "wall_s": round(wall, 2),
            "infer_ms": {"mean": st.mean(v), "median": st.median(v),
                         "p95": v[int(.95 * (len(v) - 1))], "min": v[0], "max": v[-1],
                         "stdev": st.pstdev(v) if len(v) > 1 else 0.0},
            "hw_start": hw0, "hw_end": hw1}
    with open(os.path.join(a.outdir, f"gru_{a.label}.json"), "w") as f:
        json.dump(summ, f, indent=2)

    d = summ["infer_ms"]
    print(f"\n=== GRU-{UNITS} [{a.label}] {len(rows)} calls in {wall:.1f}s")
    print(f"  infer_ms  mean {d['mean']:7.3f}  med {d['median']:7.3f}  "
          f"p95 {d['p95']:7.3f}  max {d['max']:7.3f}")
    print(f"  thermal {hw0['temp']} -> {hw1['temp']} | {hw1['throttled']}")
    print(f"  csv: {csv_path}")

if __name__ == "__main__":
    main()
