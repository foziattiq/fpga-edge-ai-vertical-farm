import argparse, glob, json, os
import numpy as np
import pandas as pd

NAMES = ["Aphids", "Armyworm", "Bacterial Blight", "Fusarium Wilt", "Grey Mildew",
         "Healthy", "Leaf Curl", "Leaf Spot", "Powdery Mildew", "Whitefly"]
HEALTHY = 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="data/hardware_in_the_loop")
    ap.add_argument("--labels", default="data/insitu_images/labels")
    ap.add_argument("--out")
    a = ap.parse_args()
    ctl = pd.concat([pd.read_csv(p, parse_dates=["ts"]) for p in sorted(glob.glob(os.path.join(a.logs, "control_*.csv")))])
    ctl = ctl.sort_values("ts", kind="stable").reset_index(drop=True)
    det = pd.read_csv(os.path.join(a.logs, "detections.csv"), parse_dates=["ts"])
    labels = {os.path.basename(p)[:-4] + ".jpg": {int(l.split()[0]) for l in open(p) if l.strip()}
              for p in glob.glob(os.path.join(a.labels, "*.txt"))}
    quiet = ctl[ctl.threat_used == 0].groupby("humidity").fan_rest_s.max()
    sw = ctl.switched.fillna("")
    end = det.ts.max()
    rows = []
    for _, r in ctl[sw.str.contains("fan:OFF")].iterrows():
        shown = det[det.ts <= r.ts]
        if not len(shown) or r.ts > end + pd.Timedelta(seconds=5):
            continue
        photo = shown.photo.iloc[-1]
        rows.append(dict(ts=r.ts, photo=photo, rh=r.humidity, threat=r.threat_used, label=r.vision_label,
                         rest_min=r.fan_rest_s / 60,
                         humidity_only_min=float(np.interp(r.humidity, quiet.index, quiet)) / 60,
                         labeled=bool(labels[photo] - {HEALTHY})))
    d = pd.DataFrame(rows)
    d["shortened"] = d.threat > 0
    hours = (end - ctl.ts.min()).total_seconds() / 3600
    print(f"{hours:.2f} h, {len(d)} fan decisions, {d.photo.nunique()} images")
    print(d.groupby(["shortened", "labeled"]).agg(decisions=("ts", "size"), images=("photo", "nunique"),
                                                    rest_min=("rest_min", "min"), rest_max=("rest_min", "max")).round(2))
    s = d[d.shortened]
    print(f"mean cut {(s.humidity_only_min - s.rest_min).mean():.2f} min; "
          f"false share of all {100 * (~s.labeled).sum() / len(d):.1f}%, of shortened {100 * (~s.labeled).mean():.0f}%")
    fc = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(os.path.join(a.logs, "forecast_*.csv")))])
    fc = fc[(fc.status == "ok") & (pd.to_datetime(fc.issued) <= end)]
    print(f"{len(fc)} forecasts, median {fc.inference_ms.median():.1f} ms")
    if a.out:
        d.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
