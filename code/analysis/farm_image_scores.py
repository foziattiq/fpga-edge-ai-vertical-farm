import argparse, glob, json, os
import numpy as np

NAMES = ["Aphids", "Armyworm", "Bacterial Blight", "Fusarium Wilt", "Grey Mildew",
         "Healthy", "Leaf Curl", "Leaf Spot", "Powdery Mildew", "Whitefly"]
HEALTHY = 5


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / 2 / n) / (1 + z * z / n)
    h = z * (p * (1 - p) / n + z * z / 4 / n / n) ** 0.5 / (1 + z * z / n)
    return 100 * (c - h), 100 * (c + h)


def load_labels(folder, size=640):
    out = {}
    for path in sorted(glob.glob(os.path.join(folder, "*.txt"))):
        rows = [list(map(float, l.split()[:5])) for l in open(path) if l.strip()]
        g = np.array(rows).reshape(-1, 5)
        box = np.c_[(g[:, 1:3] - g[:, 3:] / 2) * size, (g[:, 1:3] + g[:, 3:] / 2) * size, g[:, 0]]
        out[os.path.basename(path)[:-4] + ".jpg"] = box
    return out


def iou(a, b):
    tl = np.maximum(a[:2], b[:, :2])
    br = np.minimum(a[2:4], b[:, 2:4])
    inter = np.clip(br - tl, 0, None).prod(1)
    return inter / ((a[2:4] - a[:2]).prod() + (b[:, 2:4] - b[:, :2]).prod(1) - inter + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="data/platform/dpu_preds_farm.json")
    ap.add_argument("--labels", default="data/insitu_images/labels")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--iou", type=float, default=0.5)
    a = ap.parse_args()
    truth = load_labels(a.labels)
    preds = {f: np.array(d, float).reshape(-1, 6) for f, d in json.load(open(a.preds))["preds"].items()}
    assert set(preds) == set(truth)
    kept = {f: d[d[:, 4] >= a.conf] for f, d in preds.items()}
    print(f"{len(truth)} images, {sum(map(len, truth.values()))} labels, "
          f"{sum(map(len, kept.values()))} detections on {sum(len(d) > 0 for d in kept.values())} images at {a.conf}")
    print(f"{'class':18s}{'labeled':>8s}{'detected':>9s}{'correct':>8s}{'FP':>5s}{'FN':>5s}")
    for c, name in enumerate(NAMES):
        t = {f for f, g in truth.items() if (g[:, 4] == c).any()}
        p = {f for f, d in kept.items() if (d[:, 5] == c).any()}
        if t or p:
            print(f"{name:18s}{len(t):8d}{len(p):9d}{len(t & p):8d}{len(p - t):5d}{len(t - p):5d}")
    t = {f for f, g in truth.items() if (g[:, 4] != HEALTHY).any()}
    p = {f for f, d in kept.items() if (d[:, 5] != HEALTHY).any()}
    print(f"{'Any pest/disease':18s}{len(t):8d}{len(p):9d}{len(t & p):8d}{len(p - t):5d}{len(t - p):5d}")
    print("missed %.1f%% (95%% CI %.0f-%.0f), false %.1f%% (95%% CI %.0f-%.0f)" % (
        100 * len(t - p) / len(t), *wilson(len(t - p), len(t)),
        100 * len(p - t) / (len(truth) - len(t)), *wilson(len(p - t), len(truth) - len(t))))
    hit = 0
    for f, d in kept.items():
        used = set()
        for r in d[d[:, 4].argsort()[::-1]]:
            g = truth[f]
            if not len(g):
                continue
            v = iou(r, g)
            for j in v.argsort()[::-1]:
                if v[j] >= a.iou and j not in used and g[j, 4] == r[5]:
                    used.add(j)
                    hit += 1
                    break
    print(f"boxes matched to a label of the same class at IoU {a.iou}: {hit}")


if __name__ == "__main__":
    main()
