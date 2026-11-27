
"""YOLOv5s ONNX Runtime latency benchmark (CPU host: Raspberry Pi, laptop, etc).

Mirrors the KR260 deployment pipeline: letterbox to 640x640, BGR->RGB, /255,
NCHW float32; postprocess = objectness filter + class-wise NMS in NumPy.

  python bench_yolo.py --model ~/best.onnx --images ~/bench_images \
         --duration 120 --threads 4 --label yolo_alone
"""
import argparse, csv, glob, json, os, statistics as st, subprocess, time
import numpy as np, cv2, onnxruntime as ort

def hw():
    def sh(c):
        try:
            return subprocess.run(c, shell=True, capture_output=True, text=True,
                                  timeout=5).stdout.strip()
        except Exception:
            return "n/a"
    return {"temp": sh("vcgencmd measure_temp"),
            "throttled": sh("vcgencmd get_throttled"),
            "freq_khz": sh("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")}

def letterbox(im, new=640, color=(114, 114, 114)):
    h, w = im.shape[:2]
    r = min(new / h, new / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    if (nh, nw) != (h, w):
        im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top = (new - nh) // 2
    left = (new - nw) // 2
    return cv2.copyMakeBorder(im, top, new - nh - top, left, new - nw - left,
                              cv2.BORDER_CONSTANT, value=color)

def xywh2xyxy(x):
    y = np.empty_like(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y

def nms(boxes, scores, thr):
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= thr]
    return keep

def postprocess(pred, conf=0.25, iou=0.45):
    p = pred[0]
    p = p[p[:, 4] > conf]
    if not len(p):
        return 0
    sc_all = p[:, 5:] * p[:, 4:5]
    cls, sc = sc_all.argmax(1), sc_all.max(1)
    m = sc > conf
    p, cls, sc = p[m], cls[m], sc[m]
    if not len(p):
        return 0
    boxes = xywh2xyxy(p[:, :4])
    return sum(len(nms(boxes[cls == c], sc[cls == c], iou)) for c in np.unique(cls))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--duration", type=float, default=120.0, help="seconds of timed run")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--label", default="yolo")
    ap.add_argument("--outdir", default=os.path.expanduser("~/bench_logs"))
    a = ap.parse_args()

    os.makedirs(a.outdir, exist_ok=True)
    files = sorted(sum([glob.glob(os.path.join(os.path.expanduser(a.images), e))
                        for e in ("*.jpg", "*.jpeg", "*.png")], []))
    if not files:
        raise SystemExit(f"no images under {a.images}")

    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(os.path.expanduser(a.model), so,
                                providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name

    def one(path):
        t0 = time.perf_counter()
        im = cv2.imread(path)
        im = letterbox(im, a.imgsz)
        x = im[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        x = np.ascontiguousarray(x)
        t1 = time.perf_counter()
        out = sess.run(None, {iname: x})[0]
        t2 = time.perf_counter()
        n = postprocess(out, a.conf, a.iou)
        t3 = time.perf_counter()
        return (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, n

    for i in range(a.warmup):
        one(files[i % len(files)])

    hw0 = hw()
    rows, i, t_start = [], 0, time.perf_counter()
    while time.perf_counter() - t_start < a.duration:
        pre, inf, post, n = one(files[i % len(files)])
        rows.append((time.time(), pre, inf, post, pre + inf + post, n))
        i += 1
    wall = time.perf_counter() - t_start
    hw1 = hw()

    csv_path = os.path.join(a.outdir, f"yolo_{a.label}.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["unix_ts", "pre_ms", "infer_ms", "post_ms", "total_ms", "n_det"])
        w.writerows(rows)

    def s(idx):
        v = sorted(r[idx] for r in rows)
        return {"mean": st.mean(v), "median": st.median(v),
                "p95": v[int(.95 * (len(v) - 1))], "p99": v[int(.99 * (len(v) - 1))],
                "min": v[0], "max": v[-1],
                "stdev": st.pstdev(v) if len(v) > 1 else 0.0}

    summ = {"label": a.label, "platform": os.uname().machine, "threads": a.threads,
            "model": os.path.basename(a.model), "imgsz": a.imgsz,
            "frames": len(rows), "wall_s": round(wall, 2),
            "fps": round(len(rows) / wall, 3),
            "pre_ms": s(1), "infer_ms": s(2), "post_ms": s(3), "total_ms": s(4),
            "hw_start": hw0, "hw_end": hw1}
    with open(os.path.join(a.outdir, f"yolo_{a.label}.json"), "w") as f:
        json.dump(summ, f, indent=2)

    print(f"\n=== YOLO [{a.label}] {len(rows)} frames in {wall:.1f}s "
          f"-> {summ['fps']:.2f} FPS ({a.threads} threads)")
    for k in ("pre_ms", "infer_ms", "post_ms", "total_ms"):
        d = summ[k]
        print(f"  {k:9s} mean {d['mean']:7.2f}  med {d['median']:7.2f}  "
              f"p95 {d['p95']:7.2f}  max {d['max']:7.2f}")
    print(f"  thermal start {hw0['temp']} {hw0['throttled']} -> end {hw1['temp']} {hw1['throttled']}")
    if hw1["throttled"] not in ("throttled=0x0", "n/a"):
        print("  *** THROTTLED - this run is NOT valid for publication ***")
    print(f"  csv: {csv_path}")

if __name__ == "__main__":
    main()
