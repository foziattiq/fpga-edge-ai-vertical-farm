
"""YOLOv5s DPU latency benchmark for the KR260 (DPUCZDX8G B4096).

Deliberately mirrors bench_yolo.py on the Raspberry Pi: identical letterbox
preprocessing, identical class-wise NMS, identical timing split and CSV layout,
so the two platforms drop into one table. The only difference is where the
convolutions execute - DPU fabric here, ARM CPU there.

NOTE on comparability: the Pi's ONNX graph performs the anchor decode inside
the model, so its 'infer' includes it. The DPU emits the three raw head feature
maps and the decode runs on the ARM cores, so it is counted in 'post' here.
TOTAL latency is therefore the apples-to-apples figure between platforms.

  sudo -E env PATH=$PATH python3 bench_dpu.py --xmodel ~/cotton_yolo_v2.xmodel \
       --images ~/bench_images --duration 120 --label alone
"""
import argparse, csv, glob, json, os, statistics as st, subprocess, time
import numpy as np, cv2, xir, vart

ANCHORS = np.array([[[10, 13], [16, 30], [33, 23]],
                    [[30, 61], [62, 45], [59, 119]],
                    [[116, 90], [156, 198], [373, 326]]], dtype=np.float32)
STRIDES = np.array([8, 16, 32], dtype=np.float32)

def hw():
    def rd(p):
        try:
            return open(p).read().strip()
        except Exception:
            return "n/a"
    out = {}
    for name, path in (("ps_temp_mC", "/sys/class/hwmon/hwmon0/temp1_input"),
                       ("pl_temp_mC", "/sys/class/hwmon/hwmon0/temp3_input")):
        out[name] = rd(path)
    for name, pat in (("volt_uV", "in1_input"), ("curr_uA", "curr1_input"), ("power_uW", "power1_input")):
        hits = glob.glob(f"/sys/class/hwmon/hwmon*/{pat}")
        out[name] = rd(hits[0]) if hits else "n/a"
    return out

def letterbox(im, new=640, color=(114, 114, 114)):
    h, w = im.shape[:2]
    r = min(new / h, new / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    if (nh, nw) != (h, w):
        im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (new - nh) // 2, (new - nw) // 2
    return cv2.copyMakeBorder(im, top, new - nh - top, left, new - nw - left,
                              cv2.BORDER_CONSTANT, value=color)

def nms(boxes, scores, thr):
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]; keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= thr]
    return keep

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def decode(outs, nc, conf_thr):
    """outs: list of three [1,H,W,3*(5+nc)] arrays, order P3,P4,P5."""
    rows = []
    for li, o in enumerate(outs):
        _, H, W, _ = o.shape
        y = sigmoid(o.reshape(H, W, 3, 5 + nc).astype(np.float32))
        obj = y[..., 4]
        m = obj > conf_thr
        if not m.any():
            continue
        gy, gx, ga = np.nonzero(m)
        v = y[gy, gx, ga]
        xy = (v[:, 0:2] * 2 - 0.5 + np.stack([gx, gy], 1)) * STRIDES[li]
        wh = (v[:, 2:4] * 2) ** 2 * ANCHORS[li][ga]
        rows.append(np.concatenate([xy, wh, v[:, 4:5], v[:, 5:]], 1))
    if not rows:
        return 0
    p = np.concatenate(rows, 0)
    sc_all = p[:, 5:] * p[:, 4:5]
    cls, sc = sc_all.argmax(1), sc_all.max(1)
    k = sc > conf_thr
    if not k.any():
        return 0
    p, cls, sc = p[k], cls[k], sc[k]
    b = np.empty((len(p), 4), np.float32)
    b[:, 0] = p[:, 0] - p[:, 2] / 2; b[:, 1] = p[:, 1] - p[:, 3] / 2
    b[:, 2] = p[:, 0] + p[:, 2] / 2; b[:, 3] = p[:, 1] + p[:, 3] / 2
    return sum(len(nms(b[cls == c], sc[cls == c], 0.45)) for c in np.unique(cls))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--xmodel', required=True)
    ap.add_argument('--images', required=True)
    ap.add_argument('--duration', type=float, default=120.0)
    ap.add_argument('--warmup', type=int, default=20)
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--nc', type=int, default=10)
    ap.add_argument('--label', default='dpu')
    ap.add_argument('--outdir', default=os.path.expanduser('~/bench_logs'))
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    from pynq_dpu import DpuOverlay
    ov = DpuOverlay("dpu.bit")

    g = xir.Graph.deserialize(os.path.expanduser(a.xmodel))
    subs = [s for s in g.get_root_subgraph().toposort_child_subgraph()
            if s.has_attr("device") and s.get_attr("device").upper() == "DPU"]
    runner = vart.Runner.create_runner(subs[0], "run")
    it, ot = runner.get_input_tensors(), runner.get_output_tensors()
    shin = tuple(it[0].dims)
    shout = [tuple(t.dims) for t in ot]
    print('input ', shin, it[0].dtype if hasattr(it[0], 'dtype') else '')
    for s in shout:
        print('output', s)

    ifix = it[0].get_attr("fix_point") if it[0].has_attr("fix_point") else 0
    ofix = [t.get_attr("fix_point") if t.has_attr("fix_point") else 0 for t in ot]
    iscale, oscale = 2 ** ifix, [1 / (2 ** f) for f in ofix]
    print('fix_point in', ifix, 'out', ofix)

    files = sorted(sum([glob.glob(os.path.join(os.path.expanduser(a.images), e))
                        for e in ('*.jpg', '*.jpeg', '*.png')], []))
    if not files:
        raise SystemExit(f'no images under {a.images}')

    ibuf = [np.empty(shin, dtype=np.int8, order='C')]
    obuf = [np.empty(s, dtype=np.int8, order='C') for s in shout]

    def one(path):
        t0 = time.perf_counter()
        im = letterbox(cv2.imread(path), shin[1])
        x = (im[:, :, ::-1].astype(np.float32) / 255.0) * iscale
        ibuf[0][0] = np.clip(np.round(x), -128, 127).astype(np.int8)
        t1 = time.perf_counter()
        jid = runner.execute_async(ibuf, obuf)
        runner.wait(jid)
        t2 = time.perf_counter()
        outs = [obuf[i].astype(np.float32) * oscale[i] for i in range(len(obuf))]
        n = decode(outs, a.nc, a.conf)
        t3 = time.perf_counter()
        return (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, n

    for i in range(a.warmup):
        one(files[i % len(files)])

    hw0 = hw()
    rows, i, t0 = [], 0, time.perf_counter()
    while time.perf_counter() - t0 < a.duration:
        pre, dpu, post, n = one(files[i % len(files)])
        rows.append((time.time(), pre, dpu, post, pre + dpu + post, n))
        i += 1
    wall = time.perf_counter() - t0
    hw1 = hw()

    cp = os.path.join(a.outdir, f'dpu_{a.label}.csv')
    with open(cp, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['unix_ts', 'pre_ms', 'dpu_ms', 'post_ms', 'total_ms', 'n_det'])
        w.writerows(rows)

    def s(ix):
        v = sorted(r[ix] for r in rows)
        return {'mean': st.mean(v), 'median': st.median(v),
                'p95': v[int(.95 * (len(v) - 1))], 'p99': v[int(.99 * (len(v) - 1))],
                'min': v[0], 'max': v[-1], 'stdev': st.pstdev(v) if len(v) > 1 else 0.0}

    summ = {'label': a.label, 'platform': 'KR260 DPUCZDX8G_ISA1_B4096',
            'xmodel': os.path.basename(a.xmodel), 'imgsz': shin[1], 'nc': a.nc,
            'frames': len(rows), 'wall_s': round(wall, 2),
            'fps': round(len(rows) / wall, 3),
            'pre_ms': s(1), 'dpu_ms': s(2), 'post_ms': s(3), 'total_ms': s(4),
            'hw_start': hw0, 'hw_end': hw1}
    json.dump(summ, open(os.path.join(a.outdir, f'dpu_{a.label}.json'), 'w'), indent=2)

    print(f"\n=== DPU [{a.label}] {len(rows)} frames in {wall:.1f}s -> {summ['fps']:.2f} FPS")
    for k in ('pre_ms', 'dpu_ms', 'post_ms', 'total_ms'):
        d = summ[k]
        print(f"  {k:9s} mean {d['mean']:8.3f}  med {d['median']:8.3f}  "
              f"p95 {d['p95']:8.3f}  max {d['max']:8.3f}")
    print(f"  PS temp {hw0['ps_temp_mC']} -> {hw1['ps_temp_mC']} mC | "
          f"power {hw0['power_uW']} -> {hw1['power_uW']} uW")
    print(f"  csv: {cp}")

if __name__ == '__main__':
    main()
