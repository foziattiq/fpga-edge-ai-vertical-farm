"""Vitis AI PTQ for the LeakyReLU YOLOv5s deployment model (KR260, DPUCZDX8G B4096).

Changes vs the 2026-04 flow, each answering a review point:
  * calibration set 101 -> --calib_num (default 500) images
  * letterbox preprocessing, matching training (was a stretch Resize -> mismatch)
  * NO post-hoc SiLU->LeakyReLU swap. The model is natively trained with
    LeakyReLU, so the deployed graph is the graph that was trained. The script
    ASSERTS this and refuses to run otherwise.
  * writes a provenance log next to the outputs

  calib:  python quantize_yolo_v2.py --quant_mode calib --weights ... --calib_dir ... --data_yaml ...
  test :  python quantize_yolo_v2.py --quant_mode test  --weights ... --calib_dir ... --data_yaml ...
"""
import argparse, json, os, pathlib, sys, time, types
import numpy as np
import torch, yaml, cv2
from torch.utils.data import DataLoader, Dataset
from pytorch_nndct.apis import torch_quantizer

sys.path.append('/workspace')
from models.yolo import Model

pathlib.WindowsPath = pathlib.PosixPath

def letterbox(im, new=640, color=(114, 114, 114)):
    """Identical to the training/val preprocessing. Stretching here would
    calibrate the quantiser on a distribution the model never sees."""
    h, w = im.shape[:2]
    r = min(new / h, new / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    if (nh, nw) != (h, w):
        im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (new - nh) // 2, (new - nw) // 2
    return cv2.copyMakeBorder(im, top, new - nh - top, left, new - nw - left,
                              cv2.BORDER_CONSTANT, value=color)

class CalibDataset(Dataset):
    def __init__(self, img_dir, img_size=640, limit=None, seed=0):
        exts = ('.jpg', '.jpeg', '.png')
        paths = sorted(os.path.join(img_dir, f) for f in os.listdir(img_dir)
                       if f.lower().endswith(exts))
        if limit and len(paths) > limit:
            rng = np.random.default_rng(seed)
            paths = [paths[i] for i in sorted(rng.choice(len(paths), limit, replace=False))]
        self.paths, self.img_size = paths, img_size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = cv2.imread(self.paths[i])
        im = letterbox(im, self.img_size)
        x = im[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        return torch.from_numpy(np.ascontiguousarray(x))

def patched_detect_forward(self, x):
    """Return the three raw head convolutions. The anchor decode in Detect is
    not DPU-mappable; it runs on the ARM cores alongside NMS."""
    return (self.m[0](x[0]), self.m[1](x[1]), self.m[2](x[2]))

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--quant_mode', choices=['calib', 'test'], required=True)
    p.add_argument('--build_dir', default='/workspace/quantized_v2')
    p.add_argument('--calib_dir', required=True)
    p.add_argument('--model_cfg', default='/workspace/models/yolov5s.yaml')
    p.add_argument('--weights', required=True)
    p.add_argument('--data_yaml', required=True)
    p.add_argument('--img_size', type=int, default=640)
    p.add_argument('--calib_num', type=int, default=500)
    a = p.parse_args()

    device = torch.device('cpu')
    nc = yaml.safe_load(open(a.data_yaml))['nc']
    print(f'classes: {nc}')

    model = Model(a.model_cfg, ch=3, nc=nc, anchors=None)
    ckpt = torch.load(a.weights, map_location=device)
    sd = ckpt['model'].float().state_dict() if 'model' in ckpt else ckpt
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f'WARNING state_dict missing={len(missing)} unexpected={len(unexpected)}')
    model.eval()

    acts = {}
    for m in model.modules():
        n = type(m).__name__
        if n in ('SiLU', 'LeakyReLU', 'ReLU', 'Hardswish', 'Mish'):
            acts[n] = acts.get(n, 0) + 1
    print('activations in graph:', acts)
    if acts.get('SiLU'):
        sys.exit('ERROR SiLU found. models/common.py must set '
                 'default_act = nn.LeakyReLU(0.1) BEFORE the model is built. '
                 'Swapping activations after training is what the previous flow '
                 'did; it deploys a network that was never trained.')
    if not acts.get('LeakyReLU'):
        sys.exit('ERROR no LeakyReLU found - wrong common.py or wrong weights.')

    detect = model.model[-1]
    detect.forward = types.MethodType(patched_detect_forward, detect)

    os.makedirs(a.build_dir, exist_ok=True)
    dummy = torch.randn(1, 3, a.img_size, a.img_size)
    quantizer = torch_quantizer(a.quant_mode, model, (dummy), output_dir=a.build_dir)
    qmodel = quantizer.quant_model

    if a.quant_mode == 'calib':
        ds = CalibDataset(a.calib_dir, a.img_size, limit=a.calib_num)
        print(f'calibrating on {len(ds)} images (letterbox {a.img_size})')
        t0 = time.time()
        with torch.no_grad():
            for i, images in enumerate(DataLoader(ds, batch_size=1, shuffle=False)):
                qmodel(images)
                if i % 50 == 0:
                    print(f'  {i}/{len(ds)}  ({time.time()-t0:.0f}s)')
        quantizer.export_quant_config()
        json.dump({'calib_images': len(ds), 'img_size': a.img_size,
                   'preprocess': 'letterbox', 'activations': acts,
                   'weights': os.path.basename(a.weights), 'nc': nc,
                   'calib_dir': a.calib_dir,
                   'elapsed_s': round(time.time() - t0, 1)},
                  open(os.path.join(a.build_dir, 'calib_provenance.json'), 'w'), indent=2)
        print(f'calibration done in {time.time()-t0:.0f}s -> {a.build_dir}')
    else:
        with torch.no_grad():
            qmodel(dummy)
        quantizer.export_xmodel(deploy_check=False, output_dir=a.build_dir)
        print(f'xmodel exported -> {a.build_dir}')

if __name__ == '__main__':
    main()
