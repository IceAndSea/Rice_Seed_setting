"""Evaluate full-image BiSSR-Net oriented detections without retraining.

Run from the root of IceAndSea/Rice_Seed_setting (base commit a587119).
Use its bundled ultralytics package and the paired DEA_ori model. Place this
script and BiSSR-Net_best.pt at the repository root. The CPU smoke test used
Python 3.13, torch 2.7.1, torchvision 0.22.1, sahi 0.11.36, NumPy 2.2.6,
OpenCV 4.13 and Shapely 2.1.2. Use a fresh prediction directory for each run.

Infer and score all 50 pairs (replace cpu with 0 for the first CUDA device):
    python eval_map.py --infer --weights BiSSR-Net_best.pt --img_dir images --slice-conf 0.001 --conf 0.20 --pred_dir runs/val_bissr --gt_dir labels --expected-pairs 50 --device cpu

Score existing predictions without loading a checkpoint:
    python eval_map.py --pred_dir runs/val_bissr --gt_dir labels

The inference option invokes the local val_bissr.py. In a587119 the OBB
predictor can return a pair of result lists, while the prediction loop expects
one list. Both views share the same detections. The adapter passes the first
(reflective) list to that loop without changing the boxes, classes or scores.
It does not edit any repository files. The checkpoint requires trusted input.

The slice score threshold is 0.001. Only detections scoring at least 0.20
after merging are exported for both AP and SSR. With --infer, the defaults
are --slice-conf 0.001 and --conf 0.20.
Each image pair has a reflective image (sample-1) and a transmissive image
(sample-2). The final shared annotation file for the pair is sample-1.txt.
Put only the test annotations in labels. No label union is required.

Each reference row is class x1 y1 x2 y2 x3 y3 x4 y4. A prediction row adds
confidence at the end. Use full-image coordinates normalized by width and
height, with 0 = unfilled and 1 = filled. The benchmark converts normalized
coordinates to a common 1024-unit frame before fitting oriented boxes.
The class-wise greedy ProbIoU matches feed Ultralytics ap_per_class.
The report is saved to <pred_dir>/eval_map.json unless --out is supplied.

Manuscript reference values for comparison only (50 mixed test pairs):
9,979 predictions, 9,668 references, mAP@0.5 = 0.88293,
mAP@0.5:0.95 = 0.78576, AP75 = 0.87892. All outputs are computed from files.

Checkpoint provenance (SHA-256)
  Training archive: 55a01a636bd271505a293204d15105e99382e26894e080821a63a45863ac2181
  Public archive:   7ba43f324eddd6cdd79dd0f549a3987d4872817c4807d52c598dcd8922247e26
The export replaces absolute configuration paths with repository-relative
paths and maps the paired fusion modules to DEA_ori (first branch rgb -> r,
second branch ir -> t). All tensor storage records retain their original bytes.
"""
import argparse
import sys
from unittest.mock import patch
import json
from pathlib import Path

import numpy as np
import torch


def _poly2xywhr(polys):
    from ultralytics.utils.ops import xyxyxyxy2xywhr
    return xyxyxyxy2xywhr(polys)


def read_boxes(path, columns):
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != columns:
            raise ValueError(f"{path}:{i}: expected {columns} fields, found {len(fields)}")
        row = [float(v) for v in fields]
        if not np.isfinite(row).all() or row[0] not in (0, 1):
            raise ValueError(f"{path}:{i}: invalid value or unknown class")
        if columns == 10 and not 0 <= row[-1] <= 1:
            raise ValueError(f"{path}:{i}: confidence must be between 0 and 1")
        if max(abs(v) for v in row[1:9]) > 1.5:
            raise ValueError(f"{path}:{i}: expected normalized full-image coordinates")
        rows.append(row)
    return torch.tensor(rows, dtype=torch.float32).reshape(-1, columns)


def load_pred(path, conf_floor, imgsz):
    d = read_boxes(path, 10)
    d = d[d[:, 9] >= conf_floor]
    boxes = _poly2xywhr(d[:, 1:9] * imgsz) if len(d) else torch.zeros((0, 5))
    return d[:, 0], boxes, d[:, 9]


def load_gt(path, imgsz):
    d = read_boxes(path, 9)
    boxes = _poly2xywhr(d[:, 1:9] * imgsz) if len(d) else torch.zeros((0, 5))
    return d[:, 0], boxes


def correct_matrix(gt_xywhr, gt_cls, pred_xywhr, pred_cls, iouv):
    """Ultralytics-style greedy matching -> (K, T) bool 'correct' matrix."""
    from ultralytics.utils.metrics import batch_probiou

    K, T = len(pred_xywhr), len(iouv)
    correct = np.zeros((K, T), dtype=bool)
    if K == 0 or len(gt_xywhr) == 0:
        return correct
    iou = batch_probiou(pred_xywhr, gt_xywhr).numpy()
    iou = np.where(np.asarray(pred_cls)[:, None] == np.asarray(gt_cls)[None, :], iou, 0.0)
    pr_idx, gt_idx = np.nonzero(iou)
    if len(pr_idx) == 0:
        return correct
    vals = iou[pr_idx, gt_idx]
    seen_p, seen_g = set(), set()
    for k in np.argsort(-vals):
        p_, g_ = int(pr_idx[k]), int(gt_idx[k])
        if p_ in seen_p or g_ in seen_g:
            continue
        seen_p.add(p_)
        seen_g.add(g_)
        correct[p_, iouv <= vals[k]] = True
    return correct


def infer(args, gt_files):
    """Use the existing paired inference pipeline with a scoped result adapter."""
    if not args.img_dir or not Path(args.img_dir).is_dir():
        raise SystemExit("--infer requires --img_dir pointing to the paired images")
    if not Path(args.weights).is_file():
        raise SystemExit(f"checkpoint not found: {args.weights}")
    if not 0 <= args.slice_conf <= args.conf <= 1:
        raise SystemExit("require 0 <= --slice-conf <= --conf <= 1")
    if any(Path(args.pred_dir).glob("*.txt")):
        raise SystemExit("choose a fresh --pred_dir for inference to avoid mixing runs")
    import val_bissr
    from ultralytics.models.yolo.obb.predict import OBBPredictor

    images = [Path(s) for s in val_bissr.collect_rgb_images(args.img_dir)]
    if len(images) != len(gt_files) or {p.stem for p in images} != {p.stem for p in gt_files}:
        raise SystemExit("each reflective image must have exactly one matching reference file")
    for path in images:
        partner = val_bissr.rgb_to_t_path(str(path))
        if not partner or not Path(partner).is_file():
            raise SystemExit(f"missing transmissive partner for {path.name}")

    original = OBBPredictor.construct_results

    def paired_results(self, *items, **kwargs):
        results = original(self, *items, **kwargs)
        if isinstance(results, tuple) and len(results) == 2 and all(
            isinstance(view, list) for view in results
        ):
            reflective, transmissive = results
            if len(reflective) != len(transmissive):
                raise RuntimeError("unequal numbers of view results")
            for left, right in zip(reflective, transmissive):
                if not torch.equal(left.obb.data, right.obb.data):
                    raise RuntimeError("the two views returned different detections")
            return reflective
        return results

    argv = [
        "val_bissr.py", "--weights", args.weights, "--img_dir", args.img_dir,
        "--slice-conf", str(args.slice_conf), "--conf", str(args.conf),
        "--output", args.pred_dir, "--device", args.device,
    ]
    with patch.object(OBBPredictor, "construct_results", paired_results), patch.object(sys, "argv", argv):
        val_bissr.main()


def main():
    ap = argparse.ArgumentParser(description="OBB mAP evaluation for BiSSR-Net")
    ap.add_argument("--infer", action="store_true", help="run paired inference before scoring")
    ap.add_argument("--weights", default="BiSSR-Net_best.pt", help="trusted paired model for --infer")
    ap.add_argument("--img_dir", help="directory containing both views for --infer")
    ap.add_argument("--device", default="cpu", help="inference device, cpu or CUDA index")
    ap.add_argument("--slice-conf", type=float, default=0.001, help="collection threshold for --infer")
    ap.add_argument("--conf", type=float, default=0.20, help="post-merge threshold for --infer")
    ap.add_argument("--pred_dir", required=True,
                    help="directory of prediction .txt files written by val_bissr.py")
    ap.add_argument("--gt_dir", required=True,
                    help="directory of final shared full-image OBB .txt files")
    ap.add_argument("--out", default=None, help="output JSON path (default: <pred_dir>/eval_map.json)")
    ap.add_argument("--conf-floor", type=float, default=0.0,
                    help="post-hoc confidence floor on predictions (0 = keep every box as written)")
    ap.add_argument("--imgsz", type=float, default=1024,
                    help="common scale applied to both normalised predictions and GT")
    ap.add_argument("--expected-pairs", type=int, help="optional check on the number of test pairs")
    args = ap.parse_args()

    if not 0 <= args.conf_floor <= 1 or not 0 < args.imgsz < float("inf"):
        ap.error("use a confidence floor in [0, 1] and a positive finite coordinate scale")
    if not hasattr(np, "trapz"):
        ap.error("the bundled AP scorer requires numpy.trapz, e.g. NumPy 2.2.6")
    from ultralytics.utils.metrics import ap_per_class

    iouv = np.arange(0.5, 1.0, 0.05)
    gt_files = sorted(Path(args.gt_dir).glob("*.txt"))
    if not gt_files:
        raise SystemExit(f"no GT .txt files found in {args.gt_dir}")

    if args.expected_pairs is not None and len(gt_files) != args.expected_pairs:
        ap.error(f"expected {args.expected_pairs} pairs, found {len(gt_files)}")
    if args.infer:
        infer(args, gt_files)
    gt_names = {f.name for f in gt_files}
    pred_names = {f.name for f in Path(args.pred_dir).glob("*.txt")}
    if pred_names != gt_names:
        missing = sorted(gt_names - pred_names)
        extra = sorted(pred_names - gt_names)
        ap.error(f"unmatched prediction files: {len(missing)} missing {missing[:3]}, "
                 f"{len(extra)} extra {extra[:3]}. Use an empty .txt for zero detections.")

    TP, CONF, PCLS, TCLS = [], [], [], []
    n_pred = n_gt = 0
    empty = 0
    for gf in gt_files:
        gt_cls, gt_xywhr = load_gt(gf, args.imgsz)
        pf = Path(args.pred_dir) / f"{gf.stem}.txt"
        p_cls, p_xywhr, p_conf = load_pred(pf, args.conf_floor, args.imgsz)
        empty += int(len(p_cls) == 0)
        n_pred += len(p_conf)
        n_gt += len(gt_cls)
        TP.append(torch.from_numpy(correct_matrix(gt_xywhr, gt_cls, p_xywhr, p_cls, iouv)))
        CONF.append(p_conf)
        PCLS.append(p_cls)
        TCLS.append(gt_cls)

    tp = torch.cat(TP).numpy()
    conf = torch.cat(CONF).numpy()
    pcls = torch.cat(PCLS).numpy().astype(int)
    tcls = torch.cat(TCLS).numpy().astype(int)

    if n_gt == 0:
        ap.error("the reference files contain no annotated boxes")
    names = {0: "unfilled", 1: "filled"}
    res = ap_per_class(tp, conf, pcls, tcls, names=names)
    p, r, f1, ap, ap_class = res[2], res[3], res[4], res[5], res[6]

    out = {
        "pred_dir": str(args.pred_dir),
        "gt_dir": str(args.gt_dir),
        "n_gt": n_gt,
        "n_pred": n_pred,
        "n_pairs": len(gt_files),
        "images_without_predictions": empty,
        "imgsz": args.imgsz,
        "conf_floor": args.conf_floor,
    }
    if args.infer:
        import hashlib
        out["inference"] = {
            "checkpoint": Path(args.weights).name,
            "sha256": hashlib.sha256(Path(args.weights).read_bytes()).hexdigest(),
            "slice_conf": args.slice_conf,
            "post_merge_conf": args.conf,
            "device": args.device,
        }
    if len(ap_class) == 0:
        out.update({"precision": 0.0, "recall": 0.0, "f1": 0.0,
                    "mAP@0.5": 0.0, "mAP@0.75": 0.0, "mAP@0.5:0.95": 0.0,
                    "per_class": {}, "classes_evaluated": []})
    else:
        i50, i75 = 0, 5
        out.update({
            "precision": round(float(p.mean()), 5),
            "recall": round(float(r.mean()), 5),
            "f1": round(float(f1.mean()), 5),
            "mAP@0.5": round(float(ap[:, i50].mean()), 5),
            "mAP@0.75": round(float(ap[:, i75].mean()), 5),
            "mAP@0.5:0.95": round(float(ap.mean()), 5),
            "per_class": {},
        })
        for idx, c in enumerate(ap_class):
            out["per_class"][names.get(int(c), f"class{int(c)}")] = {
                "n_gt": int((tcls == int(c)).sum()),
                "n_pred": int((pcls == int(c)).sum()),
                "precision": round(float(p[idx]), 5),
                "recall": round(float(r[idx]), 5),
                "f1": round(float(f1[idx]), 5),
                "AP@0.5": round(float(ap[idx, i50]), 5),
                "AP@0.75": round(float(ap[idx, i75]), 5),
                "AP@0.5:0.95": round(float(ap[idx].mean()), 5),
            }
        out["classes_evaluated"] = [int(c) for c in ap_class]
    print(json.dumps({k: v for k, v in out.items() if k != "per_class"}, indent=2))
    for k, v in out["per_class"].items():
        print(f"[{k}] {json.dumps(v)}")

    out_path = Path(args.out) if args.out else Path(args.pred_dir) / "eval_map.json"
    if out_path.suffix.lower() != ".json":
        ap.error("--out must have a .json extension")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()
