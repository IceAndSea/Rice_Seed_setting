# BiSSR-Net

Code for the paper **"BiSSR-Net: A bimodal oriented object detection framework for rice seed-setting rate estimation"**.

## Overview

BiSSR-Net detects filled and unfilled rice grains with oriented bounding boxes (OBBs) from paired reflective and transmissive images. The repository also contains MMSSR-Net, which handles paired, reflective-only, or transmissive-only inputs.

- **ModalitySelector**: splits the six-channel input into two three-channel streams
- **Dual-stream backbone**: two independently parameterized YOLOv12n backbones with A2C2f modules
- **CMFT-DEPA**: Cross-Modal Feature Transport (CMFT) followed by DEPA (dual spatial enhancing pixel weight assignment, adapted from DEYOLO)
- **OBB detection head**: oriented bounding box prediction

## Input format

The model accepts **six-channel images** with the following channel order:

| Channels | Modality     | Illumination |
|----------|--------------|--------------|
| `[0:3]`  | Transmissive | Backlight    |
| `[3:6]`  | Reflective   | Top light    |

Training images are organized as:

- `images/`: reflective images
- `imagesT/`: transmissive images (same file names)

## Environment

Run all commands from the repository root using the bundled `ultralytics` package. The versions listed in `eval_map.py` for CPU inference are Python 3.13, PyTorch 2.7.1, torchvision 0.22.1, SAHI 0.11.36, NumPy 2.2.6, OpenCV 4.13 and Shapely 2.1.2. The AP scorer requires a NumPy version with `numpy.trapz`.

## Reproduce the BiSSR-Net benchmark without retraining

Use [commit c4cc324](https://github.com/IceAndSea/Rice_Seed_setting/tree/c4cc324ebd95556f227aacfee1c5f519e2fec1f5) for the code, [BiSSR-Net_best.pt](https://github.com/IceAndSea/Rice_Seed_setting/blob/c4cc324ebd95556f227aacfee1c5f519e2fec1f5/BiSSR-Net_best.pt) and [eval_map.py](https://github.com/IceAndSea/Rice_Seed_setting/blob/c4cc324ebd95556f227aacfee1c5f519e2fec1f5/eval_map.py). Use the commands below for Table 2, Setting 7 in Table 4 and the BiSSR-Net row in Supplementary Table S18c. Only load checkpoints from a trusted source.

Verify the SHA-256 digest of `BiSSR-Net_best.pt` before use.

```text
7ba43f324eddd6cdd79dd0f549a3987d4872817c4807d52c598dcd8922247e26
```

### Test inputs

Request the 50 mixed test pairs and their final annotations from either corresponding author (see Data). Put both views in one directory for inference. This example shows how to name the files for one pair.

```text
images/sample-1.jpg
images/sample-2.jpg
labels/sample-1.txt
```

The reflective image ends in `-1` and the transmissive image in `-2`. Use the same extension for both images. Each pair has one reviewed annotation file named after the reflective image. Both views share one class per grain throughout training and testing. Use the supplied labels directly. Include only the 50 test label files in `labels`.

Each line contains `class x1 y1 x2 y2 x3 y3 x4 y4`. Class 0 means unfilled and class 1 means filled. The four vertices are in full-image coordinates, with x divided by the image width and y by the image height.

### Inference and scoring

Choose a fresh prediction directory. To use the first CUDA device, change `--device cpu` to `--device 0`.

```bash
python eval_map.py --infer --weights BiSSR-Net_best.pt --img_dir images --slice-conf 0.001 --conf 0.20 --pred_dir runs/val_bissr --gt_dir labels --expected-pairs 50 --device cpu
```

The evaluator calls `val_bissr.py` and checks that the two output lists agree if the predictor returns one for each view. It counts each detection once. Use `--slice-conf 0.001` to collect slice predictions and `--conf 0.20` to filter detections after merging. Calling `val_bissr.py` directly without `--slice-conf` applies the final threshold at the slice stage as well.

The paired 1024 × 1024 slices have a nominal overlap of 300 pixels. The last slice aligns with the image edge. After remapping, the pipeline applies the edge confidence penalty (score × 0.6 within 32 pixels of an internal slice edge), cross-class containment filtering (IoF > 0.85 and area ratio < 0.60) and class-agnostic global rotated NMS (IoU > 0.5). The 0.20 cutoff applies to both detection scoring and SSR counting for this checkpoint.

Check `runs/val_bissr/eval_map.json` against the values below. The `inference` object also records the checkpoint SHA-256 digest, device and both thresholds.

| JSON field | Expected value |
| --- | ---: |
| `n_pairs` | 50 |
| `n_gt` | 9668 |
| `n_pred` | 9979 |
| `mAP@0.5` | 0.88293 |
| `mAP@0.5:0.95` | 0.78576 |
| `mAP@0.75` (AP75) | 0.87892 |

### Score saved predictions

```bash
python eval_map.py --expected-pairs 50 --pred_dir runs/val_bissr --gt_dir labels --out runs/val_bissr/rescored.json
```

This command writes a separate report and preserves the inference log. It reads one prediction file per pair, with the same filename as the reference and a confidence value appended to each row. It applies no additional confidence cutoff. To score another detector's retained predictions, change `--pred_dir` and `--out`. Inference with other models requires their own trained weights.

The evaluator maps both sets of normalized vertices to a 1024 × 1024 frame, fits minimum-area rectangles and matches boxes one-to-one by decreasing ProbIoU within each class. It ranks retained detections by confidence to compute AP. Supplementary Sections S8, S15 and S17.4 describe the scoring details.

## Training from pretrained weights (optional)

Set `path` in `ultralytics/cfg/datasets/obb-seed.yaml` to the dataset root (class 0 = unfilled, class 1 = filled). `train_bissr.py` initializes the model from the pretrained `yolo12n.pt` weights.

The released seed-0 BiSSR-Net checkpoint records a training batch size of 8. The default in `train_bissr.py` is 32. To train with the recorded batch size, set `BATCH = 8` in that script. The training settings include 1024 × 1024 inputs, seed 0, SGD (initial learning rate 0.01, final factor 0.01, momentum 0.937, weight decay 0.0005, 3 warm-up epochs), FP32 and up to 300 epochs (patience 40), with mosaic enabled throughout training.

For BiSSR-Net (Setting 7), `train_bissr.py` uses the model configuration `ultralytics/cfg/models/fuse/DEYOLOseed12.yaml` (`dea-seed-fuse.yaml` in the same folder defines the same layers):

```bash
python train_bissr.py
```

For MMSSR-Net, `train_mmssr.py` uses the same model configuration and `SCHEDULE = "full_warmup_120"`, the four-stage schedule reported in the paper (Supplementary Table S1: epochs 1-120 paired only, 121-180 90/5/5, 181-255 80/10/10, 256-300 95/2.5/2.5 for paired/reflective-only/transmissive-only inputs):

```bash
python train_mmssr.py
```

During MMSSR-Net training, each source image independently receives an input mode (paired, reflective-only, or transmissive-only) before mosaic augmentation. A mosaic can therefore contain tiles with different input modes. The first source image supplies the mosaic's modality flag for branch selection and for counting single-modality samples when scaling the batch loss.

## MMSSR-Net inference

Use a trained MMSSR-Net checkpoint for this command. Set `--mode` to `dual`, `trans` or `reflect`.

```bash
python val_mmssr.py --weights path/to/best.pt --img_dir path/to/images --mode dual
```

## Loss weights

- `box`: 7.5
- `cls`: 0.5
- `dfl`: 1.5

## Data

The 50 mixed test pairs and their shared grain-level oriented annotations are available on request from [Jie Yang](mailto:jie.yang1@sydney.edu.au) or [Yan Ma](mailto:ma-yan@shnu.edu.cn).

## Citation

J. Zhao, M. Li, J. Lou, Y. Pang, X. Huang, J. Yang, Y. Ma. BiSSR-Net: A bimodal oriented object detection framework for rice seed-setting rate estimation. Submitted to Pattern Recognition, 2026.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
