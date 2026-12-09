# Plan: torch DataLoader for training YOLOv5s on Anti-UAV

Companion to [OVERVIEW.md](OVERVIEW.md) (model/head/classes/loss decisions).
This file is the data-side plan: the dataset yields YOLO-format targets and the
loader/collate only batch them.

> Anti-UAV-specific plan. Everything below is written for the Anti-UAV RGB-T
> dataset (`AntiUAVFrames`, the `frames_rgb`/`frames_thermal` index tables, at most
> one drone per frame, the 10 adverse-condition tags). Reusable for other datasets
> (next: MMAUD, TODO.md items 1-6): the sqlite index -> `DataFrameDataset` -> `view()`
> pattern, the planned shared `make_dataloader(...)` factory, and the "dataset yields
> normalized YOLO targets" design. Anti-UAV-specific: the fixed `[5]` target shape,
> the condition columns and the measured data facts below.

## Design decision: the dataset yields YOLO-format targets

The coordinate conversion lives in the dataset's `__getitem__`, not in the
collate, because:

- `__getitem__` opens the image anyway, so normalization uses the actual image
  size (exact, no hardcoded canvas constants),
- normalized cxcywh is invariant under squash resize (box and image scale by
  the same per-axis factor), so image transform and target can never desync,
  and the same targets stay valid for multi-scale training later,
- samples are self-contained and model-ready (training, eval, export, debug
  notebooks all see the same format),
- the v2 letterbox path gets cleaner: boxes flow through the v2 pipeline
  jointly with the image as `tv_tensors.BoundingBoxes`.

Anti-UAV has at most one drone per frame, so each sample carries a fixed-shape
`target_rgb` / `target_thermal` of `[5]` float32 (cls, cx, cy, w, h normalized),
zeros when `drone_exists=0` (validity via the flag). Fixed shape keeps the
default collate working, so `scripts/antiuav/manual_dataloader.py` keeps
running unchanged. If multi-box frames ever appear, switch to a ragged `[N,5]`
per image plus concat in the collate.

A collate_fn is still needed (YOLO targets need batch indices and negative
masking), but it shrinks to: pick the modality's image tensor, keep rows with
`drone_exists==1`, prepend the batch index -> `[N,6]`, keep the small meta
tensors.

## What YOLOv5 training needs vs. what the sample yields

| YOLOv5 train loop expects | `AntiUAVYoloFrames` sample | Gap |
|---|---|---|
| images `[B,3,640,640]` float 0-1 | `rgb` / `thermal`, transformed | `TRANSFORM_TRAIN` at 640 + photometric aug |
| targets `[N,6]`: batch_idx, class, cx, cy, w, h (normalized) | `target_rgb` / `target_thermal` `[5]` + `drone_exists` | `yolo_collate` adds batch idx, masks negatives |
| background images as valid samples | `drone_exists=0` -> zero target | bg positives emitted in the loss (OVERVIEW.md) |
| nc=2 classes | class 0 (uav) in the target rows | head per OVERVIEW.md |

## Data facts (measured on `index.db`, train split)

- 14,972 frames, 95.1% drone-positive. Keep the ~5% negatives (no `drone_only`):
  they are the objectness/bg supervision.
- GT box sizes, RGB pixels: median 109x59, p5 51x33, p95 238x92. At 640 squash
  (scale 1/3): median 36x20 px, p5 ~17x11 px. Fine for stride-8 P3 (>=8 px), so
  imgsz 640 is viable.
- Some drone frames have `w=h=0` boxes: the dataset floors w/h at one pixel
  (normalized: `1/W`, `1/H`) so the frame is kept.
- Thermal GT at native width 640: median w=51 px, i.e. larger than RGB at 640.

## Components

1. `src/thesis/antiuav/dataset.py` (`AntiUAVFrames`): add `rgb_size` / `thermal_size`
   (W, H ints from the opened PIL images) to the sample dict, so the YOLO
   normalization below uses exact per-image sizes. The raw pixel boxes
   (`box_rgb` / `box_thermal`) stay in the sample for eval, plotting and fusion.
2. `src/thesis/antiuav/yolo.py`:
   - `AntiUAVYoloFrames(AntiUAVFrames)`: overrides `__getitem__` to add
     `target_rgb` / `target_thermal` `[5]` float32: class 0 (uav), then
     cx=(x+w/2)/W, cy=(y+h/2)/H, w/W, h/H, clamped to [0,1], w/h floored at one
     pixel; zeros when `drone_exists=0`.
   - `yolo_collate(modality="thermal")`: runs the default collate, pops the other
     modality's image (halves batch memory), builds targets `[N,6]` from the rows
     with `drone_exists==1` (batch index prepended), keeps `conditions` `[B,10]`
     and `drone_exists` `[B]`, drops path/sequence strings. Returns a dict with
     `images`, `targets`, and the kept meta.
3. `src/thesis/dataloader.py` (TODO.md item 7): shared `make_dataloader(...)`
   factory, used by all new code (existing scripts keep their hand-rolled
   `DataLoader(...)` calls). Signature: dataset, batch_size, shuffle,
   num_workers, collate_fn=None, pin_memory (auto: on when cuda), persistent_workers,
   drop_last, seed/generator.
4. `src/thesis/transforms.py`: add `TRANSFORM_TRAIN` (ToImage -> Resize((640,640))
   -> photometric-only augmentation (HSV / color jitter) -> ToDtype float32,
   scale=True) and `TRANSFORM_VAL` (plain resize + dtype). No geometric
   augmentations in v1 (normalized targets survive squash resize, but flips would
   need the box to go through the transform jointly; that is the v2 letterbox/
   flip path with `tv_tensors.BoundingBoxes`). Mosaic/mixup are batch-level and
   belong in the collate; v2 addition.
5. Model loading: see OVERVIEW.md (`autoshape=False` when training, head swap to
   nc=2 + gaussian).
6. `scripts/antiuav/train_yolov5.py`: CLI runner wiring it together: train and
   val loaders via `make_dataloader`, SGD loop (momentum 0.937, weight decay
   5e-4; warmup + cosine schedule can start simple), tqdm progress, periodic val,
   checkpoints under `model_weights/` / `experiments/`.

## Loader configuration

- Train: `AntiUAVYoloFrames(split="train")` with `TRANSFORM_TRAIN`,
  `make_dataloader(..., shuffle=True (seeded generator), collate_fn=yolo_collate("thermal"), batch_size=16-32, num_workers=4-8 (1920x1080 PNG decode is the bottleneck), pin_memory on cuda, persistent_workers=True, drop_last=True)`.
- Val: `split="val"`, shuffle=False, `TRANSFORM_VAL`, same collate, no drop_last.

## Smoke checks before training

- Iterate 5 batches through the yolo collate and assert: targets within [0,1],
  batch indices correct, target row count == `drone_exists.sum()`, and on a few
  samples `target_rgb` matches `box_rgb` normalized by `rgb_size`; draw one
  batch with boxes (feeds the plotting util, TODO.md item 19).
- Short 1-epoch run: training loss decreases.

## Defaults / assumptions

- Thermal-first from `model_weights/edtc_yolov5s.pt`; imgsz 640; squash resize
  (letterbox later, needs the box-aware v2 transform); no mosaic in v1; nc=2 with
  det + gaussian head per OVERVIEW.md.
