# Overview: training YOLOv5s on Anti-UAV RGB-T (uncertainty-aware)

Design decisions for the training setup. The data-side plan lives in
[DATALOADER.md](DATALOADER.md); this file covers the model, head, classes and
loss. Data flow recap: `antiuav/preprocess.py` -> `antiuav/index.py` ->
`index.db` -> `antiuav/dataset.py` (`AntiUAVFrames`).

> Anti-UAV-specific plan. The model/head/loss decisions below are made for the
> Anti-UAV RGB-T data (single uav class + bg, adverse-condition false positives,
> thermal-first from `model_weights/edtc_yolov5s.pt`). Reusable for other datasets
> (next: MMAUD, TODO.md items 1-5): the torch.hub loading pattern (`autoshape=False`
> when training) and the det + gaussian head idea. Anti-UAV-specific decisions to
> revisit per dataset: `nc=2`, the bg-positive loss rule and the thermal-first
> baseline.

## Goal

Train YOLOv5s on the Anti-UAV RGB-T frame pairs served by `AntiUAVFrames`.
Single-modality baseline first (thermal), fusion later. The model must support
both a standard detection output and a gaussian uncertainty output, and two
classes (uav + bg).

## Model loading

- `torch.hub.load("ultralytics/yolov5", "custom", path=..., autoshape=False)`
  when training: the hubconf supports `autoshape=False` and then returns the raw
  `DetectMultiBackend`, whose forward in train mode returns the raw per-scale
  predictions `[bs, na, ny, nx, no]` per Detect layer. With the default
  `autoshape=True` the model is wrapped in `AutoShape` (NMS post-processing), which
  is only for inference.
- Starting weights: `model_weights/edtc_yolov5s.pt` (assumption: thermal-first
  baseline). COCO-pretrained `yolov5s` is the alternative.
- The hub clone's utils (e.g. `ComputeLoss.build_targets`) are imported from
  `torch.hub.get_dir()`; the installed `ultralytics` pip package is v8, not
  yolov5, so it cannot be imported from the package.

## Head: det + gaussian in a single Detect layer

- Replace the hub `Detect` with `no = nc + 5 + 4` output channels per anchor.
- Channel layout: the first `nc + 5` channels keep the standard order
  `[xy(2), wh(2), obj(1), cls(nc)]`; the 4 log-variance channels for the box
  coordinates are appended at the end.
- Rationale for appending: `NMSYoloBoxes` (`transforms.py`) reads cols `:4` as
  the box and col `4` as the score, so it works unchanged on the mean boxes and
  eval/inference code does not fork.
- Supervision, one forward, two losses on the same box mean:
  - standard det loss (GIoU on box + BCE on obj + BCE on cls) on the det channels,
  - Gaussian NLL on box mean + logvar: per coordinate `err^2 * exp(-s) + s`
    with `s = logvar` (Kendall & Gal).
- A fully separate second head was considered and rejected: it would duplicate
  the anchor computation for no extra signal.
- Anchors unchanged; variance is predicted in normalized cxcywh units.

## Classes: two (uav + bg)

`nc=2`, class 0 = uav, class 1 = bg. The cases considered:

- One class (nc=1): YOLO already models "no object" through the objectness
  channel, trained on the ~5% of train frames with `drone_exists=0`. The dataset
  has a single object category, targets/eval stay simplest, and pretrained
  weights do not transfer to the cls head for any `nc != 80` anyway.
- Two classes (nc=2): an explicit bg output targets the adverse-condition
  failure mode (false positives on background clutter, e.g. LI/FM/OC/OV); the
  multi-label BCE cls head can express "uav or bg, unsure" instead of a hard
  decision; the `drone_exists` label becomes a real class instead of only an obj
  negative; per-class uncertainty fits the uncertainty-aware theme of the repo.
  Cost: one extra channel per anchor.

Decision: `nc=2`. Implementation nuance: yolov5's cls loss only fires on
positive anchors, so bg is otherwise learned only implicitly. The custom loss
therefore emits bg positives on negative frames (all anchors of a
`drone_exists=0` frame become bg positives with obj relabeled). This lives in the
loss module; the dataset emits class 0 in its YOLO-format target rows and the
batch carries `drone_exists` (see DATALOADER.md).

## Loss module

`src/thesis/yolo_head.py`: head swap helper (`no = nc + 5 + 4`, nc=2) plus a
loss that reuses the hub `ComputeLoss.build_targets` for anchor assignment and
replaces the box/cls terms with the det + Gaussian NLL + bg-positive logic above.

## Evaluation

- Detection score = obj x cls_uav (col 4 x col 5); bg detections are discarded.
  Two-line tweak to `NMSYoloBoxes`.
- v1: NMS on the mean boxes only. Variance-weighted / uncertainty-aware NMS is a
  later extension.

## Planned file layout

```
src/thesis/dataloader.py        make_dataloader(...) factory (TODO.md item 6)
src/thesis/transforms.py        + TRANSFORM_TRAIN / TRANSFORM_VAL, NMSYoloBoxes tweak
src/thesis/antiuav/yolo.py      AntiUAVYoloFrames (YOLO-format targets per sample)
                                + yolo_collate(modality) -> images, targets [N,6], meta
src/thesis/yolo_head.py         head swap (det + gaussian) + custom loss
src/thesis/models.py            load_model(..., train=True, head=...) -> autoshape=False
scripts/antiuav/train_yolov5.py CLI runner: loaders, SGD loop, val, checkpoints
```

## Assumptions / open decisions

- Thermal-first baseline from `edtc_yolov5s.pt` (RGB-first on request).
- imgsz 640, squash resize, no mosaic/mixup in v1; letterbox later via a
  box-aware v2 transform. Details in DATALOADER.md.
