# MMAUD temporal alignment in prior work

| Reference | What it documents | What it leaves open |
|---|---|---|
| [MMAUD dataset paper, sections III-6 and V](https://arxiv.org/html/2402.03706v1) | The authors segment data using 5 Hz Leica ground-truth timestamps to align images. They describe 1-second audio chunks for the filesystem export. | Camera selection and tolerance, where the label falls within an audio chunk, and how they match LiDAR and radar to a label. |
| [MMUDCT challenge baseline, alignment code](https://github.com/dtc111111/Multi-Modal-UAV/blob/main/visual_processing/preprocessing/preprocessing.py#L8-L60) | The code anchors on Mid360 LiDAR timestamps and selects the nearest observation from each included stream, including ground truth. It can select a later observation and applies no maximum time gap. Audio is not part of this matcher. | This is an offline nearest-time baseline, not a past-only protocol. |
| [AV-FDTI](https://github.com/yizhuoyang/AV-FDTI) and [AAUTE](https://github.com/AllenLei666/AAUTE) | Both implementations can stack the current audio chunk with earlier chunks (`make_seq_audio`). | Both start from pre-aligned files. The stacking code does not establish that the current chunk ends at the label timestamp. |

The MMAUD paper provides precedent for using Leica time as the anchor. It does
not specify a full past-only matching recipe. In the thesis, distinguish our
matching protocol from the dataset authors' preprocessing and MMUDCT's offline
baseline.
