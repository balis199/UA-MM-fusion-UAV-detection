# MMAUD challenge split downloads

These are the **UG2+ challenge clips**, not the V1 paper split or the source
recordings. Links checked on 14 December 2026; archive downloads were not tested.

| Artifact | Download | Upstream source and access |
| --- | --- | --- |
| Train and validation | [train.zip](https://drive.google.com/file/d/1IswY1HUCXBxjWHKSJvd0vSTzghBxXqEY/view), [val.zip](https://drive.google.com/file/d/1T7MLHfKsFYm8fjnJcn39ZrzFjHv-z-fh/view) | Both listed in the [public Drive folder](https://drive.google.com/drive/folders/1wk-c5xVX6701WNI_In1ba3_D4LSjRYv5) shared in [#5](https://github.com/ntu-aris/MMAUD/issues/5#issuecomment-2336675658) and [#21](https://github.com/ntu-aris/MMAUD/issues/21#issuecomment-2778797723). |
| Test (59 clips, reported) | [Replacement Baidu share](https://pan.baidu.com/s/1g4V6AoqzjqOeIEMojXaT4w?pwd=qct5) | Maintainer link in [#64](https://github.com/ntu-aris/MMAUD/issues/64#issuecomment-5928188608). Share page resolves; contents not verified. No `test.zip` in the Drive folder. |
| Validation and test GT | [val_gt.csv](https://github.com/user-attachments/files/25520390/val_gt.csv), [test_gt.csv](https://github.com/user-attachments/files/25520391/test_gt.csv) | Downloadable maintainer attachments in [#50](https://github.com/ntu-aris/MMAUD/issues/50#issuecomment-3951668451). A later [#64 comment](https://github.com/ntu-aris/MMAUD/issues/64#issuecomment-6310542101) links the [Drive copy of test_gt.csv](https://drive.google.com/file/d/1gTDUYXv5emgE5zLvH_rEnawc0sDVa9bp/view). |
| Timestamp and validation references | [test_timestamps.csv](https://drive.google.com/file/d/1Z7ail7Odhh61oAByFPIqwOg5eHk7diCw/view), [validation reference CSV](https://drive.google.com/file/d/1x-1KtuzY5_Ug8iy5O6P_DgSwc9UU3h2a/view) | Listed in the same Drive folder. |
| Alternate challenge share | [Baidu mirror](https://pan.baidu.com/s/1Bfn28QyMP2ndIXqkX3Lz3w?pwd=eke4) | Posted in [#52](https://github.com/ntu-aris/MMAUD/issues/52#issuecomment-4059236839) and [#55](https://github.com/ntu-aris/MMAUD/issues/55#issuecomment-4322040547). Share page resolves; contents not verified. |

**Test label coverage is unresolved.** The GitHub and Drive copies of
`test_gt.csv` match, but the #64 maintainer reply says GT was not planned for
the replacement test set. Match sequence IDs, timestamps and per-sequence row
counts against the actual archive before scoring.

The [maintainer did not recall the exact challenge split procedure](https://github.com/ntu-aris/MMAUD/issues/61#issuecomment-5218967453).
Do not assume clips from different splits came from different source recordings.
For raw V1 to V3 bags and their ground truth, use the
[Hugging Face release](https://huggingface.co/datasets/Yuan-Shenghai/MMAUD).
It does not include these challenge archives; see its
[split notes](https://huggingface.co/datasets/Yuan-Shenghai/MMAUD/blob/main/COMMON_ISSUES.md#15-where-are-challenge-test-data-and-test-ground-truth).
