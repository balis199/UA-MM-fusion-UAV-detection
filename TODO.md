# TODO

Plans live here. See [README.md](README.md) for current commands.

## Next

- [ ] Run a short Slurm job with the standard sectioned split. Check the recorded manifest, anchor hashes, sample counts, checkpoint and wall time before launching longer jobs.
- [ ] Run matched audio baselines and compare validation errors across clips and recordings. Keep test held out until the protocol is frozen.
- [ ] Add a checkpoint-to-test evaluation command before reporting final baseline scores.
- [ ] Build the first V1 stereo RGB loader and baseline. Use the derived combined stereo JPEGs and time-matched relative Leica XYZ. Check coordinate-frame consistency before pooling recordings.

## Later experiments

- [ ] Run a loudness ablation on AV-DTEC with log-mel, windows and splits fixed:
  1. Compare the baseline against learned `896 → 64` patches instead of mel averaging and `64 → 64` projections. Keep 16 tokens per stream: 224 mel rows per time token and 14 rows by 16 time steps per frequency token.
  2. Add four pre-normalization microphone levels, `10 * log10(mean(mel_power))` minus their across-mic mean. Append them after encoder normalization. Doubling a waveform should add about 6 dB relative to another mic away from the floor.
- [ ] Build a LiDAR specialist once the RGB and audio baselines are understood. Evaluate radar separately if it adds useful coverage.
- [ ] Calibrate Leica to Mid360 on a clear V1 segment; validate a fit on a separate segment. Then calibrate Mid360 to the left camera independently. Check V2/V3 calibration before reusing V1 transforms.
- [ ] Use errors from the plain specialists to choose augmentations and uncertainty heads. Compare uncertainty-aware fusion against feature fusion and the individual specialists. Report within-recording and unseen-recording results separately if both protocols are run.
