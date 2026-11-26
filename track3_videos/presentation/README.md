# HalfCheetah presentation replays

All seven files below are the media embedded in the English 12-minute presentation. The full-episode metrics and the measured, speed-matched windows are identified separately in the [results report](../../reports/halfcheetah_cuda_stability_results.md). Run `git lfs pull` after cloning to download the videos and checkpoints.

| Slide | Replay | Training seed | Episode | Episode time shown |
| --- | --- | ---: | ---: | --- |
| 2 | [SAC baseline and torso pitch (GIF)](02_baseline_pitch.gif) | 0 | 500010 | 5.0–11.4 s |
| 3 | [SAC vs. action smoothing (MP4)](03_action_smoothing.mp4) | 2 | 500016 | 12.0–21.0 s |
| 5 | [Smooth vs. Smooth + Torso (GIF)](05_torso_posture.gif) | 12 | 656050 | 31.0–35.8 s |
| 6 | [SAC vs. periodic bonus (GIF)](06_periodic_bonus.gif) | 0 | 500010 | 5.0–9.0 s |
| 7 | [Torso vs. Torso + Periodic (MP4)](07_torso_and_periodic.mp4) | 1 | 500021 | 39.0–47.0 s |
| 9 | [Smooth vs. Smooth + Torso under observation noise (MP4)](09_observation_noise.mp4) | 5 | 656001 | 24.1–38.1 s |
| 10 | [Clean inverted gait (GIF)](10_clean_inversion.gif) | 7 | 656023 | 0.0–4.8 s |

Slide 9 uses Gaussian observation noise with σ = 0.10. The other clips use clean observations. The [clip manifest](clips.json) includes the source hashes, crop coordinates, playback window and original replay receipts. The [source recordings](sources/) retain the original labels. The [narrated demo](../Track_3_HalfCheetah_CUDA_Stability_Demo.mp4) and [action-change overlay](../baseline_smooth_action_variation_seed2.mp4) are also available.

## Rebuild the seven presentation clips

From the repository root, run the following command with Python 3 and FFmpeg with libx264. It reads the archived recordings, so it runs without a GPU or model inference. The published clips were encoded with FFmpeg 8.1.1.

```sh
python3 track3_videos/presentation/rebuild.py ./rebuilt-replays
```

## Record a new rollout from a trained policy

The two 500,000-step seed-2 checkpoints used for slide 3 are under [presentation_seed2](../../track3_remote_evidence/presentation_seed2/). Use the project environment documented in the [repository README](../../README.md). On a headless Linux machine with EGL installed, set `MUJOCO_GL=egl`. For a new recording of the matched clean episode, run the following from the repository root.

```sh
python evaluate_mujoco.py --model-path track3_remote_evidence/presentation_seed2/baseline/models/final_model.zip --output-dir new-sac-replay --eval-seed 500016 --eval-episodes 1 --video-episodes 1 --device cpu
```

Repeat with `presentation_seed2/smooth_0p3/models/final_model.zip` under the same `track3_remote_evidence/` directory and a new output folder. Use the same evaluation seed for a paired reset, or change `--eval-seed` to see a different rollout. The evaluator writes MP4s under `videos/default/` and `videos/robust_noise_0.2/`. The latter changes reset noise. The slide 9 recording uses observation noise during the episode.
