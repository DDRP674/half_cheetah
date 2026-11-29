# Track 3 figure and video evidence

The [Word report](../reports/Track_3_HalfCheetah_Final_Report.docx) cites the [figure supplement](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/reports/Track_3_Experiment_Figures.pdf) and [video index](../track3_videos/README.md). The [course reproduction guide](../track3_reference/README.md) links the openable data bundle and distinguishes the two continuation starting points.

`data/matrix.json` contains the 27 checkpoint curves and final per-seed means from the unified 500k evaluation. Each `*-receipt.json` contains the replay episode ID, checkpoint hashes and verified full-episode totals. The corresponding `*-trace.npz` stores one row per policy and time step. Its final axis is forward speed in m/s, wrapped pitch in degrees, reward, forward reward, and positive control cost. The array is sampled at 20 Hz. The recorded videos render every second sample.

## Rebuild from the saved checkpoints

Use the Track 3 Python environment and its `baseline` module. Set the input paths to the existing run roots and `REPLAY_OUTPUT` to a writable directory. The ablation and confirmation roots are the directories containing `evaluation/`.

```bash
export PYTHONPATH="$REFERENCE_DIR"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1
export GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
python track3_evidence/replays.py "$REPLAY_OUTPUT" \
  --reference "$REFERENCE_DIR" --actor-w10 "$ACTOR_W10_DIR" --actor-w1 "$ACTOR_W1_DIR" \
  --ablation "$ABLATION_ROOT" --fresh "$CONFIRMATION_ROOT" --primary-parent "$PRIMARY_PARENT_ROOT"
for scene in matrix noise actor torso fresh primary-parent; do
  PYTHONPATH="$ACTOR_W10_DIR:$REFERENCE_DIR" \
    python track3_evidence/replays.py "$REPLAY_OUTPUT" --scene "$scene"
done
```

The renderer checks each checkpoint hash and compares replayed return, forward reward, control cost and inverted fraction with the evaluation record. The fresh noisy case uses the exploratory upright parent and was chosen as the median control return among seed-2 episodes where only the continuation control met the prolonged-inversion threshold. The `primary-parent` replay uses seed 0 and clean episode 518000 from the new course-checkpoint ablation.

## Rebuild the packaged figures and demo

The current edit is in the [HyperFrames project](hyperframes/README.md). It includes the verified picture cut, the Kokoro narration and the editable GSAP and subtitle timeline.

```bash
python track3_evidence/plot_action_variation.py track3_evidence/data/action_variation \
  track3_evidence/data/action_variation/figure.png
python track3_evidence/plot_evidence.py track3_evidence/data reports/Track_3_Experiment_Figures.pdf
for scene in matrix actor torso primary-parent; do
  cp "$REPLAY_OUTPUT/$scene.mp4" "track3_videos/evidence/$scene.mp4"
done
python track3_evidence/annotate_noise.py track3_evidence/data "$REPLAY_OUTPUT/noise.mp4" \
  track3_videos/evidence/noise.mp4 noise "$DEJAVU_FONT_DIR"
python track3_evidence/annotate_noise.py track3_evidence/data "$REPLAY_OUTPUT/fresh.mp4" \
  track3_videos/evidence/fresh.mp4 fresh "$DEJAVU_FONT_DIR"
python track3_evidence/make_demo.py track3_videos "$REPLAY_OUTPUT/picture-cut.mp4"
cp "$REPLAY_OUTPUT/picture-cut.mp4" track3_evidence/hyperframes/assets/picture-cut.mp4
```

The builder uses FFmpeg with `-fps_mode`, NumPy, Pillow and the fonts bundled with Matplotlib. If the system FFmpeg lacks that option, put the ImageIO-FFmpeg binary on `PATH` as `ffmpeg`. It opens with the labeled reward-breakdown replay, then shows four intervals from the exploratory parent with a rolling speed gap at most 0.50 m/s. For the course-parent grid it selects the seven seconds after startup with the smallest RMS gap in trailing 0.5-second speed. The [recording index](../track3_videos/README.md) gives the metrics for each excerpt. The [SRT file](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_videos/Track_3_HalfCheetah_Demo.en.srt) preserves the reviewed Whisper large-v3-turbo timings. Run the [HyperFrames commands](hyperframes/README.md) to render the final 58.4-second demo.
