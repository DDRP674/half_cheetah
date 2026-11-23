# Torso Stability in HalfCheetah

This HyperFrames project contains a 58.4-second experiment demo. The first chapter uses the λ = 0.1 reward comparison from seconds 39–50 of the original episode. The second chapter aligns the replay clocks for the exploratory upright-parent comparison. At 36.4 seconds the demo shows the four new continuation arms from the primary λ = 0.3 checkpoint and labels the three-seed result.

`index.html` contains the HyperFrames timeline, captions and GSAP motion. `assets/picture-cut.mp4` contains the verified simulation replays. `assets/narration.m4a` is the Kokoro-82M `af_heart` English narration. The script is in `narration-plan.json`. Caption timings come from Whisper large-v3-turbo and were checked against the narration. `DESIGN.md` documents the styling inherited from the replay evidence.

From this directory:

```bash
export HYPERFRAMES_NO_TELEMETRY=1
npx --yes hyperframes@0.9.71 lint
npx --yes hyperframes@0.9.71 check
npx --yes hyperframes@0.9.71 render --fps 30 --quality high --workers 3 --output final.mp4
```

## Torque replay edition

Copy `mechanism-demo.html` as `index.html` into a new project directory. Under its `assets/`, copy the original course demo as `course.mp4`, the verified `Torso_Torque_Replay.mp4` as `torque.mp4`, and the local bundled `gsap.min.js`. Run the same render command from that directory. The alternate composition keeps the course narration through 50.4 seconds and uses the annotated pulse replay for the final eight seconds.
