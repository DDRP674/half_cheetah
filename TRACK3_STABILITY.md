# HalfCheetah stability study

This branch collects the completed Track 3 study, the latest replicated report, source, seed-level and episode-level results, and final models.

- **Report:** `reports/Track_3_HalfCheetah_Stability_Replicated_Report.pdf` (editable `.docx` alongside it).
- **Study and protocols:** `track3_torso_stability/stability_20261123/README.md`; independent pitch continuation: `track3_torso_stability/independent_pitch_20261123/README.md`.
- **Final models and receipts:** `track3_remote_evidence/README.md` describes the 68 models, 120 replication evaluation records, calibration records and their provenance. Models and videos use Git LFS.
- **Figures and recordings:** supplementary PDFs are in `reports/`, with source under `track3_evidence/` and recordings under `track3_videos/`.

Development seeds informed candidate selection. The three-seed and five-seed independent validation batches are described separately; evaluation episodes for each trained policy are repeated measurements, not independent training runs. The post-hoc height gate requires clean per-policy calibration.

Full intermediate checkpoints, replay buffers, logs and large per-step NPZ traces remain on TAI and are not in this branch. Scripts, receipts and manifests retain original TAI paths and some source imports assume the original `baseline` package location; adapt paths and install the documented environment before running elsewhere. The video authoring project is not included, only its outputs and selected evidence recordings. Research ideas and analyses created after this report are excluded pending verification.
