# HalfCheetah experiment evidence

This directory collects training receipts and selected episode records from the completed stability and replication studies. The report, detailed protocols, analyses and per-seed summary are under `reports/` and `track3_torso_stability/`; start with `reports/Track_3_HalfCheetah_Stability_Replicated_Report.pdf` and `track3_torso_stability/stability_20261123/README.md`.

- `replication/results`: training receipts for 20 final policies for seeds 8–12.
- `replication/raw`, `replication/gate` and `replication/calibration`: original-reward episode records for all four arms, gate episode records for both control arms, and clean calibration records. The frozen protocol and seed-level summary are in `track3_torso_stability/stability_20261123/replication/`.
- `stability/results` and `stability/validation/results`: training receipts for 20 development and 18 first-stage independent validation models.
- `original_controls/results`: training receipts for 10 archived development control models.

The final checkpoints are in [the repository weights directory](../weights/). All 68 archived final-model SHA-256 values were checked against their individual training receipts. Models and videos are stored with Git LFS. Full training-time intermediate checkpoints, large step-level `.npz` traces, logs, and replay buffers are not included; they remain on the TAI data volume. Episode JSON records preserve the original trace hashes, so a trace hash cannot be rechecked from this package alone. Paths in scripts and receipts may point to the original TAI workspace and must be adapted before rerunning elsewhere.
