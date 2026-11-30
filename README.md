# Track 3 baseline: HalfCheetah-v5 + SAC

这个目录复现 handbook Track 3 的未修改 baseline：Gymnasium `HalfCheetah-v5`、Stable-Baselines3 SAC、`MlpPolicy`、默认奖励和 `reset_noise_scale=0.1`。正式默认预算是每个 seed 500,000 environment steps，共 3 个 seeds；每 50,000 steps 用固定 episode seeds 运行 30 个 deterministic evaluation episodes，并在最终模型上额外评估 `reset_noise_scale=0.2`。

正式实验的[数据与报告](reports/halfcheetah_cuda_stability_results.md)、[早期实验结果表](reports/Track_3_All_Experiment_Results.md)和[视频与复现说明](track3_videos/presentation/README.md)已归档。`tmp/` 中的短跑材料只用于开发验证，不能放进报告。

模型权重 · [浏览 weights 目录](weights/) · [按实验、系数和 seed 查看全部 87 个 CUDA 权重对照表与下载脚本](weights/README.md) · [CPU 实验归档](https://github.com/DDRP674/half_cheetah/tree/archive/cpu-experiments)


## 0. CUDA 实验总表（7-arm × 8-seed，56 模型，480 ep/条件）

完整双 cohort 总表与次要指标（Forward / Control Cost、Mean $x$-vel、Training AUC、Wall-clock）见 [`reports/halfcheetah_cuda_stability_results.md`](reports/halfcheetah_cuda_stability_results.md)；全部 **87 个纯 CUDA 权重**见 [`weights/README.md`](weights/README.md) 与 Release [`v1.0-cuda-weights`](https://github.com/DDRP674/half_cheetah/releases/tag/v1.0-cuda-weights)。

| Arm (`cuda_seeds_5_12/<arm>`) | $(\lambda_a, \lambda_\theta, \lambda_\omega)$ | Clean Return | Clean Pitch P90 | Clean Inv. | Reset 0.20 | Obs $\sigma=0.05$ | Obs $\sigma=0.10$ | $\sigma=0.10$ Inv. |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unmodified SAC (`original_sac`) | $(0, 0, 0)$ | 5,340 ± 1,680 | 40.75° | 60 | 5,328 | 4,429 | 3,404 ± 994 | 73 |
| Smooth control (`smooth_control`) | $(0.3, 0, 0)$ | 5,921 ± 2,738 | 61.93° | 121 | 5,923 | 4,202 | 3,051 ± 1,092 | 147 |
| Upright only (`upright_only`) | $(0, 0.5, 0)$ | 7,344 ± 1,474 | 15.59° | **0** | 7,344 | 5,186 | **3,804 ± 375** | 10 |
| Smooth + upright (`upright`) | $(0.3, 0.5, 0)$ | 7,616 ± 1,302 | 16.50° | **0** | 7,603 | **5,293** | 3,731 ± 300 | **6** |
| Smooth + pitch rate (`smooth_pitch`) | $(0.3, 0, 0.1)$ | 7,339 ± 2,332 | 36.28° | 60 | 7,338 | 4,641 | 3,026 ± 740 | 61 |
| Smooth + rate + upright (`pitch_upright`) | $(0.3, 0.5, 0.1)$ | **7,760 ± 1,241** | **9.76°** | **0** | **7,734** | 4,934 | 3,469 ± 347 | 16 |
| Pitch rate + upright (`pitch_upright_no_smooth`) | $(0, 0.5, 0.1)$ | 6,774 ± 753 | 10.97° | 2 | 6,777 | 5,067 | 3,635 ± 318 | 16 |


### 噪声鲁棒性完整指标（7-arm × 8-seed，480 ep/arm）

#### 中等观测噪声（$\sigma = 0.05$）

| Arm (CUDA, n=8) | Return | Speed | Fwd / Ctrl | Action $\Delta$ L2 | Pitch P90 | Pitch Rate | Upright-Fwd % | Inversions |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unmodified SAC (`original_sac`) | 4,429 ± 1,319 | 4.82 m/s | 4,816 / 387 | 2.56 | 46.94° | 70.7°/s | 84.0% | 65 / 480 |
| Smooth control (`smooth_control`) | 4,202 ± 1,560 | 4.54 m/s | 4,538 / 336 | 2.13 | 70.18° | 67.9°/s | 67.9% | 135 / 480 |
| Upright only (`upright_only`) | 5,186 ± 435 | 5.56 m/s | 5,556 / 370 | 2.43 | 26.00° | 77.3°/s | 96.3% | 12 / 480 |
| Smooth + upright (`upright`) | **5,293 ± 286** | **5.65 m/s** | 5,652 / 359 | 2.32 | 25.90° | 73.7°/s | 96.4% | 15 / 480 |
| Smooth + pitch rate (`smooth_pitch`) | 4,641 ± 1,183 | 4.97 m/s | 4,973 / 332 | **2.11** | 43.45° | **55.7°/s** | 73.6% | 64 / 480 |
| Smooth + rate + upright (`pitch_upright`) | 4,934 ± 418 | 5.28 m/s | 5,284 / 350 | 2.25 | 25.60° | 59.4°/s | 94.8% | 33 / 480 |
| Pitch rate + upright (`pitch_upright_no_smooth`) | 5,067 ± 315 | 5.44 m/s | 5,436 / 369 | 2.52 | **17.78°** | 59.1°/s | **98.0%** | **9 / 480** |

#### 高观测噪声（$\sigma = 0.10$）

| Arm (CUDA, n=8) | Return | Speed | Fwd / Ctrl | Action $\Delta$ L2 | Pitch P90 | Pitch Rate | Upright-Fwd % | Inversions |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unmodified SAC (`original_sac`) | 3,404 ± 994 | 3.77 m/s | 3,772 / 368 | 2.49 | 54.97° | 72.9°/s | 80.2% | 73 / 480 |
| Smooth control (`smooth_control`) | 3,051 ± 1,092 | 3.37 m/s | 3,373 / 321 | 2.11 | 77.96° | 68.3°/s | 65.1% | 147 / 480 |
| Upright only (`upright_only`) | **3,804 ± 375** | **4.16 m/s** | 4,157 / 354 | 2.40 | 28.72° | 78.7°/s | 95.3% | 10 / 480 |
| Smooth + upright (`upright`) | 3,731 ± 300 | 4.07 m/s | 4,072 / 341 | 2.28 | 27.88° | 73.3°/s | 95.2% | **6 / 480** |
| Smooth + pitch rate (`smooth_pitch`) | 3,026 ± 740 | 3.34 m/s | 3,341 / 315 | **2.10** | 48.49° | **58.9°/s** | 72.9% | 61 / 480 |
| Smooth + rate + upright (`pitch_upright`) | 3,469 ± 347 | 3.80 m/s | 3,803 / 335 | 2.22 | **25.13°** | 62.2°/s | 94.8% | 16 / 480 |
| Pitch rate + upright (`pitch_upright_no_smooth`) | 3,635 ± 318 | 3.99 m/s | 3,985 / 351 | 2.43 | 25.26° | 62.3°/s | **95.9%** | 16 / 480 |

## 1. 安装与环境确认

从项目根目录运行：

```powershell
conda activate embodiedai
python -m pip install -r baseline/requirements.txt
python -c "import gymnasium, mujoco, stable_baselines3, torch; print(gymnasium.__version__, mujoco.__version__, stable_baselines3.__version__, torch.__version__)"
```

当前固定环境的关键版本是 Gymnasium 1.4.0、MuJoCo 4.0.0、Stable-Baselines3 2.9.2 和 PyTorch 2.8.0。完整版本会再次写入每次运行的 `manifest.json`，硬件、命令、Git commit（如果目录是 Git 仓库）也会同时保存。

无桌面 Linux 服务器通常需要设置：

```bash
export MUJOCO_GL=egl
```

## 2. 正式 baseline 训练

### 推荐：Windows 一键完成全部流程

不要使用 `bash train.sh`。这个项目使用 Windows Conda，而 PowerShell 中的 `bash` 会进入 WSL；WSL 看不到 Windows 的 `conda` 和 Python。

在 `baseline` 目录中直接运行：

```powershell
.\run_baseline.cmd
```

这一个命令会按顺序完成：

1. 检查 `embodiedai` 环境及关键依赖；
2. 依次训练 seed 0、1、2，每个 500,000 steps；
3. 每 50,000 steps 保存 checkpoint 并评估 30 个 deterministic episodes；
4. 最终完成默认条件和 `reset_noise_scale=0.2` 的评估与视频；
5. 保存最终模型和 replay buffer；
6. 汇总三个 seeds，生成表格、学习曲线、loss 图和 rollout 候选表；
7. 写入批次级 `batch_manifest.json`。

它使用 `conda run -n embodiedai`，不要求提前执行 `conda activate`，也不会依赖当前工作目录。正式运行可能持续数小时，请保持终端开启。若某个 seed 失败，脚本会立即停止，不会用残缺结果继续生成报告。

建议先验证整条流水线：

```powershell
.\run_baseline.cmd -SmokeTest -Seeds 0
```

Smoke test 只运行 20 steps，输出不能用于报告。查看正式命令但不真正运行：

```powershell
.\run_baseline.cmd -DryRun
```

常用可选参数：

```powershell
# 指定环境、设备、输出位置或批次名称
.\run_baseline.cmd -CondaEnvironment embodiedai -Device cuda `
  -OutputRoot D:\mujoco-results -BatchId official-v1

# 只运行指定 seeds；正式提交仍要求 0,1,2 三个 seeds
.\run_baseline.cmd -Seeds 0,1,2
```

一键运行的结果位于：

```text
baseline/results/baseline/
├── seed_0/<batch>-seed-0/
├── seed_1/<batch>-seed-1/
├── seed_2/<batch>-seed-2/
└── batches/<batch>/
    ├── batch_manifest.json
    └── report/
```

### 分步运行

三个 seed 分别运行；不要用短跑参数替换正式预算：

```powershell
conda run -n embodiedai python baseline/train_mujoco.py --seed 0
conda run -n embodiedai python baseline/train_mujoco.py --seed 1
conda run -n embodiedai python baseline/train_mujoco.py --seed 2
```

等价的显式命令如下，适合写入实验记录：

```powershell
conda run -n embodiedai python baseline/train_mujoco.py `
  --env-id HalfCheetah-v5 --algo sac --total-steps 500000 `
  --eval-freq 50000 --eval-episodes 30 `
  --reset-noise-scale 0.1 --robust-reset-noise-scale 0.2 `
  --seed 0
```

正式默认会保存最终 replay buffer，以便归档离策略训练状态。若磁盘不足，可以用 `--no-save-replay-buffer` 关闭，但必须在报告的 deviations 中说明。中间 checkpoint 不保存 replay buffer，避免产生大量重复文件。

不要在 baseline 上启用 observation normalization；它是 handbook 中允许的 primary improvement，不属于未修改 baseline。

## 3. 输出材料

默认结果位于 `baseline/results/baseline/seed_<N>/<timestamp>/`。同名目录已存在时会自动追加 `-01`、`-02`，不会覆盖旧实验。

```text
run/
├── config.json                 # 本次实际参数
├── manifest.json               # 版本、硬件、命令、Git 状态
├── completion.json             # 只在完整结束后生成
├── train_monitor.csv           # 训练 episode return/length
├── training_metrics.csv        # actor/critic/entropy loss 等固定列快照
├── checkpoints/                # 每个评估节点的 SAC 模型
├── models/
│   ├── final_model.zip
│   └── final_replay_buffer.pkl
├── tensorboard/
│   ├── events.out.tfevents.*
│   └── progress.csv            # SB3 原始 logger 数据
├── evaluations/
│   ├── episodes.csv            # 每个评估 episode 的原始结果
│   ├── steps.csv               # reward component、状态和动作证据
│   └── checkpoints.csv         # 每个评估节点的汇总
└── videos/
    ├── default/
    └── robust_noise_0.2/
```

`episodes.csv` 保存 total return、forward reward、control reward、正值 control cost、平均 x velocity、最终 x position 和 action change。`steps.csv` 进一步保存每一步的 reward component、动作 L2、动作变化、terminated/truncated 标记，因此可以重新检查成功与失败 rollout。缺失的环境 `info` 项会保存为 `NaN`，不会伪装成 0。

默认每种最终条件录制一个完整 episode。视频显式使用 HalfCheetah XML 中的 `track` 相机，它会跟随躯干向前移动，避免机器人跑出画面。HalfCheetah 默认 1,000 steps、20 FPS，约 50 秒，符合 handbook 的 30–60 秒要求。训练时不渲染；视频来自保存后的最终策略，因此不会拖慢或改变训练预算。需要手动选择其他 MuJoCo 相机时可传入 `--video-camera <name>`。

## 4. 独立重新评估和生成视频

训练命令已经自动完成所有要求的评估。若需要从 checkpoint 独立重跑评估或重新录制视频：

```powershell
conda run -n embodiedai python baseline/evaluate_mujoco.py `
  --model-path baseline/results/baseline/seed_0/<run>/models/final_model.zip `
  --output-dir baseline/results/reevaluation/seed_0 `
  --eval-episodes 30 --eval-seed 100000 --video-episodes 1
```

评估输出目录必须为空，防止把不同 checkpoint 的原始数据混到一起。baseline 和后续 modification 必须使用相同的 `--eval-seed`、episode 数、预算和评估代码。

## 5. 生成表格和图

完成三个 seed 后，将实际目录替换到命令中：

```powershell
conda run -n embodiedai python baseline/visualization/generate_report.py `
  --run-dir baseline/results/baseline/seed_0/<run0> `
  --run-dir baseline/results/baseline/seed_1/<run1> `
  --run-dir baseline/results/baseline/seed_2/<run2> `
  --output-dir baseline/results/baseline_report
```

生成内容包括：

- `tables/per_seed_summary.csv`
- `tables/cross_seed_summary.csv`
- `tables/trajectory_candidates.csv`（每个训练 seed 的高/低 return episode）
- `tables/baseline_summary.tex`
- `figures/learning_curve.png/.pdf`
- `figures/training_losses.png/.pdf`
- `figures/final_components.png/.pdf`
- `report_manifest.json`，记录输入目录、AUC 和不确定性的定义

Training AUC 使用默认条件下各 evaluation checkpoint 的 mean return 做梯形积分；normalized AUC 再除以观测到的 step 区间。跨 seed 不确定性同时报告 sample standard deviation、SEM 和双侧 95% Student-t CI。只有一个 seed 时 CI 会明确保留为 `NaN`。

`trajectory_candidates.csv` 会列出最终默认条件下每个训练 seed 的最高/最低 return episode。它们只是供人工复核的 success/failure 候选，最终分类还必须观看行为。用候选表中的 `episode_seed` 重录某个 episode：

```powershell
conda run -n embodiedai python baseline/evaluate_mujoco.py `
  --model-path baseline/results/baseline/seed_0/<run>/models/final_model.zip `
  --output-dir baseline/results/selected_rollout_seed_100123 `
  --eval-seed 100123 --eval-episodes 1 --video-episodes 1
```

查看原始 TensorBoard 数据：

```powershell
conda run -n embodiedai tensorboard --logdir baseline/results/baseline
```

## 6. 仅用于代码验证的短跑

下面命令只验证环境、logging、checkpoint 和评估数据流，结果没有研究意义：

```powershell
conda run -n embodiedai python baseline/train_mujoco.py `
  --total-steps 20 --eval-freq 10 --eval-episodes 1 `
  --metric-freq 2 --max-episode-steps 5 --video-episodes 0 `
  --learning-starts 1 --batch-size 2 --buffer-size 100 `
  --no-save-replay-buffer --device cpu `
  --output-root tmp/baseline-smoke
```

运行测试：

```powershell
conda run -n embodiedai python -m pytest baseline/tests -q
```

## 7. 提交与报告检查

- 只使用带有 `completion.json` 的运行；没有它说明训练或材料生成被中断。
- 提交 `requirements.txt`、本 README、使用过的 `config.json`、原始 result CSV、summary table、作图脚本、模型/视频和报告图。
- 报告精确版本、硬件、三个 seeds、训练/评估预算、wall-clock time、默认/鲁棒条件结果和不确定性。
- 选择代表性 success 和 failure 时，应回到 `episodes.csv` 和 `steps.csv`，不能只展示最好的一次 rollout。
- 任何关闭 replay buffer、改变网络/超参数、缩短 episode、改变预算或版本的行为都必须作为 deviation 报告。
- 本目录只实现 baseline。后续 modification 应使用不同的 `--experiment` 名称，并保持 seeds、评估 episode seeds、预算和 evaluation code 不变。
- 最终还需按 handbook 单独提交团队贡献说明和生成式 AI 使用披露；应如实说明使用 Codex 协助设计、编码、测试和文档，并由团队成员验证、理解所有生成内容。

## 8. Action-smoothness regularization grid

The optional training objective is
`task_reward - lambda * mean((action_t - action_(t-1))^2)`. The first action
after every reset has zero smoothness penalty. Evaluation still uses the
unmodified HalfCheetah reward, so its return remains directly comparable with
the baseline. Omitting the new option, or setting it to zero, preserves the
original baseline path.

Run the formal three-lambda by three-seed grid from the `baseline` directory:

```powershell
.\run_smoothness_grid.cmd
```

The defaults are 500,000 steps per run, seeds `0,1,2`, and lambdas
`0.03,0.1,0.3`. The runs execute sequentially and each lambda receives its own
cross-seed report under an experiment directory such as
`results/action_smoothness_lambda_0p03/`. Verify the complete command matrix
without training with:

```powershell
.\run_smoothness_grid.cmd -DryRun
```

Run a non-reportable end-to-end smoke grid with:

```powershell
.\run_smoothness_grid.cmd -SmokeTest
```

A single regularized batch can also reuse the baseline runner directly:

```powershell
.\run_baseline.cmd -Experiment action_smoothness_lambda_0p1 `
  -ActionSmoothnessLambda 0.1
```

## 9. Fixed torso-upright ablation

The torso-upright experiment uses the orientation-aware training penalty
`0.5 * (1 - cos(torso_pitch))`. Unlike squared shoulder-to-hip height
difference, this term penalizes a fully inverted torso as well as a tilted one.
Evaluation return remains the original HalfCheetah reward, and evaluation CSVs
record torso pitch, upright cost, torso height, upside-down fraction, and action
change.

Run the two formal configurations—smoothness weights `0` and `0.3`, each with
seeds `0,1,2` and 500,000 steps—from the `baseline` directory:

```powershell
.\run_upright_ablation.cmd -BatchId upright-official-v1 -Device auto
```

Inspect the six training commands and two reports without starting training:

```powershell
.\run_upright_ablation.cmd -BatchId upright-official-v1 -DryRun
```

Run a non-reportable end-to-end smoke ablation with:

```powershell
.\run_upright_ablation.cmd -SmokeTest
```

The default experiment directories are:

```text
results/torso_upright_0p5_smooth_0/
results/torso_upright_0p5_smooth_0p3/
results/torso_upright_ablation/
```

The original baseline and smoothness-grid commands retain zero as the default
torso-upright weight. A single custom run can use
`run_baseline.cmd -TorsoUprightLambda 0.5`.

## 10. Periodic-coordination ablation

The optional coordination bonus analyzes a rolling 64-step history of the six
actuated joint velocities. It rewards a shared narrow-band gait frequency and
a stable front/back phase relationship, while speed and demeaned-motion gates
prevent slow, constant, or static policies from collecting the bonus. The bonus is bounded in
`[0, CoordinationLambda]`; the new launcher defaults to `0.1` per step.

Run two formal configurations (smoothness `0` and `0.3`), each with seeds
`0,1,2` and 500,000 steps:

```powershell
.\run_coordination_ablation.cmd -BatchId coordination-official-v1 -Device auto
```

Inspect all six training commands and two reports without training:

```powershell
.\run_coordination_ablation.cmd -BatchId coordination-official-v1 -DryRun
```

Run a non-reportable end-to-end smoke ablation with:

```powershell
.\run_coordination_ablation.cmd -SmokeTest -Device cpu
```

The default experiment directories are:

```text
results/coordination_lambda_0p1_smooth_0/
results/coordination_lambda_0p1_smooth_0p3/
results/coordination_ablation/
```

All older launchers retain `CoordinationLambda=0`. A single custom run can use
`run_baseline.cmd -CoordinationLambda 0.1`.
