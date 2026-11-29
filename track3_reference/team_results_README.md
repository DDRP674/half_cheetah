# Track 3 baseline: HalfCheetah-v5 + SAC

这个目录复现 handbook Track 3 的未修改 baseline：Gymnasium `HalfCheetah-v5`、Stable-Baselines3 SAC、`MlpPolicy`、默认奖励和 `reset_noise_scale=0.1`。正式默认预算是每个 seed 500,000 environment steps，共 3 个 seeds；每 50,000 steps 用固定 episode seeds 运行 30 个 deterministic evaluation episodes，并在最终模型上额外评估 `reset_noise_scale=0.2`。

代码不会伪造或附带正式实验结果。`tmp/` 中的短跑材料只用于开发验证，不能放进报告。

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

## 11. 正式实验配置与结果

### 11.1 统一配置

下面的结果全部来自正式运行，而不是 `SmokeTest`。所有配置均使用
Gymnasium `HalfCheetah-v5` 和 Stable-Baselines3 SAC，训练 500,000 steps，
并使用训练 seeds `0,1,2`。策略网络为两层 MLP `[256, 256]`；learning rate
为 `3e-4`，batch size 为 `256`，replay buffer 为 `1,000,000`，
`gamma=0.99`，`tau=0.005`，`train_freq=1`，`gradient_steps=1`，熵系数
自动调节。训练不使用 observation normalization。

每 50,000 steps 保存 checkpoint，并使用固定 evaluation seeds
`100000--100029` 运行 30 个 deterministic episodes。默认评估的
`reset_noise_scale=0.1`；最终模型还会在 `reset_noise_scale=0.2` 下进行一次
robustness evaluation。每个 episode 最长 1,000 steps。评估使用**未加入
reward shaping 的原始 HalfCheetah reward**，因此不同实验的 return、velocity
和 control cost 可以直接比较。

训练 reward 统一写为：

```text
training_reward = task_reward
                - smooth_lambda * mean((action_t - action_(t-1))^2)
                - upright_lambda * (1 - cos(torso_pitch))
                + coordination_lambda * coordination_score
```

正式实验矩阵为：

| Experiment | Smooth lambda | Upright lambda | Coordination lambda |
|---|---:|---:|---:|
| Baseline | 0 | 0 | 0 |
| Smooth 0.03 | 0.03 | 0 | 0 |
| Smooth 0.1 | 0.1 | 0 | 0 |
| Smooth 0.3 | 0.3 | 0 | 0 |
| Upright 0.5 | 0 | 0.5 | 0 |
| Upright 0.5 + Smooth 0.3 | 0.3 | 0.5 | 0 |
| Coordination 0.1 | 0 | 0 | 0.1 |
| Coordination 0.1 + Smooth 0.3 | 0.3 | 0 | 0.1 |

总计为 8 个配置、24 次正式训练。Periodic coordination 使用六个驱动关节
速度的 64-step 滚动窗口、32-step Hann FFT segments、`0.5--5.0 Hz`
频带，并将 frequency overlap、phase locking、speed gate 和 motion gate
相乘。详细定义见上一节及 `baseline_core.py`。

### 11.2 最终性能

表中的 `mean +/- std` 是三个训练 seeds 的均值和 sample standard
deviation。Velocity 单位为 m/s；return 和 control cost 是 1,000-step
episode 的累计量；action change 是相邻动作的 per-step L2 distance。
`Robust velocity` 来自最终模型在 reset noise `0.2` 下的评估。
旧版 baseline/smoothness summary 未直接包含 action-change 字段，表中对应值
由最终 default evaluation 的 `steps.csv` 按相同口径重新汇总。

| Experiment | Seed 0 / 1 / 2 velocity | Mean velocity | vs. baseline | Default return | Control cost | Robust velocity | Action change L2 (lower is smoother) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 6.819 / 7.067 / 6.599 | 6.828 +/- 0.234 | -- | 6436 +/- 249 | 392.2 | 6.810 +/- 0.211 | 2.500 +/- 0.266 |
| Smooth 0.03 | 7.059 / 8.030 / 6.566 | 7.218 +/- 0.745 | +5.7% | 6814 +/- 767 | 404.0 | 7.204 +/- 0.731 | 2.564 +/- 0.323 |
| Smooth 0.1 | 6.613 / 7.658 / 6.814 | 7.028 +/- 0.555 | +2.9% | 6630 +/- 540 | 398.0 | 7.021 +/- 0.533 | 2.697 +/- 0.103 |
| Smooth 0.3 | 9.130 / 3.089 / 6.266 | 6.162 +/- 3.022 | -9.8% | 5811 +/- 2986 | 350.5 | 6.144 +/- 2.944 | 2.094 +/- 0.485 |
| Upright 0.5 | 6.814 / 6.593 / 8.136 | 7.181 +/- 0.834 | +5.2% | 6774 +/- 827 | 407.4 | 7.177 +/- 0.843 | 2.549 +/- 0.253 |
| Upright 0.5 + Smooth 0.3 | 6.863 / 9.625 / 7.568 | 8.019 +/- 1.435 | +17.4% | 7654 +/- 1439 | 364.9 | 8.000 +/- 1.459 | 2.168 +/- 0.167 |
| Coordination 0.1 | 7.682 / 6.358 / 7.007 | 7.016 +/- 0.662 | +2.7% | 6631 +/- 657 | 385.0 | 7.074 +/- 0.535 | 2.417 +/- 0.316 |
| Coordination 0.1 + Smooth 0.3 | 8.716 / 6.678 / 9.443 | **8.279 +/- 1.433** | **+21.2%** | **7884 +/- 1452** | 395.1 | **8.280 +/- 1.427** | 2.273 +/- 0.261 |

### 11.3 姿态与周期协调指标

姿态指标是在 upright 实验开始时加入评估流水线的，coordination 指标则是在
coordination 实验开始时加入。因此更早的 baseline 和 smooth-only 正式 CSV
没有对应字段；缺失值不能解释为 0。Pitch 单位为 radians，其他 coordination
scores 均在 `[0,1]` 范围内。

| Experiment | Mean absolute torso pitch | Upside-down fraction | Mean torso height | Coordination score | Frequency score | Phase score |
|---|---:|---:|---:|---:|---:|---:|
| Upright 0.5 | 0.102 | 0.00% | 0.664 | -- | -- | -- |
| Upright 0.5 + Smooth 0.3 | 0.115 | 0.00% | 0.666 | -- | -- | -- |
| Coordination 0.1 | 0.161 | 1.21% | 0.678 | 0.609 | 0.733 | 0.887 |
| Coordination 0.1 + Smooth 0.3 | **0.091** | **0.00%** | 0.651 | **0.704** | **0.760** | **0.926** |

### 11.4 结果解读

- `Coordination 0.1 + Smooth 0.3` 得到最高的平均速度和 return，相对 baseline
  的平均速度提高 21.2%，同时其 torso pitch、frequency score 和 phase score
  也优于不带 smoothness 的 coordination 实验。
- Coordination reward 单独使用仅带来 2.7% 的平均速度提升，并且 seed 1
  出现较大的 torso pitch 和非零 upside-down fraction，因此周期性本身不等同于
  姿态稳定。
- `Smooth 0.3` 单独使用时 seed 0 达到 9.130 m/s，但 seed 1 只有
  3.089 m/s。它降低了平均 action change，却显著增大了跨 seed 方差。
- Smoothness 与结构性 reward 组合时表现更好：upright + smooth 和
  coordination + smooth 都明显快于各自不带 smoothness 的版本。
- 每组只有三个 seeds，且两个最佳组合的标准差约为 1.43 m/s。因此当前结果
  支持“coordination + smooth 是观察到的最佳配置”，但不足以证明它在统计上
  显著优于 upright + smooth。

各组可审计的跨 seed 原始汇总位于：

- [`results/baseline/.../cross_seed_summary.csv`](results/baseline/batches/official-20261111-231602/report/tables/cross_seed_summary.csv)
- [`results/action_smoothness_lambda_0p03/.../cross_seed_summary.csv`](results/action_smoothness_lambda_0p03/batches/smoothness-official-v1/report/tables/cross_seed_summary.csv)
- [`results/action_smoothness_lambda_0p1/.../cross_seed_summary.csv`](results/action_smoothness_lambda_0p1/batches/smoothness-official-v1/report/tables/cross_seed_summary.csv)
- [`results/action_smoothness_lambda_0p3/.../cross_seed_summary.csv`](results/action_smoothness_lambda_0p3/batches/smoothness-official-v1/report/tables/cross_seed_summary.csv)
- [`results/torso_upright_0p5_smooth_0/.../cross_seed_summary.csv`](results/torso_upright_0p5_smooth_0/batches/upright-official-v1/report/tables/cross_seed_summary.csv)
- [`results/torso_upright_0p5_smooth_0p3/.../cross_seed_summary.csv`](results/torso_upright_0p5_smooth_0p3/batches/upright-official-v1/report/tables/cross_seed_summary.csv)
- [`results/coordination_lambda_0p1_smooth_0/.../cross_seed_summary.csv`](results/coordination_lambda_0p1_smooth_0/batches/coordination-official-v1/report/tables/cross_seed_summary.csv)
- [`results/coordination_lambda_0p1_smooth_0p3/.../cross_seed_summary.csv`](results/coordination_lambda_0p1_smooth_0p3/batches/coordination-official-v1/report/tables/cross_seed_summary.csv)
