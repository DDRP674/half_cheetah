# HalfCheetah 实验结果总表（截至 2026-11-23）

说明：本表按数据来源分别列出主要训练、续训和观测滤波实验的每个条件；结果中的回报是原始任务回报。持续倒置指超过一回合 10% 的时间倒置。各单元格为种子级回报均值 / 倒置回合数；分母对应每个策略的评估回合数，回合不是独立训练种子。不同实验阶段使用不同回合与不同策略，不应直接当作配对比较。

## 一、原始平滑系数扫描（种子 0–2，每种子每条件 30 回合）
原始系数扫描用于开发和选择 λ；0.03/0.1 没有做与 0.3 相同规模的后续独立种子验证。

| 方法 | 干净 | reset 0.2 | σ 0.05 | σ 0.10 |
| --- | --- | --- | --- | --- |
| baseline | 7,963.9 / 0/90 | 7,979.2 / 0/90 | 5,088.4 / 7/90 | 3,706.0 / 2/90 |
| smooth_0p03 | 5,698.0 / 30/90 | 5,680.7 / 30/90 | 4,103.8 / 30/90 | 2,980.4 / 31/90 |
| smooth_0p1 | 6,360.8 / 30/90 | 6,356.9 / 30/90 | 4,115.1 / 30/90 | 2,700.3 / 31/90 |
| smooth_0p3 | 6,780.0 / 0/90 | 6,775.1 / 0/90 | 5,110.5 / 0/90 | 3,765.2 / 0/90 |

### 扫描逐种子

| 方法 | 训练种子 | 干净 | reset 0.2 | σ 0.05 | σ 0.10 |
| --- | --- | --- | --- | --- | --- |
| baseline | 0 | 9,595.7 / 0/30 | 9,641.8 / 0/30 | 4,598.6 / 7/30 | 3,684.3 / 2/30 |
| baseline | 1 | 7,261.2 / 0/30 | 7,233.4 / 0/30 | 5,565.8 / 0/30 | 3,766.8 / 0/30 |
| baseline | 2 | 7,034.9 / 0/30 | 7,062.4 / 0/30 | 5,100.8 / 0/30 | 3,667.0 / 0/30 |
| smooth_0p03 | 0 | 9,172.5 / 0/30 | 9,133.9 / 0/30 | 5,359.6 / 0/30 | 3,444.2 / 0/30 |
| smooth_0p03 | 1 | 6,138.6 / 0/30 | 6,135.3 / 0/30 | 5,253.9 / 0/30 | 4,040.0 / 1/30 |
| smooth_0p03 | 2 | 1,783.1 / 30/30 | 1,773.0 / 30/30 | 1,697.9 / 30/30 | 1,456.9 / 30/30 |
| smooth_0p1 | 0 | 9,282.3 / 0/30 | 9,290.3 / 0/30 | 5,305.5 / 0/30 | 3,351.9 / 1/30 |
| smooth_0p1 | 1 | 7,534.4 / 0/30 | 7,518.2 / 0/30 | 5,318.3 / 0/30 | 3,604.7 / 0/30 |
| smooth_0p1 | 2 | 2,265.8 / 30/30 | 2,262.3 / 30/30 | 1,721.6 / 30/30 | 1,144.2 / 30/30 |
| smooth_0p3 | 0 | 7,093.2 / 0/30 | 7,106.6 / 0/30 | 5,137.5 / 0/30 | 3,430.6 / 0/30 |
| smooth_0p3 | 1 | 6,611.8 / 0/30 | 6,600.0 / 0/30 | 4,863.1 / 0/30 | 3,691.8 / 0/30 |
| smooth_0p3 | 2 | 6,634.9 / 0/30 | 6,618.6 / 0/30 | 5,330.8 / 0/30 | 4,173.3 / 0/30 |

## 二、基于原模型的续训与独立从头训练
续训从同一个 500k 父模型出发；25k 与 50k 是独立续训，不能将两者差异直接归因于训练时长。各 5 个种子，每条件每策略 60 回合。

### 25k 续训

| 策略 | 干净 | reset 0.2 | σ 0.05 | σ 0.10 |
| --- | --- | --- | --- | --- |
| parent | 6,891.5 / 1/300 | 6,903.7 / 0/300 | 5,422.6 / 5/300 | 3,852.2 / 15/300 |
| control | 7,264.9 / 0/300 | 7,243.5 / 0/300 | 5,381.4 / 7/300 | 3,687.9 / 7/300 |
| pitch_rate_only | 7,249.5 / 0/300 | 7,242.9 / 0/300 | 5,329.6 / 6/300 | 3,543.7 / 19/300 |

原始汇总：[confirm25_summary.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/independent_pitch_20261123/confirm25_summary.json)

### 50k 续训

| 策略 | 干净 | reset 0.2 | σ 0.05 | σ 0.10 |
| --- | --- | --- | --- | --- |
| control | 7,396.1 / 0/300 | 7,390.5 / 0/300 | 5,290.8 / 14/300 | 3,473.7 / 30/300 |
| pitch_rate_only | 7,349.4 / 1/300 | 7,346.2 / 0/300 | 5,251.7 / 13/300 | 3,498.6 / 21/300 |

原始汇总：[long50_summary.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/independent_pitch_20261123/long50_summary.json)

### 500k 从头训练

| 策略 | 干净 | reset 0.2 | σ 0.05 | σ 0.10 |
| --- | --- | --- | --- | --- |
| smooth_control | 6,551.0 / 60/300 | 6,528.7 / 60/300 | 4,475.0 / 67/300 | 3,048.5 / 71/300 |
| smooth_pitch | 6,534.0 / 60/300 | 6,525.2 / 60/300 | 4,534.8 / 60/300 | 2,874.7 / 70/300 |

原始汇总：[scratch_summary.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/independent_pitch_20261123/scratch_summary.json)

匹配速度的躯干 pitch P90：25k 对照 → pitch-rate 为 14.24° → 12.40°（5/5 种子下降）；50k 为 13.62° → 12.39°（4/5 种子下降）。匹配指标仅覆盖符合速度和姿态条件的样本。

## 三、倒置和噪声训练消融：开发阶段（种子 0–4）
6 个方法各 5 个训练策略，回合 650000–650059；这些种子参与候选选择。训练时 upright 惩罚和噪声只改变训练设置，评估始终使用原始奖励。

| 训练方法 | 干净 | reset 0.2 | σ 0.05 | σ 0.10 |
| --- | --- | --- | --- | --- |
| smooth_control | 6,552.7 / 60/300 | 6,531.7 / 60/300 | 4,434.4 / 65/300 | 3,046.6 / 69/300 |
| upright | 8,139.9 / 0/300 | 8,129.2 / 0/300 | 5,478.8 / 4/300 | 3,657.1 / 9/300 |
| noise | 4,208.4 / 60/300 | 4,200.8 / 60/300 | 4,100.2 / 60/300 | 3,792.5 / 63/300 |
| upright_noise | 5,372.1 / 0/300 | 5,355.1 / 1/300 | 5,157.0 / 0/300 | 4,621.4 / 4/300 |
| smooth_pitch | 6,532.4 / 60/300 | 6,507.7 / 61/300 | 4,526.3 / 62/300 | 2,893.2 / 70/300 |
| pitch_upright | 8,155.2 / 0/300 | 8,137.0 / 0/300 | 5,191.0 / 9/300 | 3,462.8 / 7/300 |

预设选择规则最终选中 upright 和 pitch_upright；noise 和 upright_noise 未通过干净回报保留等全部标准。

## 四、独立训练种子验证：两批分开报告
候选已经根据开发组固定；第一批新种子 5–7，第二批新种子 8–12。各策略每条件 60 回合。

### 第一批独立验证（3 种子）

| 训练方法 | 干净 | reset 0.2 | σ 0.05 | σ 0.10 |
| --- | --- | --- | --- | --- |
| smooth_control | 3,914.8 / 120/180 | 3,905.7 / 120/180 | 2,936.6 / 121/180 | 2,094.9 / 121/180 |
| upright | 7,850.4 / 2/180 | 7,902.4 / 0/180 | 5,464.6 / 11/180 | 4,021.8 / 10/180 |
| smooth_pitch | 5,918.0 / 60/180 | 5,916.5 / 60/180 | 4,003.7 / 60/180 | 2,516.1 / 62/180 |
| pitch_upright | 9,768.1 / 2/180 | 9,801.9 / 0/180 | 5,466.4 / 4/180 | 3,601.5 / 1/180 |

#### 每个训练种子

| 训练方法 | 种子 | 干净 | reset 0.2 | σ 0.05 | σ 0.10 |
| --- | --- | --- | --- | --- | --- |
| smooth_control | 5 | 7,609.3 / 0/60 | 7,590.4 / 0/60 | 5,331.0 / 1/60 | 3,710.3 / 1/60 |
| smooth_control | 6 | 1,771.1 / 60/60 | 1,767.4 / 60/60 | 1,645.2 / 60/60 | 1,389.6 / 60/60 |
| smooth_control | 7 | 2,363.8 / 60/60 | 2,359.2 / 60/60 | 1,833.8 / 60/60 | 1,184.8 / 60/60 |
| upright | 5 | 7,612.3 / 0/60 | 7,617.6 / 0/60 | 5,739.7 / 1/60 | 3,838.0 / 3/60 |
| upright | 6 | 6,788.9 / 0/60 | 6,783.3 / 0/60 | 5,361.5 / 1/60 | 4,055.3 / 1/60 |
| upright | 7 | 9,150.1 / 2/60 | 9,306.4 / 0/60 | 5,292.5 / 9/60 | 4,172.0 / 6/60 |
| smooth_pitch | 5 | 9,647.7 / 0/60 | 9,652.4 / 0/60 | 5,275.1 / 0/60 | 3,192.9 / 0/60 |
| smooth_pitch | 6 | 2,268.5 / 60/60 | 2,266.5 / 60/60 | 1,749.2 / 60/60 | 1,252.2 / 60/60 |
| smooth_pitch | 7 | 5,837.9 / 0/60 | 5,830.6 / 0/60 | 4,986.8 / 0/60 | 3,103.0 / 2/60 |
| pitch_upright | 5 | 9,413.2 / 0/60 | 9,421.5 / 0/60 | 5,308.3 / 1/60 | 3,499.7 / 0/60 |
| pitch_upright | 6 | 9,917.7 / 2/60 | 10,043.2 / 0/60 | 5,462.2 / 1/60 | 3,570.2 / 0/60 |
| pitch_upright | 7 | 9,973.4 / 0/60 | 9,941.0 / 0/60 | 5,628.8 / 2/60 | 3,734.6 / 1/60 |

### 第二批独立验证（5 种子）

| 训练方法 | 干净 | reset 0.2 | σ 0.05 | σ 0.10 |
| --- | --- | --- | --- | --- |
| smooth_control | 7,000.4 / 60/300 | 6,987.2 / 60/300 | 4,417.6 / 66/300 | 3,029.8 / 61/300 |
| upright | 8,099.3 / 0/300 | 8,067.2 / 2/300 | 5,081.1 / 34/300 | 3,635.5 / 18/300 |
| smooth_pitch | 6,788.3 / 61/300 | 6,800.9 / 60/300 | 4,358.7 / 62/300 | 2,638.2 / 62/300 |
| pitch_upright | 8,500.9 / 0/300 | 8,475.6 / 0/300 | 4,885.0 / 7/300 | 3,257.5 / 6/300 |

#### 每个训练种子

| 训练方法 | 种子 | 干净 | reset 0.2 | σ 0.05 | σ 0.10 |
| --- | --- | --- | --- | --- | --- |
| smooth_control | 8 | 2,301.2 / 60/60 | 2,296.8 / 60/60 | 1,847.3 / 60/60 | 1,369.2 / 60/60 |
| smooth_control | 9 | 7,872.5 / 0/60 | 7,845.4 / 0/60 | 5,723.6 / 1/60 | 3,776.0 / 0/60 |
| smooth_control | 10 | 7,023.5 / 0/60 | 7,021.3 / 0/60 | 4,935.6 / 1/60 | 3,427.9 / 0/60 |
| smooth_control | 11 | 8,677.4 / 0/60 | 8,653.9 / 0/60 | 4,959.1 / 1/60 | 3,334.8 / 0/60 |
| smooth_control | 12 | 9,127.6 / 0/60 | 9,118.3 / 0/60 | 4,622.1 / 3/60 | 3,241.1 / 1/60 |
| upright | 8 | 9,539.8 / 0/60 | 9,385.8 / 2/60 | 3,465.1 / 28/60 | 2,785.6 / 16/60 |
| upright | 9 | 8,273.3 / 0/60 | 8,269.6 / 0/60 | 5,833.2 / 5/60 | 4,030.3 / 0/60 |
| upright | 10 | 5,998.5 / 0/60 | 5,987.8 / 0/60 | 5,203.6 / 0/60 | 4,110.4 / 0/60 |
| upright | 11 | 9,070.5 / 0/60 | 9,076.0 / 0/60 | 5,712.9 / 0/60 | 3,770.0 / 2/60 |
| upright | 12 | 7,614.4 / 0/60 | 7,616.7 / 0/60 | 5,190.6 / 1/60 | 3,481.4 / 0/60 |
| smooth_pitch | 8 | 6,101.1 / 0/60 | 6,085.5 / 0/60 | 5,406.5 / 1/60 | 3,077.0 / 2/60 |
| smooth_pitch | 9 | 2,234.2 / 60/60 | 2,233.1 / 60/60 | 1,713.5 / 60/60 | 1,232.9 / 60/60 |
| smooth_pitch | 10 | 7,170.5 / 0/60 | 7,155.0 / 0/60 | 4,628.8 / 1/60 | 2,732.2 / 0/60 |
| smooth_pitch | 11 | 9,670.3 / 1/60 | 9,781.3 / 0/60 | 5,224.3 / 0/60 | 3,095.7 / 0/60 |
| smooth_pitch | 12 | 8,765.7 / 0/60 | 8,749.5 / 0/60 | 4,820.5 / 0/60 | 3,053.2 / 0/60 |
| pitch_upright | 8 | 7,421.0 / 0/60 | 7,386.7 / 0/60 | 4,737.4 / 0/60 | 3,391.2 / 1/60 |
| pitch_upright | 9 | 9,671.9 / 0/60 | 9,641.6 / 0/60 | 5,099.6 / 2/60 | 3,273.3 / 1/60 |
| pitch_upright | 10 | 7,038.0 / 0/60 | 6,996.0 / 0/60 | 5,031.6 / 0/60 | 3,682.8 / 0/60 |
| pitch_upright | 11 | 8,541.0 / 0/60 | 8,535.0 / 0/60 | 4,008.2 / 4/60 | 2,620.4 / 3/60 |
| pitch_upright | 12 | 9,832.5 / 0/60 | 9,818.5 / 0/60 | 5,548.4 / 1/60 | 3,320.0 / 1/60 |

## 五、固定策略上的门控高度滤波（不产生新训练模型）
门控参数在先前观察结果后确定，每个策略使用独立的 8 个干净回合校准。表中分开列出已有策略的新回合与两批新训练策略。

### 已有 5 种子，新回合

| 策略组 | 处理 | 干净 | reset 0.2 | σ 0.05 | σ 0.10 |
| --- | --- | --- | --- | --- | --- |
| smooth_control | raw | 6,548.0 / 60/300 | 6,544.4 / 60/300 | 4,463.8 / 63/300 | 3,084.6 / 66/300 |
| smooth_control | gate | 6,548.0 / 60/300 | 6,544.4 / 60/300 | 4,984.5 / 62/300 | 3,580.7 / 70/300 |
| smooth_pitch | raw | 6,533.4 / 60/300 | 6,518.8 / 60/300 | 4,533.1 / 61/300 | 2,886.2 / 69/300 |
| smooth_pitch | gate | 6,533.4 / 60/300 | 6,518.8 / 60/300 | 4,952.0 / 61/300 | 3,371.3 / 69/300 |

### 独立种子 5–7

| 策略组 | 处理 | 干净 | reset 0.2 | σ 0.05 | σ 0.10 |
| --- | --- | --- | --- | --- | --- |
| smooth_control | raw | 3,908.8 / 120/180 | 3,910.0 / 120/180 | 2,936.7 / 122/180 | 2,109.8 / 120/180 |
| smooth_control | gate | 3,908.8 / 120/180 | 3,910.0 / 120/180 | 3,211.8 / 120/180 | 2,445.1 / 123/180 |
| smooth_pitch | raw | 5,922.4 / 60/180 | 5,916.4 / 60/180 | 3,989.7 / 60/180 | 2,455.5 / 67/180 |
| smooth_pitch | gate | 5,922.4 / 60/180 | 5,916.4 / 60/180 | 4,290.0 / 62/180 | 2,982.6 / 63/180 |

### 独立种子 8–12

| 策略组 | 处理 | 干净 | reset 0.2 | σ 0.05 | σ 0.10 |
| --- | --- | --- | --- | --- | --- |
| smooth_control | raw | 7,000.4 / 60/300 | 6,987.2 / 60/300 | 4,417.6 / 66/300 | 3,029.8 / 61/300 |
| smooth_control | gate | 7,000.4 / 60/300 | 6,987.2 / 60/300 | 4,854.2 / 72/300 | 3,575.7 / 61/300 |
| smooth_pitch | raw | 6,788.3 / 61/300 | 6,800.9 / 60/300 | 4,358.7 / 62/300 | 2,638.2 / 62/300 |
| smooth_pitch | gate | 6,788.3 / 61/300 | 6,800.9 / 60/300 | 4,844.7 / 62/300 | 3,177.4 / 64/300 |

### 噪声通道定位（特权诊断，不是可部署方法）

5 个已有策略一组、每个策略 30 个新回合，σ=0.10 下只恢复真实高度时：smooth_control 平均回报 3,064 → 4,470；smooth_pitch 为 2,903 → 3,962。此实验使用模拟器真实状态。

## 六、其他探索性实验与完整原始汇总
下列文件是早期诊断、恢复策略、力扰动、步态阶段、噪声与机制实验的原始汇总，包含不同训练预算、条件、筛选阶段或只有单个训练种子的结果。它们不能无条件拼成同一排行榜；这里逐项列出文件以免漏掉，未把未运行的扩展脚本当成结果。

| 序号 | 原始结果文件 |
| --- | --- |
| 1 | [505k_inversion_audit.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/505k_inversion_audit.json) |
| 2 | [505k_noise_attribution.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/505k_noise_attribution.json) |
| 3 | [505k_recovery_probe.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/505k_recovery_probe.json) |
| 4 | [ablation_525k_summary.json](../track3_torso_stability/results/ablation_525k_summary.json) |
| 5 | [actor_noise_505k_summary.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/actor_noise_505k_summary.json) |
| 6 | [confirmation_525k_summary.json](../track3_torso_stability/results/confirmation_525k_summary.json) |
| 7 | [continuation_curve_505k_holdout.json](../track3_torso_stability/results/continuation_curve_505k_holdout.json) |
| 8 | [continuation_curve_summary.json](../track3_torso_stability/results/continuation_curve_summary.json) |
| 9 | [height_consistency_505k_summary.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/height_consistency_505k_summary.json) |
| 10 | [height_gate_505k_summary.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/height_gate_505k_summary.json) |
| 11 | [height_gate_calibration.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/height_gate_calibration.json) |
| 12 | [height_noise_oracle_summary.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/height_noise_oracle_summary.json) |
| 13 | [height_observer_505k_summary.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/height_observer_505k_summary.json) |
| 14 | [noise_cycle_512k_clean_inversion_audit.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/noise_cycle_512k_clean_inversion_audit.json) |
| 15 | [noise_cycle_512k_summary.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/noise_cycle_512k_summary.json) |
| 16 | [noise_exposure_512k_confirmation.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/noise_exposure_512k_confirmation.json) |
| 17 | [noise_exposure_512k_inversion_audit.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/noise_exposure_512k_inversion_audit.json) |
| 18 | [noise_exposure_512k_summary.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/noise_exposure_512k_summary.json) |
| 19 | [noise_routing_505k_summary.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/noise_routing_505k_summary.json) |
| 20 | [phase_reward_combined_summary.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/phase_reward_combined_summary.json) |
| 21 | [pilot_525k_summary.json](../track3_torso_stability/results/pilot_525k_summary.json) |
| 22 | [pitch_margin_512k_summary.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/pitch_margin_512k_summary.json) |
| 23 | [pitch_precursor_summary.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/pitch_precursor_summary.json) |
| 24 | [primary_parent_ablation_525k_summary.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/primary_parent_ablation_525k_summary.json) |
| 25 | [primary_parent_inversion_equivalence.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/primary_parent_inversion_equivalence.json) |
| 26 | [recovery_10k_screen_summary.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/recovery_10k_screen_summary.json) |
| 27 | [recovery_action_search_summary.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/recovery_action_search_summary.json) |
| 28 | [recovery_assist_505k_summary.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/recovery_assist_505k_summary.json) |
| 29 | [recovery_assist_deferred_505k_summary.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/recovery_assist_deferred_505k_summary.json) |
| 30 | [recovery_assist_timing_cross_summary.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/recovery_assist_timing_cross_summary.json) |
| 31 | [recovery_handoff_audit.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/recovery_handoff_audit.json) |
| 32 | [recovery_imitation_screen_summary.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/recovery_imitation_screen_summary.json) |
| 33 | [recovery_observation_search_summary.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/recovery_observation_search_summary.json) |
| 34 | [recovery_parallel_profile.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/recovery_parallel_profile.json) |
| 35 | [recovery_prefix_profile.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/recovery_prefix_profile.json) |
| 36 | [recovery_replanning_native_summary.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/recovery_replanning_native_summary.json) |
| 37 | [recovery_replanning_summary.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/recovery_replanning_summary.json) |
| 38 | [recovery_stability_probe_summary.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/recovery_stability_probe_summary.json) |
| 39 | [recovery_sustained_505k_holdout.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/recovery_sustained_505k_holdout.json) |
| 40 | [recovery_sustained_505k_summary.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/recovery_sustained_505k_summary.json) |
| 41 | [recovery_sustained_paired_effects.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/recovery_sustained_paired_effects.json) |
| 42 | [seed0_mechanism_holdout.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/seed0_mechanism_holdout.json) |
| 43 | [seed0_mechanism_summary.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/seed0_mechanism_summary.json) |
| 44 | [seed0_selected_pulse_summary.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/seed0_selected_pulse_summary.json) |
| 45 | [seed0_torque_video_receipt.json](https://github.com/DDRP674/half_cheetah/blob/archive/cpu-experiments/track3_torso_stability/results/seed0_torque_video_receipt.json) |

其他结果： [五种子 25k / 50k 与从头训练](https://github.com/DDRP674/half_cheetah/blob/db634e166b64fa7e813ab5b4157ee350408c6487/track3_torso_stability/independent_pitch_20261123/README.md)；[完整稳定性与滤波研究](https://github.com/DDRP674/half_cheetah/blob/db634e166b64fa7e813ab5b4157ee350408c6487/track3_torso_stability/stability_20261123/README.md)；[数据矩阵](../track3_evidence/data/matrix.json)。

注意：实验后生成的 pooled statistics 含待核验的统计推断；不能将重复种子/同组条件直接当独立样本，也不能用“不显著”证明性能没有下降，因此本表没有采用这些显著性结论。
