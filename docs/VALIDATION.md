# KineWeave 统一验收与复现

## 一键验收

从项目根目录启动，确保使用原 Windows CPU Python 环境。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python scripts/validate_v30.py
```

默认采集训练 12、验证 6、留出 6 个混合任务，另采集 12 个主动旧场景任务。配对实验每种控制策略执行三类目标各两次，共 12 个任务。风险诊断另外 8 个试验。训练 18 轮。可增加预算：

```powershell
& $python scripts/validate_v30.py --train-episodes 48 --val-episodes 12 --holdout-episodes 24 --episodes 10 --epochs 30 --seed-offset 1000
```

`--seed-offset` 用于新复现批次；保证每个种子段内部不越界、不同批次不重叠。报告路径由脚本创建，可用 `--out local/v30/my-validation` 指定新的目录。测试、依赖、采集、模型训练、候选登记、风险诊断、配对物理实验均保留独立日志。`--browser` 需要另行启动 Studio，执行 Node 安装、构建及 Playwright；默认不运行浏览器测试。旧版完整验证可另行执行 `scripts/validate_all.ps1`（使用旧版固定种子，仅复现）。

## 离线快速验收

```powershell
& $python scripts/validate_v30.py --offline
```

不需要 MuJoCo。核心软件测试和历史同窗口预测比较。离线通过不表示物理通过。

## 单模块复现

```powershell
$hist = 'local/v20/validation-20261203-214428-508'
& $python -m worldmind.nextgen train --train "$hist/train.json" --val "$hist/val.json" --holdout "$hist/holdout.json" --epochs 18 --out local/v30/retrained
& $python -m worldmind.nextgen baseline --train "$hist/train.json" --val "$hist/val.json" --holdout "$hist/holdout.json" --candidates local/v30/retrained --out local/v30/baseline.json
& $python -m worldmind.nextgen registry register --db local/v30/registry.json --name historical --folder local/v30/retrained
& $python -m worldmind.nextgen registry verify --db local/v30/registry.json --name historical
& $python -m worldmind.nextgen registry rollback --db local/v30/registry.json
& $python -m worldmind.nextgen dual-reach --seed 42 --out local/v30/dual.json
& $python -m worldmind.nextgen risk-probe --candidates artifacts/v30_candidates --seed 1400000 --out local/v30/risk.json
```

## 验收解释

| 门槛 | 含义 |
|---|---|
| core / full_tests | 软件回归；缺依赖不能视为通过 |
| runtime_gate | 新目标执行器的 GRU 基线任务全部成功且无异常接触 |
| fusion_nonregression | 配对成功数不下降、无新增配对失败、无更多触桌/额外接触、确实调用融合代价 |
| graph_prediction_gate | 每个可动操作物体的 1–4 步位置 RMSE 均不超过位置保持基线 |
| risk_calibration_supported | 验证与留出风险均包含两类标签（必要条件，不是校准已经通过） |
| stress_risk_two_classes | 隔离压力试验确实产生两类标签 |
| physical_acceptance_passed | 物理流程及配对门槛通过；若请求浏览器，则浏览器也通过 |
| all_gates_passed | 已编入统一脚本的组合门槛通过，仍不是全部研究能力完成 |
| research_control_authorized | 固定为 false；没有自动部署候选控制器 |

四步覆盖率、RSSM 状态分量误差、JEPA 位置探针、数据遗漏率、风险正样本量与模型训练曲线也需人工复核。当前历史数据无风险正样本，故不要部署候选风险模型。双臂到达只验证末端误差与接触，不验证交接或堆叠。

## 交付前实际检查

`artifacts/v30_core_tests.txt`、`v30_extra_tests.txt`、`v30_full_collection.txt`：本次 Linux CPU 测试日志。`artifacts/v30_candidates/report.json` 和 `v30_baseline.json`：真实历史数据预测。新三维物理、Windows、全量后端和浏览器测试需本地完成。不要将上传工程历史通过记录与本次新代码验证混为一谈。
