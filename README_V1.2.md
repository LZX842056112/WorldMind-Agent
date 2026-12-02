# WorldMind-Agent V1.2.0 — 困难经验回放与持续学习

纯 CPU、纯 MuJoCo 仿真。基于 V1.1.0 增量开发；原模型、原命令和自适应策略保留。V1.1 使用说明见 `README_V1.1.md`。

## 1. Windows 安装

将 ZIP 放在 D:\Projects\3d。执行 PowerShell：

```powershell
Set-Location 'D:\Projects\3d'
Expand-Archive '.\WorldMind-Agent-V1.2.zip' -DestinationPath '.'
Set-Location '.\WorldMind-Agent-V1.2'
$python = '..\WorldMind-Agent\.venv\Scripts\python.exe'
& $python -c "import torch,mujoco; print(torch.__version__,mujoco.__version__)"
& $python -m unittest discover -s tests -v
```

修改 `$python` 以匹配实际虚拟环境。不需要新增依赖。RGB-D 需要可用的图形驱动。原模型路径 `local/v05/visual_model_chained.pt`。所有新命令使用 `python -m worldmind.continual`。

## 2. 先复现离线训练

```powershell
$base = 'local/v05/visual_model_chained.pt'
$data = 'local/v05/rgbd_chained.npz'
$split = 'local/v05/visual_model_chained.metrics.json'
& $python -m worldmind.continual improve --base $base --data $data --split $split `
  --out local/v12/offline.pt --report local/v12/offline.json --epochs 5
```

此命令仅使用历史训练集。训练、验证和测试回合沿用原始划分（42/9/9）。保留标准化参数，使用 AdamW，学习率 0.0002，四步预测。按原模型窗口最大物体位置误差加触桌惩罚 0.02 m 排序，取最高 25% 作为困难窗口。每轮对训练窗口自助采样并额外采样困难窗口。损失包含原状态、四元数、触桌预测及额外物体位置误差项。用验证集平均各步位置 RMSE 选择最佳 epoch（包括 epoch 0）。测试集不参与训练或选择。

## 3. 采集新数据

在真实 MuJoCo 中以原模型 MPC 运行单技能任务（push/grasp），包括 random/OOD 两种分布，使用 RGB-D 与 online 参数辨识。每组运行指定数量的回合。所有有效观测保留；视野丢失后的无效转换不保存。失败、成功及触桌记录均保留。没有启用任务恢复，避免恢复掩盖原始控制器失败。以下种子仅为建议，确认以前没有使用。训练与留出种子不得重叠。先以 2 个种子验证流程，再用新的种子和文件名扩充。

```powershell
& $python -m worldmind.continual collect --base $base --role train `
  --seed 100000 --episodes 4 --out local/v12/train.npz
& $python -m worldmind.continual collect --base $base --role holdout `
  --seed 110000 --episodes 4 --out local/v12/holdout.npz
```

每次采集 4 × episodes 个回合。在线辨识和相机渲染可能较慢。生成 NPZ 和 collection.json。留出数据由原模型执行产生，不代表候选模型自身的状态分布。

## 4. 增量训练和离线门槛

```powershell
& $python -m worldmind.continual improve --base $base --data $data --split $split `
  --new-train local/v12/train.npz --new-test local/v12/holdout.npz `
  --epochs 5 --out local/v12/candidate.pt --report local/v12/report.json
Get-Content local/v12/report.json -Raw
```

原训练集与新训练集的 episode ID 自动分离。新数据需要匹配基线 SHA-256 和观测类型。留出集只用于最后评估。原测试集和新留出集均须满足：平均各步 RMSE 至少下降 5%，最后一步 RMSE 不增加，最后一步 P90 不超过原值 105%，触桌预测 Brier 分数增加不超过 0.01。阈值为初始研究假设。`KEEP_BASE` 表示保留基线。`READY_FOR_PHYSICS` 只表示可以开始物理对照，不代表可部署。系统始终生成独立候选权重，不自动替换模型。使用新文件名重跑；禁止覆盖候选和报告。

## 5. 物理对照实验

```powershell
& $python -m worldmind.continual compare --base $base `
  --candidate local/v12/candidate.pt --report local/v12/report.json `
  --seed 120000 --episodes 10 --out local/v12/physical.json
(Get-Content local/v12/physical.json -Raw | ConvertFrom-Json).groups | ConvertTo-Json -Depth 8
```

两模型使用相同种子、相同控制配置、独立环境。四组各运行两种模型，合计 8 × episodes 回合。每组候选成功数不得低于基线，触桌步数不得高于基线。记录步数、误差、延迟。报告参数用于核对权重哈希和检查新训练/留出种子重叠。先运行小规模实验；正式研究使用全新种子和更多独立回合。检查统计不确定性，不要反复针对同一测试集调参。确认离线和物理结果后，才手动指定 `--model local/v12/candidate.pt`。切回 `$base` 即回退。经验数据库按模型 ID 隔离；新权重不会自动继承旧 MPC 证据。

## 6. 已实测与限制

`artifacts/v12_offline_candidate.pt` 是使用用户上传的历史仿真数据训练的研究候选模型。`artifacts/v12_offline.json` 为实际结果，`artifacts/v12_test_log.txt` 为测试日志。共 44 项测试，29 通过、15 因 MuJoCo 未安装跳过。新增 7 项软件测试通过；采集与物理对照接口测试使用 mock，不是物理验证。

原测试集 9 回合、300 个重叠四步窗口。四步物体位置 RMSE 61.12 mm → 50.10 mm，原回归门槛通过。没有新场景采集、没有真实 MuJoCo 新控制实验，状态 KEEP_BASE。不能据此声称自主持续学习或成功率改善。困难回放的独立贡献需要同等训练预算下的均匀回放消融。新训练与留出仅在本地采集后才能评估。当前仅是批量离线增量训练，不会在执行中在线修改网络权重。原历史测试集已在先前版本用于评估，故只能作为回归检查。Windows 未在本执行环境实测。新数据与原数据参数观测方式存在差异（在线估计与已知参数）；该差异是下一阶段实验变量。
