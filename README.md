# WorldMind-Agent V1.3.0 — 时序世界模型

## 1. 目标与状态

纯 CPU、纯 MuJoCo 仿真。无实体机械臂，无独立 GPU。V1.3 在上传的 V1.2 工程上增加确定性 GRU 残差模型，并接入原 CEM/MPC。保留原控制器、原 RGB-D 观测接口、原在线辨识、LLM 和自适应经验模块。无新增第三方依赖。这里的循环隐状态是确定性的，不是完整 RSSM；没有随机潜变量、先验/后验分布及 KL 损失，也不直接处理原始图像。

上传的 `local/v12/cycle-bg6agir4/report.json` 记录 V1.2 已通过本地物理验收并提升模型：8/8 个任务成功，新旧模型触桌均为 0，总执行步数 411→290，四步物体位置 RMSE 52.47→46.51 mm。候选文件 SHA-256 与报告一致，作为本次基线。注意：上述是上传的历史报告，并非在本次环境重新运行的物理结果。

V1.3 使用已有真实仿真数据：原 60 个回合/2102 条转换，加上 V1.2 的 16 个困难回合/586 条转换。沿用 V1.2 candidate.metrics.json 的 58/9/9 回合划分，困难回合仅用于训练。共 1727/316/300 个四步窗口。训练时最多使用前 4 步真实历史状态及动作初始化 GRU，20% 窗口从零状态开始；然后展开 4 步预测。已验收 MLP 权重、标准化参数均冻结。3 个 GRU 隐状态各 48 维，残差输出 24 维，包含 23 个动态状态增量和 1 个触桌风险 logit。AdamW、15 轮、学习率 .001、批量最多 128、种子 42。用验证集平均各步位置 RMSE 选择检查点，第 15 轮最优。测试集不参与梯度更新或检查点选择。

`artifacts/v13_offline.json`：历史测试集四步位置 RMSE 56.75→42.78 mm；每步清空 GRU 状态的推理消融为 44.72 mm。测试窗口有重叠，且测试集已在前期研发使用；不能作为新场景泛化结论。消融只改变推理状态，不是独立训练的参数匹配基线。尚无新 MuJoCo 物理结果。候选权重 `artifacts/v13_candidate.pt`，原模型不变。

## 2. Windows 安装

下载 ZIP 放入 D:\Projects\3d。使用 PowerShell。不要覆盖现有项目。

```powershell
Set-Location 'D:\Projects\3d'
Expand-Archive '.\WorldMind-Agent-V1.3.zip' -DestinationPath '.'
Set-Location '.\WorldMind-Agent-V1.3'
$python = '..\WorldMind-Agent\.venv\Scripts\python.exe'
& $python -c "import torch,mujoco; print(torch.__version__,mujoco.__version__)"
& $python -m unittest discover -s tests -v
```

如虚拟环境位于其他路径，修改 `$python`。如果需要新建虚拟环境，可运行 `py -3.12 -m venv .venv`，将 `$python` 改为 `'.\.venv\Scripts\python.exe'`，然后执行 `& $python -m pip install torch --index-url https://download.pytorch.org/whl/cpu` 和 `& $python -m pip install -r requirements.txt`。RGB-D 仍需要可用图形驱动；`--view` 是可选视窗，省略此参数不会关闭 RGB-D 相机渲染。

## 3. 复用候选模型或重新训练

```powershell
$base = 'local/v12/cycle-bg6agir4/candidate.pt'
$data = 'local/v05/rgbd_chained.npz'
$hard = 'local/v12/cycle-bg6agir4/hard_experience.npz'
$split = 'local/v12/cycle-bg6agir4/candidate.metrics.json'
$candidate = 'artifacts/v13_candidate.pt'
$report = 'artifacts/v13_offline.json'
Get-Content $report -Raw
```

直接使用打包的候选模型进行研究评估。若要重新训练，使用以下命令。新输出路径必须不存在。

```powershell
& $python -m worldmind.temporal train --base $base --data $data --hard $hard `
  --split $split --epochs 15 --burnin 4 --horizon 4 --recurrent 48 `
  --out local/v13/retrained.pt --report local/v13/retrained.json
```

如选择重新训练的候选，则同时修改 `$candidate`、`$report`。模型 SHA-256 必须匹配报告。不要覆盖基线。`READY_FOR_PHYSICS` 仅表示历史回归检查通过。

## 4. 新场景独立预测评估

以下使用全新的种子范围（确认此前未使用）。采集原模型的四类任务（random/OOD × push/grasp）。不允许留出集参与训练。

```powershell
& $python -m worldmind.continual collect --base $base --role holdout `
  --seed 210000 --episodes 4 --out local/v13/holdout.npz
& $python -m worldmind.temporal holdout --base $base --candidate $candidate `
  --report $report --data local/v13/holdout.npz --out local/v13/holdout.json
Get-Content local/v13/holdout.json -Raw
```

比较基线、候选和每步清空隐状态的消融。`prediction_nonregression` 为初始验收门槛：平均各步与末步 RMSE 不增加，末步 P90 增幅不超过 5%，触桌预测 Brier 增幅不超过 .01。数据来自原控制器交互，不是候选控制器的状态分布。需配合下述物理对照。

## 5. 新旧模型物理对照

```powershell
& $python -m worldmind.temporal compare --base $base --candidate $candidate `
  --report $report --holdout-report local/v13/holdout.json `
  --seed 220000 --episodes 2 --out local/v13/pilot.json
```

共 16 个回合。确认流程无错误后，使用全新种子进行正式对照：

```powershell
& $python -m worldmind.temporal compare --base $base --candidate $candidate `
  --report $report --holdout-report local/v13/holdout.json `
  --seed 230000 --episodes 10 --out local/v13/physical.json
$r = Get-Content local/v13/physical.json -Raw | ConvertFrom-Json
$r.groups | ConvertTo-Json -Depth 8
$r.all_gates_passed
```

共 80 个回合。相同种子、控制参数、独立环境。使用无技能重试的 MPC，避免规则恢复掩盖模型差异。每个任务/域的成功数不得下降，触桌步数不得增加。记录预测误差、总步数、平均决策时间。可省略 `--holdout-report` 单独验证物理接口，此时 `all_gates_passed` 为 False。仅凭小样本通过门槛不能证明统计显著性。始终手动选择模型；系统不会自动提升候选权重。物理评估种子不能与留出集重叠。

## 6. 运行完整 Agent

历史回归、新场景预测及物理控制验收通过后，使用候选模型执行任务：

```powershell
& $python -m worldmind agent '请先把立方体推到目标区域，再抓起它。' `
  --policy adaptive --parameters online --domain ood --seed 240000 `
  --model $candidate --horizon 3 --candidates 24 --iterations 2 --max-steps 60 `
  --memory local/v13/experience.sqlite3 --out local/v13/mission.json --view
```

如使用 Ollama，增加 `--llm-model qwen3:0.6b`，确保已安装模型。没有 Ollama 时，原规则语言解析仍可执行支持的指令。删除 `--view` 可取消实时视窗。若模型性能下降，改为 `--model $base` 回退。新模型哈希与旧模型不同，因此旧经验不会自动匹配新模型。

## 7. 接口与实现

- `worldmind/temporal.py`：GRU 残差网络、连续轨迹窗口、训练、推理、留出及物理评估。
- `worldmind/model.py`：支持 v3（原 MLP）和 v4（GRU）权重加载；恢复上传版本 evolution 调用的 warm_start、learning_rate、episode_splits 接口。
- `worldmind/planning.py`：CEM 候选序列批量展开，独立隐状态；每次候选搜索从真实隐状态开始。
- `worldmind/run.py`：只提交真实执行的状态/动作产生的隐状态。每个技能尝试、恢复重试及新回合重新初始化；不把想象轨迹写入真实状态。
- `tests/test_temporal.py`：7 个新增软件测试，覆盖连续历史窗口、断点隔离、零残差一致性、候选独立性、模型保存和冻结、模拟真实循环重置、旧增量训练兼容。

`predict(s,a)` 对 v4 仅为冷启动接口；连续预测必须使用 `predict_context(s,a,context)`，返回下一状态、风险、模型分歧、下一隐状态。旧 `continual improve` 和 `evolution` 的离线训练只支持 v3；不能将 v4 当成旧 MLP 继续微调。v4 物理运行与 `agent`、`evaluate-memory` 兼容。V1.2 README 保存在 `README_V1.2.md`。本版本修复上传源码中 `evolution.py` 调用旧 `train()` 缺失关键字参数的问题，但没有重新运行完整演化物理流程。

## 8. 验证与限制

本次 Linux CPU 环境实际训练完成。共 53 项测试，38 项通过、15 项因 MuJoCo 缺失而跳过、0 项失败。新模型未在 Windows 或新的 MuJoCo 场景实测，不能声称控制成功率提高。历史报告与当前回归指标使用不同数据集，不能直接横向比较。GRU 运行时可以持续携带历史，训练采用有限长度的历史及展开；更长上下文仍需验证。冻结 MLP + GRU 残差增加参数和计算量，误差改善不能全部归因于时序历史。需要训练参数量匹配的无历史残差基线以确认独立贡献。触桌预测不是安全保证。后续先完成新场景验收，再研究带随机潜变量的 RSSM 或多物体场景图。

打包排除了虚拟环境、缓存、SQLite 运行数据库、日志拉取文件及旧 PNG 轨迹图；保留源码、历史 JSON、NPZ、PT 和当前测试日志。旧报告中的绝对 Windows 路径为历史记录。所有运行命令使用当前项目相对路径。
