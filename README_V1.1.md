# WorldMind-Agent V1.1.0 — 基于历史证据的自适应策略选择

本版本基于用户上传的 V1.0.1 源码。保留 MuJoCo、RGB-D、Ollama、世界模型、CEM/MPC、在线辨识和旧 `auto` 策略。无需实体机器人或独立 GPU。不修改原始项目。没有重新训练模型。

## 1. 升级原因

原始 `local/v101/memory_evaluation.json`：随机场景和 OOD 场景各 8 个任务，MPC 与 auto 均成功 8/8；两组历史命中均为 0。MPC 分别有 3 和 1 次失败尝试（恢复后任务成功）。`compare.json` 是另一批 8+8 个种子，也没有命中。两份文件是用户上传的历史结果，不是 V1.1 新实测。详见 `artifacts/v11_verification.json`。

V1.0.1 的 auto 在单个严格匹配的成功恢复案例上选用规则策略。V1.1 新增 `adaptive`，同时使用相似的 MPC 成功与失败记录。目标是减少不必要的失败尝试，而不牺牲任务成功率。

## 2. Windows 安装和启动

将 ZIP 放在 `D:\Projects\3d` 中。在 PowerShell 执行：

```powershell
Set-Location 'D:\Projects\3d'
Expand-Archive '.\WorldMind-Agent-V1.1.zip' -DestinationPath '.'
Set-Location '.\WorldMind-Agent-V1.1'
$python = '..\WorldMind-Agent\.venv\Scripts\python.exe'
& $python -c "import torch,mujoco; print(torch.__version__,mujoco.__version__)"
& $python -m unittest discover -s tests -v
```

如果原目录名称不同，请修改 `$python`。不要复制 Windows 虚拟环境到另一个位置。需要独立环境时执行 `py -3.11 -m venv .venv`，然后 `$python = '.\.venv\Scripts\python.exe'`，再安装 CPU PyTorch 和 requirements.txt：

```powershell
& $python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r requirements.txt
```

压缩包包含原始 V0.5 chained RGB-D 模型、对应指标和数据集，保留原有路径。没有打包 .venv、数据库、Ollama 日志和其他本地实验文件。原文件留在旧项目中。无需重新训练即可启动。

```powershell
& $python -m worldmind agent '请先把立方体推到目标区域，再抓起它。' `
  --policy adaptive --parameters online --domain ood --seed 9100 `
  --model local/v05/visual_model_chained.pt --horizon 3 --candidates 24 `
  --iterations 2 --max-steps 60 --memory local/v11/experience.sqlite3 `
  --out local/v11/mission.json
```

可加 `--llm-model qwen3:0.6b` 使用已安装的本地 Ollama 模型；默认规则解析。可加 `--view` 打开 MuJoCo 视窗。RGB-D 本身需要可用的图形驱动，即使不打开实时视窗。命令任务失败时会返回非零退出码，报告仍写入指定路径（异常退出除外）。

## 3. 自适应决策

仅支持 `--parameters online` 和 RGB-D 检查点。每个技能开始时记录选择理由。当前任务计划仍仅支持 push、grasp、push→grasp。

- 至少 3 次当前场景有效辨识更新，否则默认 MPC。
- 使用同一模型 SHA-256、控制设置和任务的历史 MPC 首次尝试。相同 domain/seed 的记录只保留最新一次，排除当前场景。
- 将每维几何偏差除以旧容差；最大归一化偏差不超过 2.0。物理参数权重的 Bhattacharyya 系数至少 0.85。
- 至少 3 个相似的历史场景。MPC 失败比例至少 0.75，失败后成功规则恢复比例至少 0.80，才选择 scripted；否则选择 MPC。
- 最多两次尝试。启用恢复时，MPC 失败→恢复技能起始快照→scripted；adaptive 选择 scripted 失败→恢复快照→MPC。参数辨识权重同时恢复。`--no-recovery` 禁止重试。

这些门槛是初始研究参数，不是经过统计校准的概率。历史成功恢复并不证明规则控制器在未见场景的因果优势。当前历史记录主要来自推后抓取技能，首个技能尚无运动证据，通常无法触发选择。直接使用 scripted 的新记录不提供 MPC 首次尝试证据，故不用于该估计。现有数据库结构不变，可复制旧数据库到新目录，但不可将最终测试记录当作训练历史。

报告中的 `skills[].policy_decision` 包含 policy、reason、support、failures、recoveries、failure_rate、recovery_rate、eligible_scenes、neighbors 和 thresholds。reason 解释如下：

| reason | 含义 |
|---|---|
| insufficient_observations | 没有有效的观测上下文 |
| insufficient_support | 相似且不同的历史场景不足 |
| mpc_success_evidence | 历史 MPC 成功证据不足以支持切换（MPC 失败比例未达门槛） |
| insufficient_recovery_evidence | 规则恢复成功证据不足 |
| local_recovery_evidence | 满足门槛，优先规则控制器 |

## 4. 四策略配对评估

```powershell
& $python -m worldmind evaluate-memory --model local/v05/visual_model_chained.pt `
  --compare-adaptive --reference-seed 13000 --reference-episodes 4 `
  --seed 14000 --episodes 2 --out local/v11/pilot.json
```

上面是小规模本地验收。完整实验建议另选不重叠且未使用过的种子，每个分布至少 30 个历史场景、30 个测试场景（根据 CPU 资源增减）。不要根据最终测试结果调整阈值后再使用同一批测试种子。

```powershell
& $python -m worldmind evaluate-memory --model local/v05/visual_model_chained.pt `
  --compare-adaptive --reference-seed 15000 --reference-episodes 30 `
  --seed 16000 --episodes 30 --out local/v11/benchmark.json
```

每种分布中，先采集 MPC 历史，再使用同样的测试种子比较：MPC（允许规则恢复）、auto、adaptive、scripted-only。auto 和 adaptive 每个测试回合前均复制同一冻结的历史数据库，防止测试之间泄漏。省略 `--compare-adaptive` 保留旧的双组实验。历史库仅在评估临时目录使用，不会更新个人运行数据库。

```powershell
$r = Get-Content '.\local\v11\pilot.json' -Raw | ConvertFrom-Json
$r.summary | ConvertTo-Json -Depth 10
```

重点查看成功数、失败尝试数、总控制步数、手部触桌步数、adaptive_scripted_selections 和 adaptive_decision_reasons。验收目标：相同场景上不降低成功率，不增加触桌步数，并减少失败尝试或总控制步数。尚无 V1.1 物理实验结果，不能声称上述目标已实现。脚本基线不是纯神经网络策略，MPC 组允许恢复，不能将成功率直接归因于世界模型。

## 5. 交付验证和限制

Linux CPU 环境实际运行 37 项测试：22 通过、15 跳过、0 失败。跳过项需要 MuJoCo（当前环境未安装）。新增策略与配对实验使用 SQLite 构造数据、模拟控制器验证，不是三维物理验证。已加载用户提供的 RGB-D 模型，并在对应历史测试划分的 9 个回合、300 个四步窗口执行离线预测，结果见 `artifacts/v11_verification.json`。窗口重叠，不能当作独立样本。该测试没有训练新模型。`artifacts/v11_test_log.txt` 是本次真实测试日志。

原始功能和旧命令参考 `README_V1.0.1.md`。其中部分 V0.3 描述是历史说明；当前版本以本 README 和源码为准。若旧命令需要未打包的其他模型、数据库或数据，请从原项目复制所需文件。下一阶段根据四组评估结果决定是否扩展历史检索或开展主动探索与闭环数据采集。
