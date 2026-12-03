# WorldMind-Agent V1.5.0 — 层次化世界模型

## 1. 版本范围

基于 V1.4 原工程增量开发。V1.3 的 GRU 权重保持不变，并与原物理验收报告中的 SHA-256 一致。V1.4 的本地物理验收报告尚未提供。V1.5 不假定 V1.4 已验收。

本版本新增目标谓词、技能级几何状态预测、Beam Search、技能边界重规划、可选技能统计模型和同场景对照实验。低层继续使用 V1.4 Guarded CEM/MPC。全部使用 CPU，无实体硬件。没有新增第三方依赖。

层次结构：

1. 任务层：解析目标谓词，搜索完整技能序列。
2. 技能层：预测推动、抓取后的场景节点和夹爪位置，检查技能前置条件，估计执行代价。
3. 动作层：使用原 GRU、CEM、MPC 和几何守卫执行第一个技能。
4. 执行后：从实际 RGB-D 观测更新场景，重新搜索剩余目标。每次切换技能重新初始化 GRU 隐状态。

技能层默认是分析式状态转移模型，不是训练完成的神经网络。`fit` 可从真实 MuJoCo 技能记录拟合成功比例与平均步数；包内没有伪造的训练记录或拟合权重。

## 2. 安装和运行（Windows PowerShell）

下载 ZIP 到 `D:\Projects\3d`。保留 V1.4。

```powershell
Set-Location 'D:\Projects\3d'
Expand-Archive '.\WorldMind-Agent-V1.5.zip' -DestinationPath '.'
Set-Location '.\WorldMind-Agent-V1.5'
$python = '..\WorldMind-Agent\.venv\Scripts\python.exe'
& $python --version
& $python -c "import torch,mujoco; print(torch.__version__,mujoco.__version__)"
$model = 'artifacts/v13_candidate.pt'
& $python -m unittest discover -s tests -v
```

如果原虚拟环境不在该位置，修改 `$python`。如需新环境：

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install --upgrade pip
& $python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r requirements.txt
```

当前 Linux 开发环境：73 项测试中 55 项通过、18 项因无 MuJoCo 跳过，0 项失败。新增 9 项全部通过。Windows 应先完成全部物理测试。RGB-D 和可选实时窗口需要兼容的 OpenGL 环境，CPU 物理计算不等于无需图形驱动。

## 3. 离线规划测试（无需 MuJoCo）

```powershell
& $python -m worldmind.hierarchy plan 'at orange; at green; hold green' `
    --scene examples/scene_lanes.json --out local/v15/plan.json
& $python -m worldmind.hierarchy plan 'at orange; at green' `
    --scene examples/scene_lanes.json --out local/v15/two_goals.json
& $python -m worldmind.hierarchy plan 'at orange; at green; hold green' `
    --scene examples/scene_blocked.json --out local/v15/blocked_plan.json
```

示例场景是人为定义的几何输入，不是测量数据。正常三目标任务输出 push orange、push green、grasp green；双到达目标任务输出 push green、push orange；阻塞三目标任务无完整计划，退出码 2。阻塞场景中的 `at green` 仍能生成单步计划。实际输出在 `artifacts/v15_plan_*.json`。

## 4. 先完成 V1.4 物理验收

```powershell
& $python -m worldmind.multi verify --model $model --seed 300004 `
    --out local/v14/acceptance.json
```

检查 `all_gates_passed`。如果失败，保留报告并先修复底层多物体仿真；不要将失败归因于 V1.5 的高层算法。

## 5. 目标驱动任务

`at orange` 表示橙色物体中心的 XY 距离目标小于 40 mm，且物体在桌面高度范围内。`hold green` 表示绿色物体完成真实双指抓取与提升验收。若同一物体同时有 `at` 和 `hold` 目标，则最终要求其 XY 到达目标、并成功抓取；不再要求它位于桌面高度。中文语法为 `到达橙色；到达绿色；持有绿色`。语句顺序不表示技能顺序。不支持任意自然语言、放置、堆叠或两个物体同时持有。

```powershell
& $python -m worldmind.hierarchy run '到达橙色；到达绿色；持有绿色' `
    --model $model --domain nominal --seed 400000 `
    --beam 8 --max-skills 4 --out local/v15/mission.json --view
```

如果窗口不可用，删除 `--view`。`--policy guarded-scripted` 可不加载网络，用于底层规则控制检查。`--max-steps` 是每个技能的控制步数上限，默认 100。`--max-skills` 是整次任务的技能数量上限，默认 4；失败或不安全时立即停止，不做物理状态回滚或自动重试。

读取结果：

```powershell
$r = Get-Content 'local/v15/mission.json' -Raw | ConvertFrom-Json
$r.success
$r.goal_stop_reason
$r.planning | ConvertTo-Json -Depth 10
$r.skills | Select-Object task,target,success,steps,stop_reason
```

## 6. V1.5 物理验收

```powershell
& $python -m worldmind.hierarchy verify --model $model --seed 400010 `
    --out local/v15/acceptance.json
$r = Get-Content 'local/v15/acceptance.json' -Raw | ConvertFrom-Json
$r.rows | Format-Table
$r.all_gates_passed
```

三项要求：正常场景三目标任务成功；阻塞场景三目标任务零步拒绝；阻塞场景仅绿色目标成功。全部要求零触桌、零额外接触、非目标物体位移不超过 25 mm。失败退出码 2。以上是拟定验收标准，不是已经取得的物理成绩。

## 7. 技能级统计模型（可选）

在不使用旧测试数据的前提下，采集独立技能试验。每个 domain × task × target 运行 4 次，共 32 次。成功和失败均保存。

```powershell
& $python -m worldmind.hierarchy collect --model $model --episodes 4 `
    --seed 410000 --out local/v15/skills.json
& $python -m worldmind.hierarchy fit --data local/v15/skills.json `
    --out local/v15/skill_model.json
& $python -m worldmind.hierarchy run 'at orange; at green; hold green' `
    --model $model --skill-model local/v15/skill_model.json `
    --domain random --seed 420000 --out local/v15/fitted_mission.json
```

对于每个技能与目标组合，计算平滑成功估计 `(successes+1)/(n+2)` 和平均步数。n 小于 3 时使用启发式代价。默认 0.5 仅为初始占位风险估计，不是实际成功概率。模型以 `mean_steps + 30*(1-p) + 20*travel_m` 为总代价；没有证据时推动、抓取初始步数分别为 20、30。搜索只比较在当前几何约束下可实现全部目标的序列。权重是初始工程设定，未校准。统计模型按技能与目标汇总，不区分复杂交互历史；对包含相同技能的不同排序，固定技能代价可能抵消，排序主要取决于移动距离和几何约束。后续需要采集不同技能前缀的轨迹，训练条件化技能转移模型。

统计文件绑定原 GRU 模型 SHA-256、控制策略和控制步数预算。拟合与对照实验的种子区间不能重叠。该检查不能替代完整的场景独立性审查。

## 8. 对照实验

```powershell
& $python -m worldmind.hierarchy benchmark --model $model `
    --episodes 2 --seed 430000 --out local/v15/pilot.json
& $python -m worldmind.hierarchy benchmark --model $model `
    --skill-model local/v15/skill_model.json --episodes 10 --seed 440000 `
    --out local/v15/benchmark.json
$r = Get-Content 'local/v15/benchmark.json' -Raw | ConvertFrom-Json
$r.groups | Format-Table
```

不带技能统计模型时比较固定序列和层次搜索，两种方法 × 两个 domain × 两种 layout × 2，共 16 次试验。带统计模型时加入第三组，10 次/组共 120 次。固定序列与层次搜索均要求最终目标谓词成立；两者使用相同 GRU、控制器、任务种子和控制预算。阻塞场景的正确行为是零步拒绝完整目标，不应将其列为普通任务失败率。观察 `successes`、`steps`、`unsafe_steps`、`extra_contact_steps`、`zero_step_refusals`。报告不是显著性检验；正式研究需增加样本并报告配对置信区间。

## 9. 文件与限制

- `worldmind/hierarchy.py`：目标解析、技能模型、Beam Search、控制器、采集、拟合和实验 CLI。
- `worldmind/multi.py`：新增可选目标控制器接口，原固定技能命令保持不变。
- `tests/test_hierarchy.py`：9 项新增软件测试。
- `examples/`：离线几何示例。
- `artifacts/v15_*`：实际测试日志、示例规划输出和验证报告。
- `README_V1.4.md`：原版运行教程。

当前开发环境缺少 MuJoCo，没有执行新三维物理实验。软件测试中的模拟对象只用于验证控制流程。未验证技能统计模型在新场景的收益。未新增放置、释放、绕障推动、联合物体动力学或多物体 LLM 自由规划。原 V1.3 权重与原 Windows 目录未修改。

下一阶段 V1.6：在 V1.4 和 V1.5 物理验收通过后，引入释放/放置、技能前置条件学习和更丰富的技能轨迹数据。
