# WorldMind-Agent V1.4.0 — 多物体场景图与目标条件控制

## 1. 交付范围

本版本基于用户上传的 V1.3 工程。保留原 `python -m worldmind` 接口和已验收权重。新增 `python -m worldmind.multi` 入口。两个后端独立运行。不要覆盖 V1.3。

多物体后端包含两个可动立方体（橙色和绿色）、一个固定障碍物、两个预设目标区域。三台 RGB-D 相机分别采集颜色和深度。根据颜色分离点云，估计每个立方体的位置。颜色是当前版本的物体身份，不支持同色多物体。固定障碍物和目标的位置来自已知场景配置，不是视觉检测结果。

场景图保存节点、位置、几何半径、顶部高度和有向空间关系。空间关系使用世界坐标系的正负 X/Y、上下和近邻。执行每个技能时，将选中物体映射至原有 29 维状态。使用已验收的 V1.3 GRU 模型执行 MPC。目标切换时清除视觉速度历史、GRU 隐状态、CEM 热启动和技能状态机。多物体之间的动力学没有重新训练。旧模型不预测其他物体及障碍物的运动。所有策略在新后端统一使用标称质量、摩擦估计，避免读取真实物理参数；旧版在线辨识接口保持原样，暂不用于新后端。

## 2. 安装与升级（Windows PowerShell）

将 ZIP 文件放入 `D:\Projects\3d`。打开 PowerShell。执行：

```powershell
Set-Location 'D:\Projects\3d'
Expand-Archive '.\WorldMind-Agent-V1.4.zip' -DestinationPath '.'
Set-Location '.\WorldMind-Agent-V1.4'
$python = '..\WorldMind-Agent\.venv\Scripts\python.exe'
& $python -c "import torch,mujoco; print(torch.__version__,mujoco.__version__)"
```

如果原虚拟环境路径不同，修改 `$python`。例如原项目为 `WorldMind-Agent-V1.3`，将路径改为该目录内的 `.venv\Scripts\python.exe`。无需新增第三方依赖。若需要创建独立虚拟环境：

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r requirements.txt
```

MuJoCo 物理仿真和 PyTorch 推理使用 CPU。RGB-D 渲染需要可用的 OpenGL 上下文（集成显卡或兼容的软件渲染即可，不要求独立 GPU）。删除 `--view` 仅关闭交互视窗，不会关闭 RGB-D 渲染。如果 RGB-D 初始化失败，请检查原 V1.3 的 RGB-D 运行环境。系统不会静默改用真实物体位置。

## 3. 自动化测试

```powershell
& $python -m unittest discover -s tests -v
```

本次 Linux 环境执行了 64 项测试：46 项通过，18 项跳过，0 项失败。新增 11 项测试，其中 8 项软件测试通过，3 项 MuJoCo 测试跳过。当前环境没有 MuJoCo，尝试安装时没有可用发行包。真实多物体物理运行仍须本地验证。模型权重加载及 CEM 推理使用历史真实单物体留出数据通过检查。

## 4. 单技能和多技能任务

首先运行标称环境的规则控制器。通过后，再运行 MPC。

```powershell
& $python -m worldmind.multi run 'push orange' --policy guarded-scripted --domain nominal --seed 300000 --view --out local/v14/push.json
& $python -m worldmind.multi run 'grasp green' --policy guarded-scripted --domain nominal --seed 300001 --view --out local/v14/grasp.json
& $python -m worldmind.multi run 'push orange; push green; grasp green' --policy guarded-scripted --domain nominal --seed 300002 --view --out local/v14/scripted.json
```

使用已验收的 V1.3 权重：

```powershell
$model = 'artifacts/v13_candidate.pt'
Get-FileHash $model -Algorithm SHA256
& $python -m worldmind.multi run '推动橙色立方体；推动绿色立方体；抓取绿色立方体' --policy guarded-mpc --model $model --domain nominal --seed 300002 --view --out local/v14/mission.json
```

模型 SHA-256（与原上传报告一致）：`d661e0c9f0987455344316970b0b3ebd5501dc516570772799449f492078e893`。

指令采用受控语法：`push orange`、`push green`、`grasp orange`、`grasp green`，或者对应中文 `推动橙色立方体`、`抓取绿色立方体` 等。使用分号分隔 1～4 个技能。抓取只能作为最后一个技能。暂不支持任意自然语言、放置、堆叠、目标重排、绕障推动或同色身份辨识。旧版 LLM Agent 不受影响。

每个任务报告包含 `skills`、`initial_graph`、控制步 `trace` 和 `graph`。成功时退出码为 0，任务失败或主动阻止时为 2。查看 JSON：

```powershell
$r = Get-Content '.\local\v14\mission.json' -Raw | ConvertFrom-Json
$r.success
$r.skills | Select-Object task,target,success,steps,stop_reason
$r.skills[0].initial_graph | ConvertTo-Json -Depth 10
```

## 5. 障碍物与验收

`lanes`：双物体沿两条平行通道推动。障碍物在中间。`blocked`：障碍物位于橙色物体推动通道中。守卫策略在推动前及推动过程中检查通道，并在需要时先升高夹爪再横向转移。几何检测采用保守扫掠圆盘和高度阈值，不能提供严格碰撞保证。出现触桌、障碍接触、非目标物体接触或相对技能起点的非目标物体位移超过 25 mm 时停止任务。视觉丢失也停止。所有对照策略都执行实际接触停止检查，只有 `guarded-*` 启用预先几何检查。

```powershell
& $python -m worldmind.multi run 'push orange' --policy guarded-scripted --layout blocked --domain nominal --seed 300003 --out local/v14/blocked.json
```

预期结果：`blocked_push_corridor`，0 控制步，退出码 2。这是正确拒绝，不是任务成功。

完整本地验收（两个守卫策略分别测试正常三技能任务和阻塞拒绝）：

```powershell
& $python -m worldmind.multi verify --model $model --seed 300004 --out local/v14/acceptance.json
$r = Get-Content '.\local\v14\acceptance.json' -Raw | ConvertFrom-Json
$r.all_gates_passed
$r.rows | Format-Table
```

正常场景要求三技能成功、无触桌、无额外接触、非目标位移不超过 25 mm。阻塞场景要求提前拒绝、0 控制步。该验收门槛为初始设计值，未完成本地物理验证。验收不通过时，请保留 JSON 和测试日志；不要将结果视为新版本已验收。

## 6. 配对科研对照实验

```powershell
& $python -m worldmind.multi benchmark --model $model --episodes 2 --seed 310000 --out local/v14/pilot.json
& $python -m worldmind.multi benchmark --model $model --episodes 10 --seed 320000 --out local/v14/benchmark.json
$r = Get-Content '.\local\v14\benchmark.json' -Raw | ConvertFrom-Json
$r.groups | Format-Table
```

四种策略：`scripted`、`guarded-scripted`、`mpc`、`guarded-mpc`。两个物理分布（random、ood），两个布局（lanes、blocked），共 16 组，每组 10 次为 160 个任务。各组使用配对种子。物体质量、摩擦和初始位置按种子随机化。比较正常场景成功数、完成技能数、控制步数、触桌步数、额外接触步数及非目标物体位移；阻塞场景比较提前拒绝数量。不要把阻塞场景的拒绝计入任务成功率。真实统计数据仅在本地运行后生成。

## 7. 文件与回退

- `worldmind/scene.py`：受控指令解析、场景图、几何通道检查及动作守卫。
- `worldmind/multiscene.py`：双物体 MJCF 生成、真实 MuJoCo 环境、颜色点云、目标状态投影。
- `worldmind/multi.py`：多技能执行、验证、基线对照和 JSON 报告。
- `tests/test_multi.py`：新增软件及物理测试。
- `artifacts/v14_verification.json`、`v14_test_log.txt`：本次实际软件验证。
- `README_V1.3.md`：原版说明，原单物体模型、接口、数据和验收报告保留。

无需重新训练。原始模型检查点未修改。使用 `python -m worldmind` 运行原单物体流程，或回到 V1.3 目录。当前版本没有覆盖用户本地文件。

## 8. 后续研发

V1.4 验收完成后，使用正常和阻塞场景的报告作为 V1.5 技能级世界模型与长程搜索的输入。后续才能加入多物体交互动力学、可学习的场景图预测以及复杂路径规划。
