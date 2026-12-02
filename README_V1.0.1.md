# WorldMind-Agent V1.0.1

WorldMind-Agent 在 MuJoCo 中执行推动和抓取任务。Ollama 将指令转换为技能顺序。MPC 用 RGB-D 观测和视觉世界模型选择动作。参数辨识器根据实测运动估计质量和摩擦系数。

## 启动 V1.0.1

在项目根目录打开 PowerShell。以下命令使用 `local/v05/visual_model_chained.pt`。如需生成视觉模型，见下方的 V0.5 训练步骤。运行时，将 `--model` 指向生成的权重。

使用本机 Qwen3 时，先启动 Ollama。用 `ollama list` 检查 `qwen3:0.6b`。需要安装该模型时，运行 `ollama pull qwen3:0.6b`。省略 `--llm-model` 和模型名称时，程序用指令规则生成计划。

```powershell
$python = '.\\.venv\\Scripts\\python.exe'
$missionArgs = @(
    'agent', '请先把立方体推到目标区域，再抓起它。'
    '--llm-model', 'qwen3:0.6b', '--domain', 'ood', '--seed', '9100'
    '--parameters', 'online', '--model', 'local/v05/visual_model_chained.pt'
    '--horizon', '3', '--candidates', '24', '--iterations', '2', '--max-steps', '60'
)
& $python @missionArgs --policy auto --memory local/v101/experience.sqlite3 --out local/v101/mission.json
```

报告记录计划、模型、执行参数、每次尝试的轨迹和参数估计。加上 `--view` 可查看 MuJoCo 仿真。

当前场景使用一个已知颜色和尺寸的立方体。可执行推动、抓取，或在同一场景中先推动再抓取。抓取时，程序逐步增加夹爪的参考高度，以减少低摩擦场景中的滑落。

## 在线恢复与经验复用

MPC 失败时，程序恢复到当前技能的起始状态，并用规则控制器重试。在线模式同时恢复该技能开始时的参数权重。

当前场景至少产生三次有效参数更新后，`--policy auto` 才查找在线恢复经验。程序比较立方体位置、关节位置、目标位置和参数权重。历史记录必须使用相同的模型权重与控制配置，并且包含一次失败的 MPC 尝试和一次成功的规则控制重试。抓取记录还必须使用相同的抬升配置。命中时，程序直接使用规则控制器。报告中的 `memory_match` 记录来源任务和匹配结果。

可用以下命令复现经验命中。两次运行使用同一数据库和同一场景。测试将预测误差阈值设为 0.0001 米，以触发恢复。正常命令的默认阈值为 0.04 米。

```powershell
$reuseArgs = @('--memory', 'local/v101/reuse.sqlite3', '--prediction-error-limit', '0.0001')
& $python @missionArgs @reuseArgs --policy mpc --out local/v101/first.json
& $python @missionArgs @reuseArgs --policy auto --out local/v101/reused.json
```

## 跨场景对照实验

`evaluate-memory` 使用固定的先推后抓计划。它在随机场景和分布外场景中分别收集历史记录。两组使用相同的测试种子、视觉模型和恢复设置。对照组从 MPC 开始。自动组在每次测试前载入同一份历史记录。历史种子和测试种子必须互不重叠。

```powershell
& $python -m worldmind evaluate-memory --model local/v05/visual_model_chained.pt --seed 12600 --out local/v101/memory_evaluation.json
```

`--reference-episodes` 和 `--episodes` 分别指定每种场景的历史数和测试数。报告记录任务成功数、尝试数、控制步数、手部触桌步数，以及命中历史记录的测试数。

## V0.6 在线参数辨识

V0.6 在任务执行时估计立方体质量和接触摩擦系数。相机提供立方体位置，关节提供位置和速度。程序用已执行的动作推演 64 组候选参数，并根据实测轨迹更新权重。估计值进入下一步 MPC。

## 在未知参数下运行

在项目根目录打开 PowerShell。此命令使用 V0.5 的 RGB-D 世界模型，在较重且较滑的场景中运行先推后抓任务。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m worldmind agent '请先把立方体推到目标区域，再抓起它。' --domain ood --seed 9100 --policy mpc --model local/v05/visual_model_chained.pt --parameters online --horizon 3 --candidates 24 --iterations 2 --max-steps 60
```

可加 `--llm-model qwen3:0.6b` 由本机 Ollama 分解任务。参数模式也适用于 `run` 和 `benchmark`。

| 参数模式 | 控制器收到的值 |
| --- | --- |
| `known` | 场景参数。这是默认模式。 |
| `nominal` | 固定质量 0.08 千克和固定摩擦系数 1.0。 |
| `online` | RGB-D 在线估计。立方体移动前使用固定名义值。 |

`nominal` 和 `online` 使用相同的仿真实体。它们通过 RGB-D 获取立方体位置。仿真真值供报告计算误差。`parameter_estimate` 记录最终估计、估计更新次数和候选网格离散程度。`identification_ms` 记录每个观测步骤的平均辨识耗时。

两项技能在同一场景内共享估计。触发恢复时，程序同时恢复当前技能起始时的仿真状态和参数权重。经验数据库仍记录各次尝试。已知参数模式继续按场景参数检索恢复经验。

当前模型为立方体、桌面和夹爪估计一个共享的滑动摩擦系数。单纯推动时，质量与摩擦可能产生相似轨迹。抓取和提升提供额外的辨识依据。

## V0.5 RGB-D 视觉世界模型

V0.5 使用三路固定 RGB-D 相机观察 MuJoCo 场景。程序根据颜色识别橙色立方体，再用深度和相机标定估计位置。速度由相邻帧的位置计算。预测模型使用这些估计值、关节状态、任务参数和控制动作，预测下一步状态及桌面接触风险。

训练和物理计算使用 CPU。采集画面需要可用的 OpenGL 环境。当前视觉场景含一个已知颜色和尺寸的立方体。相机估计位置和线速度，姿态字段使用固定值。仿真真值用于计算定位误差和判定任务结果。

## 用相机运行规则控制

在项目根目录打开 PowerShell。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m worldmind agent '请先把立方体推到目标区域，再抓起它。' --vision --policy scripted
```

## 采集、训练和运行视觉 MPC

```powershell
& $python -m worldmind collect --vision --episodes 60 --max-steps 60 --seed 5300 --out local/vision_data.npz
& $python -m worldmind train --data local/vision_data.npz --out local/vision_model.pt --epochs 14 --rollout 4
& $python -m worldmind agent '请先把立方体推到目标区域，再抓起它。' --model local/vision_model.pt --policy mpc --horizon 3 --candidates 24 --iterations 2
```

数据集保存连续帧提取的 RGB-D 观测向量。默认采集单项任务和连续的先推后抓任务。同一场景的数据分到同一集合。预测窗口在技能切换处结束。视觉 MPC 在规则控制器的动作附近搜索。视觉检查点会让 `run`、`agent` 和 `benchmark` 自动启用相机。恢复步骤也使用相机观测。失去视野时，程序结束当前尝试并记录原因。

加上 `--llm-model qwen3:0.6b` 可使用本机 Ollama 将指令转换为技能顺序。加上 `--view` 可查看三维仿真。V0.4 的指令、经验数据库和状态模型用法见下文。

## V0.4 自然语言任务与经验记忆

在 Windows 上使用 CPU 运行 MuJoCo 仿真。V0.4 增加自然语言任务、技能注册、Ollama 工具调用、SQLite 经验记忆和预测超差恢复。

## 启动任务

在项目根目录打开 PowerShell。依赖安装见下方的 Windows 安装说明。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m worldmind agent '请先把立方体推到目标区域，再抓取并抬起它。'
```

当前技能是推动与抓取。可运行单项任务，也可先推动再抓取。两项技能共用一个仿真场景。抓取从推动结束时的实际状态开始。加上 `--view` 可打开 MuJoCo 窗口。

### 使用本地 LLM

启动 Ollama，准备支持工具调用的本地模型。用 `ollama list` 检查模型名称，再把该名称传给 `--llm-model`。下面以 Qwen3 为例。

```powershell
ollama pull qwen3:0.6b
& $python -m worldmind agent '先推到目标区，再抓起立方体。' --llm-model qwen3:0.6b
```

程序将任务指令发给本机 Ollama。默认接口使用原生工具调用。模型通过 `plan_manipulation` 返回技能顺序。程序先校验顺序，再执行计划。省略 `--llm-model` 时，程序使用中英文指令规则。

已安装 DeepSeek 时，可用结构化 JSON 选择同一组技能。

```powershell
& $python -m worldmind agent 'Push the cube to the goal and then grasp and lift it.' --llm-model deepseek-r1:8b --llm-format json
```

### 使用世界模型与经验记忆

使用下方训练命令生成版本 3 的世界模型权重。然后运行以下命令。

```powershell
& $python -m worldmind agent '先推动立方体，再抓取立方体。' --policy mpc --model local/model.pt
```

- 当立方体位置预测误差连续两步超过 `--prediction-error-limit` 时，系统记录实测误差。默认阈值为 0.04 米。
- 当 MPC 失败时，系统从当前技能的起始状态恢复一次，并改用规则控制器。同一任务的后续技能会等待当前技能成功。用 `--no-recovery` 可关闭这次恢复。
- `--policy auto` 在提供权重时使用 MPC。SQLite 若有同一权重、技能、步骤位置和控制配置的成功恢复记录，且质量和摩擦系数相近，程序会采用有成功记录的规则控制器。
- 程序在 `local/mission.json` 保存每次尝试的状态和轨迹，在 `local/experience.sqlite3` 保存经验。用 `--out` 和 `--memory` 指定路径。任务失败时，命令以退出码 1 结束。

## V0.3 仿真接口与训练

下文说明继续适用于 `run`、`collect`、`train` 和 `benchmark`。其中的 V0.3 交付状态是原始源码包的历史记录。

状态：源码交付；未完成 MuJoCo 物理运行验收。当前开发环境未安装 MuJoCo，且无法下载依赖。6 项核心测试通过；3 项物理测试跳过。没有真实仿真数据、训练权重或性能数字。请先在 Windows 完成物理验收，再训练模型。V0.2 模型与 V0.3 不兼容。

## 1. 系统范围

- MuJoCo 3.x，纯 CPU 物理仿真。默认无窗口，不需要 GPU、CUDA、真实机器人或 LLM API。
- 自建直角坐标机械臂（3 个移动关节 + 2 个夹爪关节），不是 Franka Panda 或六轴工业臂。姿态固定，抓取使用真实接触摩擦，不使用吸附、焊接或物体瞬移。
- Push：推动立方体至桌面目标。Grasp：夹持并提升立方体。暂不含放置任务、障碍物规避、RGB-D 视觉编码和大模型规划。
- 使用状态机进行技能切换，使用集成 MLP 进行状态预测。CEM 在模型中展开候选动作序列。MPC 执行第一项动作，再读取真实仿真状态。
- V0.2 保留在原目录。V0.3 是独立三维后端，命令风格兼容，状态及模型格式不兼容。

## 2. Windows 安装

将 ZIP 放在 D:\Projects\3d。不要覆盖旧版本。使用 PowerShell：

```powershell
Set-Location 'D:\Projects\3d'
Expand-Archive '.\WorldMind-Agent-V0.3.zip' -DestinationPath '.'
Set-Location '.\WorldMind-Agent-V0.3'
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install --upgrade pip
& $python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r requirements.txt
& $python -c "import torch,mujoco; print(torch.__version__,mujoco.__version__); print(torch.cuda.is_available())"
```

可用 Python 3.11 或 3.12 64 位。若没有 3.12，使用 `py -3.11`。也可复用 V0.2 的虚拟环境（注意新装依赖可能影响旧环境）：

```powershell
$python = '..\WorldMind-Agent-V0.1\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
```

每次重新打开 PowerShell 后，先进入 V0.3 目录并重新设置 `$python`。

## 3. 物理验收（先执行）

```powershell
& $python -m unittest discover -s tests -v
```

预期：6 项核心测试和 3 项物理测试均通过。若物理测试被跳过，则不能认定仿真可用。若 `test_scripted_both` 失败，请保留错误信息和下列轨迹，不要直接开展模型训练。脚本基线的成功率尚未在当前环境验证。

运行推动与抓取基线，分别生成轨迹文件：

```powershell
& $python -m worldmind run --task push --domain nominal --policy scripted --seed 42 --out local/push.json --plot local/push.png
& $python -m worldmind run --task grasp --domain nominal --policy scripted --seed 42 --out local/grasp.json --plot local/grasp.png
Invoke-Item '.\local\grasp.png'
```

实时三维视窗（需要 Windows OpenGL 图形驱动；无独显也可能支持。默认计算不使用渲染）：

```powershell
& $python -m worldmind run --task grasp --domain nominal --policy scripted --seed 42 --view --out local/view.json --plot local/view.png
```

如 GLFW / OpenGL 报错，删除 `--view`，运行无窗口模式。物理计算与绘图分别使用 MuJoCo CPU 和 matplotlib Agg。关闭实时窗口会中断当前回合。

## 4. 数据采集与训练

先使用小规模流程验证依赖及文件接口。下列命令仅为调试，不能用于最终论文结果。

```powershell
& $python -m worldmind collect --episodes 12 --max-steps 80 --seed 42 --out local/smoke.npz
& $python -m worldmind train --data local/smoke.npz --out local/smoke.pt --epochs 2 --hidden 32 --members 2 --rollout 2
& $python -m worldmind run --task push --policy mpc --model local/smoke.pt --seed 20000 --candidates 16 --iterations 2 --horizon 3 --out local/smoke_trace.json --plot local/smoke_trace.png
```

正式初始配置（根据 CPU 性能调整）：

```powershell
& $python -m worldmind collect --episodes 120 --max-steps 100 --seed 42 --out local/data.npz
& $python -m worldmind train --data local/data.npz --out local/model.pt --epochs 15 --hidden 96 --members 3 --rollout 4 --seed 42
& $python -m worldmind run --task push --policy mpc --model local/model.pt --seed 20000 --out local/mpc_push.json --plot local/mpc_push.png
& $python -m worldmind run --task grasp --policy mpc --model local/model.pt --seed 20000 --out local/mpc_grasp.json --plot local/mpc_grasp.png
```

无预训练权重。数据由实际 MuJoCo 交互生成。训练按回合切分，约 70/15/15；归一化只使用训练集；集成成员用训练回合有放回采样。验证集选取权重，测试集输出损失。训练窗口不跨回合。样本包含成功和失败的执行过程，不保证正负样本均衡。

## 5. 对照实验

```powershell
& $python -m worldmind benchmark --model local/model.pt --episodes 10 --seed 30000 --out local/benchmark.json
Import-Csv '.\local\benchmark.csv' | Format-Table
```

每种任务与每个分布均测试随机、规则、世界模型 MPC 三种策略。共 12 组，默认各 10 回合。使用同一组场景种子。报告成功率、Wilson 95% 区间、平均执行步数、手部接触桌面的控制步数、决策耗时和逐回合数据。碰撞指标不含正常夹爪-立方体接触和立方体-桌面接触。评估未对照 V0.2 的成功率：二维任务不同，直接比较无效。增大 `--episodes` 至 50 或 100 做正式实验；不要反复使用最终测试种子调整参数。

| 分布 | 质量 kg | 接触摩擦系数 |
|---|---|---|
| nominal | 0.08 | 1.0 |
| random（训练及同分布测试） | 0.045–0.12 | 0.65–1.3 |
| ood（分布外） | 0.14–0.20 | 0.35–0.55 |

质量变化同时调整惯量。立方体、桌面及夹爪接触面的摩擦系数均设置为同一随机值。物体初始位置和推动目标在各回合随机。质量与摩擦系数直接作为观测输入，因此这是**已知参数条件泛化**，不是未知参数在线辨识。

## 6. 接口和算法

状态 `s` 共 29 维，顺序固定：

| 索引（Python 切片） | 内容 |
|---|---|
| 0:3 | XYZ 滑动关节位置（m） |
| 3:5 | 左右夹爪位移（m） |
| 5:10 | 五个关节速度（m/s） |
| 10:13 | 立方体中心位置（m） |
| 13:17 | 立方体四元数 wxyz |
| 17:23 | 立方体自由关节速度（线速度、角速度） |
| 23:26 | 目标 XYZ（m） |
| 26 | 质量（kg） |
| 27 | 摩擦系数 |
| 28 | 任务（0 push，1 grasp） |

动作 4 维，归一化至 [-1,1]。前 3 个映射到 XYZ 绝对位置目标，第 4 个映射至双指闭合位移目标。不是关节力矩。MuJoCo 时间步 0.002 s，每次控制执行 50 个物理步，即 0.1 s。位置执行器带力限制。

世界模型：输入 33 维，隐藏层 96×96，输出 24 维（23 维动态状态残差 + 1 风险 logit）。每步保持目标和物理参数不变，并重新归一化四元数。训练使用多步状态误差及风险二元交叉熵。四元数损失区分姿态而非符号。集成模型的立方体位置预测分歧作为不确定性代理，未校准为概率。

CEM：每次使用 48 个候选序列，预测 5 步，3 轮迭代，精英比例约 20%。候选序列包括根据预测状态计算的规则提议及上一轮移位解。规划代价包括技能目标跟踪、终端任务距离的逐步代价、风险、不确定性、偏离规则动作惩罚及预测越界惩罚。执行阶段仅执行首项动作。MPC 不在规划阶段调用真实 MuJoCo 转移函数。规则、MPC 使用相同高层状态机，区别在低层动作选择；因此结果不能单独证明高层 Agent 贡献。

Push 成功：立方体中心 XY 距目标小于 0.04 m，且 Z 小于 0.06 m，连续 3 个控制步。Grasp 成功：立方体 Z 高于 0.14 m，XY 偏移小于 0.08 m，且两指均接触立方体，连续 3 步。离桌或超时判定失败。成功条件从实际物理状态计算，不从模型预测计算。

## 7. 文件

- `worldmind/assets/arm.xml`：MJCF 模型、桌面、立方体、目标、执行器。
- `worldmind/env.py`：物理仿真、随机化、成功判定。
- `worldmind/spec.py`：状态和动作契约。
- `worldmind/agent.py`：技能状态机、规则基线与恢复。
- `worldmind/data.py`：数据采集与连续窗口。
- `worldmind/model.py`：多步集成训练和推理。
- `worldmind/planning.py`：CEM/MPC。
- `worldmind/run.py`：执行、轨迹、对照实验。
- `worldmind/cli.py`：CLI。
- `tests/test_core.py`：核心和物理验收。
- `artifacts/`：实际核心测试日志及验证环境记录，不含仿真成绩。

## 8. 故障排查与验收

1. `ModuleNotFoundError: mujoco`：检查虚拟环境，安装 requirements.txt。
2. XML 编译或物理测试错误：保留完整错误堆栈、MuJoCo 版本和测试日志。XML 只通过标准 XML 语法检查，尚未由 MuJoCo 编译器实测。
3. 抓取失败：查看 `grasp.json` 中的 `phase`、`bilateral`、`s[10:13]`。若闭合阶段无双指接触，首先检查夹爪几何、闭合位置和接触参数；不要提高任务成功判定阈值来掩盖失败。
4. 训练损失不稳定：增加采集回合；检查各任务数据、接触事件和失败覆盖；降低训练展开步数。
5. MPC 不优于规则控制器：保留实际结果，分析多步误差和代价。不要将规则提议或先验的效果误归因于学习模型。

官方接口参考：https://mujoco.readthedocs.io/en/stable/python.html 和 https://mujoco.readthedocs.io/en/stable/XMLreference.html 。
