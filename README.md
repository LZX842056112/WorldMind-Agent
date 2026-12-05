# KineWeave · 具身智能与世界模型研发平台

**V3.0.0-RC1 | CPU-only | MuJoCo | Research candidate**

KineWeave（原 WorldMind-Agent）将虚拟机器人、世界模型、任务规划、技能执行、经验学习和可视化工作台集成到同一研发工程。项目不需要实体机器人、独立 GPU 或外部 LLM API。既有 `worldmind` Python 命名空间、CLI、模型权重和历史实验保持兼容。

本版本以 V2.0.1 为基线。新功能已经过离线软件验证，但未完成新的 MuJoCo 物理验收。请勿将 RC1 视为全部研发目标已经实现或经过验证的正式版。

## 1. 功能入口

| 模块 | 入口 | 当前范围 |
|---|---|---|
| KineWeave Studio | `worldmind.studio.main:app` | Web 工作台、任务队列、实时记录、真实混合工作站及明确标注的 Mock 任务 |
| 混合工作站 | `python -m worldmind.workcell` | 保留原固定序列：积木推动、堆叠和水果分拣 |
| 目标驱动工作站 | `python -m worldmind.nextgen run` | 根据四种受控目标搜索技能顺序，逐技能验证和重新规划 |
| 图世界模型 | `worldmind.nextgen.models.GraphModel` | 可变节点、掩码消息传递、多步位置预测 |
| 概率世界模型 | `worldmind.nextgen.models.FullRSSM` | 29 维状态预测，先验/后验、采样及概率区间诊断 |
| 融合控制实验 | `--experimental-fusion` | GRU 基线 CEM 加图预测非目标漂移与 RSSM/GNN 分歧；仅仿真实验显式启用 |
| 主动探索 | `collect-active` | 按失败、覆盖与模型分歧调度旧多物体场景 |
| 数据与训练 | `collect-workcell`, `train`, `baseline` | 独立种子采集、训练、验证与报告 |
| 模型登记 | `registry` | 文件哈希、候选登记、回退到原 GRU；不允许自动部署 |
| 双关节臂研究 | `dual-reach` | 独立双臂 3+3 关节的末端到达基准；不是抓取或交接 |
| 特征潜空间模型 | `FeatureJEPA` | 结构化 RGB-D 状态特征预测，EMA 目标编码器与位置探针；不是原始视频 JEPA |
| ChromaPick | `python -m worldmind.chroma.main` | 保留原独立水果分拣和布局看板 |

## 2. Windows 安装

在项目目录中打开 PowerShell。使用压缩包时，先把 `KineWeave-V3.0.zip` 解压到独立目录，再进入解压后的项目目录。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements-dev.txt
& $python -c "import torch,mujoco,langgraph; print(torch.__version__,mujoco.__version__,torch.cuda.is_available())"
```

如需创建虚拟环境，使用 64 位 Python 3.12。

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r requirements-dev.txt
```

物理仿真可使用 CPU。RGB-D 观测仍需要兼容的 OpenGL 渲染环境。图形驱动异常时，应解决渲染问题，不要用仿真真值替代 RGB-D 观测后声称完成视觉验证。

## 3. 运行

### 3.1 Studio 工作台

使用 Node.js 22.12 或更高版本构建前端，再启动工作台。

```powershell
npm.cmd --prefix apps/web ci
npm.cmd --prefix apps/web run build
& $python -m uvicorn worldmind.studio.main:app --host 127.0.0.1 --port 8870
```

打开 http://127.0.0.1:8870/ 。默认固定混合工作站保留。也可在指令输入框输入：

```text
goal: at orange; stack green orange; sort apple; sort plum
```

中文指令可用 `目标：到达橙色；堆叠绿色到橙色；分拣苹果；分拣李子`。可以只输入其中部分目标。Studio API 使用 `/api/v1/runs`。`goal:` 和 `目标：` 前缀触发目标执行器。无前缀的既有指令通过任务目录匹配。

### 3.2 命令行

```powershell
& $python -m worldmind.workcell --seed 42 --out local/v30/legacy.json
& $python -m worldmind.nextgen run 'goal: at orange; stack green orange; sort apple; sort plum' --seed 42 --out local/v30/mission.json
& $python -m worldmind.nextgen run 'goal: sort apple; sort plum' --seed 43 --out local/v30/sort.json
```

研究候选融合控制（显式选项；未验收；仅仿真）：

```powershell
& $python -m worldmind.nextgen run 'goal: at orange; stack green orange' --experimental-fusion artifacts/v30_candidates --seed 1200000 --out local/v30/fusion.json
```

默认仍使用既有 GRU、规则放置、几何守卫与实际接触检查。融合模型不使用未经校准的风险 logit。水果使用已知仿真属性分类与 weld 辅助夹持。高层目标核验使用仿真真值，并记录来源。独立的 `Place/Release` 通用技能及任意堆叠关系尚未注册；只封装实际已有的复合技能。双臂 Mock 仍不是物理双臂。

## 4. 统一验收

无需逐个版本验收。详细流程见 [统一验收](docs/VALIDATION.md)。

```powershell
& $python scripts/validate_v30.py
```

脚本在 `local/v30/acceptance-<时间戳>` 生成独立报告和日志。默认运行旧核心与新增模块测试、旧工作站、关节双臂到达、主动采集、混合场景训练/验证/留出采集、候选训练、基线比较、登记、配对控制及风险压力诊断。

先仅执行离线检查（不需要 MuJoCo）：

```powershell
& $python scripts/validate_v30.py --offline
```

浏览器验收：先在另一个 PowerShell 启动 Studio，安装 Playwright Chromium（如未安装），然后增加 `--browser`：

```powershell
npm.cmd --prefix apps/web exec -- playwright install chromium
& $python scripts/validate_v30.py --browser
```

脚本不会自动部署新模型。`physical_acceptance_passed`、`all_gates_passed` 与 `research_control_authorized` 是不同状态。退出码 2 表示有验收门槛未满足，不等于程序崩溃。查看 `summary.json` 及各阶段日志定位问题。

## 5. 实际离线研究结果

交付的三个候选模型使用上传工程中 V2.0 历史真实仿真数据训练 18 轮。训练/验证/留出任务分别为 24/8/16，四步窗口分别为 326/110/214。所有角色场景种子不重叠。该留出集此前用于研发诊断，不能视为全新的独立实验。

| 预测对象 | 四步 RMSE | 同窗口位置保持基线 |
|---|---:|---:|
| GNN 橙色积木 | 31.01 mm | 54.74 mm |
| GNN 绿色积木 | 62.96 mm | 100.78 mm |
| RSSM 当前操作物体 | 31.19 mm | 114.69 mm |
| 特征 JEPA 当前操作物体 | 30.14 mm | 114.69 mm |
| GRU 当前操作物体（冷启动） | 40.04 mm | 114.69 mm |

RSSM 四步位置区间经验覆盖率约 86.9%，目标为 90%。训练、验证、留出轨迹的接触风险正样本均为零。没有足够数据证明风险预测可用。JEPA 模型的一步预测仍劣于位置保持基线。三种候选模型均未完成新物理控制验收。上述数据不是控制成功率，且模型训练样本及历史上下文不完全匹配，不能解释为严格架构优劣比较。

本次 Linux CPU 核心回归 109 项：87 通过，22 因缺少 MuJoCo 跳过；新增离线测试 16 项全部通过，另有新增双臂物理契约测试跳过。Studio/ChromaPick 独立测试 27 项通过（另有 2 个子测试）。完整 pytest 收集因缺少 MuJoCo/LangGraph 仍有错误；Windows、浏览器及新物理任务尚未验证。

## 6. 文档及目录

- [架构与接口](docs/ARCHITECTURE.md)
- [统一验收及复现](docs/VALIDATION.md)
- [数据协议与来源](docs/DATA_PROTOCOL.md)
- [版本变更](docs/CHANGELOG.md)
- [后续研发路线](docs/ROADMAP.md)
- [旧版审查与文档归档](docs/history/)

```text
KineWeave/
  worldmind/nextgen/       # 新研发模块与统一命令行
  worldmind/studio/        # 原 Web 后端
  worldmind/chroma/        # 原水果分拣
  worldmind/assets/        # MJCF 与新双关节臂模型
  apps/web/                # React / TypeScript 与预构建文件
  artifacts/               # 历史权重、新候选权重、测试与实验记录
  local/                   # 保留的历史数据和本地实验目录
  scripts/validate_v30.py  # 统一验收
  tests/test_nextgen.py    # 新增测试
  docs/                    # 新说明及旧文档归档
```

项目名称为本次选定的研发名称，未进行商标或域名可用性审查。原 Python 包名、API 路径及模型文件标识保留是有意的兼容设计。第三方许可证及已有资产来源说明保持原样。
