# WorldMind-Agent V2.0.1

本版本为对上传整合工程的审查修订，原权重和历史验收记录保持不变。详见 [审查与新版路线](AUDIT_V2.0.1.md)。本次未完成 Windows 物理回归。

## 修订版验证

```powershell
$python = '..\WorldMind-Agent\.venv\Scripts\python.exe'
& $python -m pip install -r requirements-dev.txt
& $python -m pytest -q tests worldmind/studio/tests worldmind/chroma/tests
```

浏览器验收：启动下文的 Studio 服务后，另开 PowerShell，执行 `npm.cmd --prefix apps/web ci`、`npm.cmd --prefix apps/web run build`，再执行 `npm.cmd --prefix apps/web exec -- playwright install chromium`（如未安装浏览器）和 `npm.cmd --prefix apps/web run test:e2e`。预构建 dist 源于上传工程，本次未重新构建。

真实工作站使用固定计划，水果抓取含 weld 约束辅助，分类使用已知仿真属性。其余目录任务为 Mock 演示。RSSM/GNN 尚不参与物理控制。

## 整合工作台

WorldMind Studio 在同一条 MuJoCo 轨迹上推移橙色积木、堆叠绿色积木，再把苹果和李子放入各自的箱子。积木推移和抓取使用 WorldMind 的 RGB-D 观测和 GRU 控制。水果使用 ChromaPick 的分类、夹持和落箱逻辑。浏览器工作台、任务队列和运行记录来自 Motus Agent Studio。

在项目根目录运行以下命令。前端构建需要 Node.js 22.12 或更高版本。Python 环境需要安装 PyTorch 和 `requirements.txt` 中的依赖。混合场景的夹持约束需要 MuJoCo 3.2.3 或更高的 3.x 版本。[MuJoCo 版本说明](https://mujoco.readthedocs.io/en/3.2.3/changelog.html)

```powershell
$python = '.\.venv\Scripts\python.exe'
npm.cmd --prefix apps/web ci
npm.cmd --prefix apps/web run build
& $python -m uvicorn worldmind.studio.main:app --host 127.0.0.1 --port 8870
```

打开 [本机工作台](http://127.0.0.1:8870/)，运行默认任务「推移、堆叠和分拣」。工作台显示初始画面、动作阶段和物理报告。运行记录保存在 `local/studio`。目录中的双臂交接等演示使用原 Motus 模拟模型。RoboTwin 专家脚本位于 `scripts/robotwin_stack.py`。

命令行可直接运行同一混合场景。完整的 ChromaPick 水果分拣也使用这个 Python 环境。第二条命令执行一轮分拣，并保存每个水果的结果。

```powershell
& $python -m worldmind.workcell --seed 42 --out local/workcell-seed42.json
& $python -m worldmind.chroma.main --no-dashboard --no-record --seed 4
```

在 ChromaPick 命令中省略 `--no-dashboard` 即可打开布局编辑和实时分拣看板。浏览器地址为 [本机分拣看板](http://127.0.0.1:8765/)。

## V2.0 原科研基线（历史设计说明）

## 1. 交付范围

基线为 V1.5 完整工程。保留 V1.3 GRU 模型、旧版 CLI、V1.4 场景图、V1.5 层次规划。新增代码均使用 CPU。无新第三方依赖。

| 版本 | 实现 | 当前状态 |
|---|---|---|
| V1.6 | 四维场景特征、近邻技能代价学习、成功技能组合挖掘 | 软件测试通过；真实数据拟合待本地完成 |
| V1.7 | Gaussian RSSM（GRU、先验、后验、重参数化、KL、先验展开损失） | 已用历史 RGB-D 数据训练；只预测位置与触桌风险 |
| V1.8 | 四节点 GNN 消息传递，预测手部与双物体位置、接触风险 | 合成接口测试通过；真实多物体训练待本地完成 |
| V1.9 | 8 类场景的主动采集调度，失败优先及覆盖奖励 | 软件测试通过；真仿真采集待本地完成 |
| V2.0 | 统一采集、拟合、留出评估、配对物理验收和旁路预测 | 科研候选；不自动部署 |

仅支持原有 Push、Grasp 和终端持有。技能组合挖掘不是发现新低层动作，未实现放置、释放、堆叠和绕障推物。宏技能仅记录，不直接执行。RSSM/GNN 不进入 MPC 控制路径，GNN 目前是单步位置模型，不预测完整动力学状态。主动采集依据任务结果，尚未使用模型不确定性闭环选择场景。V2.0 为开发里程碑，不代表完整自演化系统已验收。

## 2. Windows 快速启动

将 ZIP 下载至 `D:\Projects\3d`。不要覆盖原项目。

```powershell
Set-Location 'D:\Projects\3d'
Expand-Archive '.\WorldMind-Agent-V2.0.zip' -DestinationPath '.'
Set-Location '.\WorldMind-Agent-V2.0'
$python = '..\WorldMind-Agent\.venv\Scripts\python.exe'
& $python -c "import torch,mujoco; print(torch.__version__,mujoco.__version__)"
& $python -m unittest discover -s tests -v
```

如果原环境不在该路径，请修改 `$python`。创建新环境的命令：

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r requirements.txt
```

无窗口物理计算不需要 GPU；RGB-D 相机仍需要兼容的 OpenGL 驱动。如果视窗失败，删除 `--view`；如果离屏渲染失败，检查显卡驱动和 MuJoCo 渲染配置。不要用真值位置绕过 RGB-D 错误。

## 3. 统一验收（以后执行）

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\validate_all.ps1 -Python $python
```

脚本创建独立结果目录 `local/v20/validation-*`。依次检查依赖、运行全部测试、运行 V1.4 和 V1.5 物理验收、采集训练和验证数据、拟合 GNN 与技能统计、采集独立留出数据、执行旁路评估、运行 V2.0 基线与上下文策略配对验收。默认训练 24、验证 8、留出 16 个任务，V2.0 配对物理验收 32 个任务。使用 `-Episodes 10 -TrainEpisodes 80 -ValidationEpisodes 24 -HoldoutEpisodes 40` 扩大实验。重复执行固定种子只是复现，不是新的独立实验。任何数据采集/训练异常终止脚本；物理门槛退出码 2 被记录并继续运行其他阶段。`summary.json` 中通过不等于 RSSM/GNN 获得控制权限。上传工程的原脚本已在 Windows 验收通过；本次修改后的全量测试脚本尚未在 Windows 运行。

## 4. 分步运行

```powershell
& $python -m worldmind.v2 run 'at orange; at green; hold green' --rssm artifacts/v17_rssm.pt --out local/v20/mission.json --view
```

RSSM 指标在任务结束后计算，不修改动作。该命令不需要 GNN 权重。

```powershell
& $python -m worldmind.v2 collect --role train --seed 500000 --episodes 24 --out local/v20/train.json
& $python -m worldmind.v2 collect --role val --seed 600000 --episodes 8 --out local/v20/val.json
& $python -m worldmind.v2 fit --train local/v20/train.json --val local/v20/val.json --out local/v20/candidate
& $python -m worldmind.v2 collect --role holdout --seed 700000 --episodes 16 --out local/v20/holdout.json
& $python -m worldmind.v2 evaluate --train local/v20/train.json --val local/v20/val.json --holdout local/v20/holdout.json --candidate local/v20/candidate --rssm-path artifacts/v17_rssm.pt --out local/v20/shadow.json
& $python -m worldmind.v2 verify --skill-path local/v20/candidate/skills.json --seed 800000 --episodes 2 --out local/v20/acceptance.json
```

检查 `acceptance.json` 的 `all_gates_passed` 和 `shadow.json` 的 `persistence_nonregression`。如果不通过，不启用候选技能模型。通过后可手动使用：

```powershell
& $python -m worldmind.v2 run 'at orange; at green; hold green' --skill-path local/v20/candidate/skills.json --graph local/v20/candidate/graph.pt --rssm artifacts/v17_rssm.pt --out local/v20/candidate_mission.json
```

回退：删除 `--skill-path`，原 GRU 与几何技能模型保持不变。RSSM 和 GNN 参数始终仅用于任务后预测评估。所有新命令拒绝覆盖已存在的输出。

## 5. RSSM 历史训练与复现

```powershell
& $python -m worldmind.v2 rssm-train --epochs 10 --out local/v20/rssm.pt --report local/v20/rssm.json
$env:PYTHONPATH = '.'
& $python scripts/compare_historical.py --out local/v20/historical_comparison.json
```

比较脚本使用交付的模型，不使用上一步重新训练的权重。原始训练/验证/测试划分 42/9/9 回合。300 个历史测试窗口四步 RMSE：RSSM 50.54 mm，GRU 42.78 mm，位置保持基线 87.05 mm。RSSM 起始只用当前观测，GRU 有历史 burn-in，训练数据不同，不是严格参数匹配消融。RSSM 概率离散程度未校准；历史结果不代表独立泛化。相关报告位于 `artifacts/v17_rssm.json` 与 `artifacts/v20_prediction_comparison.json`。

## 6. 数据与控制契约

- RSSM：输入 29 维状态与 4 维动作；确定性隐状态 48，随机潜变量 16；输出 3 维物体位置和触桌 logit。训练后验可用下一观测，预测展开仅用先验。历史测试不用于梯度更新或最优 epoch 选择。
- GNN：节点顺序 hand、orange、green、obstacle。节点输入包含位置、节点 ID、动作、目标标记。完全有向图去除自环；消息包含相对位置；障碍物位置固定。输出四节点位置及接触风险 logit。训练与验证按场景种子隔离；留出数据只用于评价。
- 上下文技能：按手到物体、物体到目标、物体到另一物体及障碍物距离检索，至少 3 个不同种子的邻居。无足够证据退回 V1.5 的几何代价。成功组合至少出现在 3 个不同种子。零步拒绝没有可用技能轨迹，不参与技能拟合。
- 主动课程：优先未访问场景，其次平滑失败比例加覆盖奖励。阻塞完整目标的零步安全拒绝计为正确。验证与留出采用固定循环，不根据结果选样。
- 候选验收：训练、验证、留出、最终物理测试使用不同种子范围（500000、600000、700000、800000 段）。检查模型哈希与训练/验证数据哈希。不是加密签名或防恶意篡改机制。固定种子和门槛是初始研究设计。

## 7. 已验证与未验证

Linux CPU 环境已运行 83 项测试，65 项通过，18 项因 MuJoCo 缺失而跳过，无失败。新增 10 项均通过，GNN 拟合测试使用合成数据仅验证软件。RSSM 完成真实历史数据 CPU 训练。V1.4–V2.0 新物理实验、GNN 实际训练、技能拟合、Windows 脚本均待本地验证。未生成虚假物理成绩或 GNN 权重。V1.3 权重保持不变。
