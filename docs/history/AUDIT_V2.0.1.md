# WorldMind-Agent V2.0.1 工程审查及研发路线

审查对象：用户上传的 WorldMind-Agent(3).zip，比较基线：此前交付的 WorldMind-Agent-V2.0.zip。

## 结论
V2.0 的既有验收通过。新增混合工作站和 Studio 已有本地验收记录；本次新增的修补仍需 Windows/MuJoCo 回归。建议将 V2.0.1 作为独立候选基线，不覆盖原工程，不修改已验收权重。

## 上传的证据
- local/v20/validation-20261203-214428-508/summary.json：通过。v14 4/4、v15 3/3、v20 32/32（24 个可执行目标成功、8 个不可达目标零步拒绝）；baseline/context 各 16/16 验收，均 272 控制步。上下文技能模型未显示独立收益。
- 同目录 train/val/holdout、candidate/fit.json、shadow.json：24/8/16 个任务；416/140/274 条有效状态转移；本批风险正样本数均为 0。原报告平均节点误差门槛通过；橙色节点 16.73 mm 对比位置保持 13.59 mm，退化约 23.13%。新诊断不改变历史门槛。
- local/studio-verification/workcell-release-seed42.json：4 个技能成功、3 个目标成功，165 控制步，16.6 s 仿真时间，零触桌和额外接触。旧 workcell-seed42.json 记录李子放置失败，保留以供回归。
- local/studio-verification/worldmind-tests.log：86 项通过；chroma-final-tests.log：132 项通过；studio-final-tests.log：23 项通过；browser-final-tests.log：5 项通过。以上为用户上传的历史日志，并非本次重跑。
- chroma-run.log：种子 4 的独立分拣 16/16，1 次降级、0 次重试。

## 本次修改
1. env.py：在共享物理推进接口校验 4 维有限动作，每个物理子步校验 qpos/qvel；防止放置路径绕过旧 step() 的非有限状态校验。保留正常动作的物理控制逻辑。
2. graphwm.py、v2.py：增加逐节点误差不退化诊断、遗漏转移与风险正样本统计；保留原平均误差指标及历史验收语义。风险正样本缺失或末端失败缺少下一帧时，不能使用低 Brier 分数作为安全证明。
3. studio/availability.py、studio/main.py：分别暴露任务队列就绪与物理依赖/权重文件可用性；依赖或权重缺失时拒绝真实工作站入队（HTTP 503）。此预检查不验证 OpenGL，不保证模型可加载。
4. scripts/validate_all.ps1、requirements-dev.txt：统一验收覆盖根 tests、Studio pytest、ChromaPick tests，加入 pytest/httpx 依赖及 JUnit 报告。浏览器测试仍需另行执行。
5. tests/test_audit_v201.py：新增 6 个可离线运行的回归用例；Studio 新增 1 个 API 用例（本环境未能运行）。版本号更新为 2.0.1。

## 本次实测
- 核心回归：92 项，71 通过，21 跳过，0 失败。
- 独立选择的 Studio/ChromaPick 测试：27 项通过，另有 2 个 subtests 通过；不与旧日志合并。
- 全量 pytest 收集：受 MuJoCo、LangGraph 缺失阻塞（9 个收集错误）。尝试安装 MuJoCo 未找到可用分发包；没有运行完整后端或真实物理测试。前端未重新构建，保留上传的 dist，未运行 Playwright。
- 重跑 GNN/RSSM 留出推理：artifacts/v201_shadow_recheck.json。训练、验证、留出、GNN、技能权重文件哈希匹配；原 GRU 未修改。

## 尚未解决的架构限制
- 混合工作站采用固定 PLAN，不是通用 LLM/层次规划；积木使用 GRU + MPC，水果根据已知物体属性和仿真位置执行规则分类；水果持有阶段使用 MuJoCo weld 约束辅助，不是纯摩擦抓持。放置/堆叠尚未成为可组合的通用技能。Studio 其余 6 项为 Mock，不是物理仿真；RoboTwin 独立专家脚本需要外部环境。
- 当前 RSSM/GNN 只旁路评估，未获控制权限；GNN 固定四节点和单步位置预测，无法直接表达水果工作站。训练/验证/留出均未覆盖风险正样本。
- Studio 中物理工作站使用固定控制预算，Mock 的 execution_horizon 等参数并不等效用于真实工作站；后续统一任务规范时应区分。当前未更改前端或真实控制策略。

## 新研发路线（建议，非已实现功能）
| 版本 | 目标 | 验收门槛（拟定） |
|---|---|---|
| V2.0.1 | 工程加固、证据可追溯 | 全量 Python 与浏览器测试；原工作站 seed42、Chroma seed4 和 V2.0 门槛无退化 |
| V2.1 | 统一任务与技能运行时、Studio 真实任务接入 | Push/Grasp/Place/Release/Stack/Sort 同接口；可组合目标、取消/失败/恢复一致；Mock 与物理明确区分 |
| V2.2 | 工作站数据协议及可变节点图世界模型 | 统一 observation/action/next_observation/contact/skill/terminal；至少 100 回合、独立按种子分组；保留失败末端风险标签；逐对象 1/4/8 步误差优于保持基线 |
| V2.3 | RSSM 概率预测及风险校准 | 按相同数据与预测窗口对比 GRU；报告 NLL/覆盖率/校准误差，安全标签含正负样本；未通过只旁路 |
| V2.4 | 图模型与概率模型约束 MPC | 独立物理配对实验，目标成功率不低于 GRU，风险事件不增加，记录 P50/P95 CPU 延迟 |
| V2.5 | 技能级模型与开放目标规划 | LLM 输出结构化目标与技能前置条件，Beam Search/再规划；至少 3 种跨物体多技能目标，规则序列基线对照 |
| V2.6 | 不确定性主动采集、模型注册与回滚 | 与均匀采集同预算对比，冻结留出集，版本晋升人工确认，失败可回滚 |
| V2.7 | 可选真实关节机械臂/双臂后端 | 先在 MuJoCo CPU 单臂验证，再评估双臂；RoboTwin 作为独立可选基线，非强制依赖 |
| V2.8 | 轻量视觉潜空间预测 | 冻结视觉编码器或小模型，测试遮挡、颜色变化、未知对象；不要求训练大视频模型 |
| V2.9 | 统一科研基准与消融 | 固定协议、多个独立种子、置信区间、失败类别与资源消耗；记录版本/数据/模型哈希 |
| V3.0 | 完整 CPU 仿真 Agent 研究平台 | 真实任务规划、预测控制、技能学习、版本管理与 Studio 统一闭环；所有门槛通过后才称正式版 |

开发优先级：统一真实技能接口和数据契约 > 训练更多模型 > UI 装饰或增加多 Agent。保持原有直角坐标机械臂为快速科研基线；不需要购买硬件或独立 GPU。
