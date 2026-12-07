# 工业化路线与当前交付边界

> 仓库发布说明：本文的 `.digalpha` 报告链接仅适用于原本地研究目录，实验数据不随 Git 分发。可直接查看的历史验收证据见 [0.25.1 JSON](evidence/release-0.25.1.json)，新克隆的运行方式见 [README](../README.md)。

当前为 0.25.1，用户已确定交付目标是当前 Windows 电脑上的单机研究系统，研究目录限制 32 MiB。验收范围及八项不可跳过的检查见[单机验收标准](single_machine_acceptance.md)，操作步骤见[运行手册](operations.md)。研究以美国公开组合与文献为主，不调用 LLM API，不批量缓存股票或分钟行情；这不等于对多机服务或可交易个股 alpha 的认证。

该范围的[最终验收](../.digalpha/run-20261207T125651Z-80bbdd6a.html)已全部通过：378 项离线测试、安装交付、八步真实研究及恢复、349 份工件归档恢复后五份数值复核、64 个连续作业，以及环境／真实库／不可变性检查。当前活动目录约 27.2 MiB；以下保留实际能力、运行约束及超出本轮范围的扩展项。

## 参考的开源设计

2026-12-07 核对以下一手仓库，借鉴接口与验证原则，没有安装这些框架、复制其数据或执行第三方策略：

| 参考 | 借鉴内容 | 当前落地 |
|---|---|---|
| [Qlib Workflow](https://github.com/microsoft/qlib/blob/main/docs/component/workflow.rst)、[Recorder](https://github.com/microsoft/qlib/blob/main/qlib/workflow/recorder.py) | 配置驱动研究流程；一次运行独立记录参数、状态、指标和工件 | TOML 配置、操作白名单、工作流事件及工件 SHA256 |
| [OpenSourceAP](https://github.com/OpenSourceAP/CrossSection)、[SignalDoc](https://github.com/OpenSourceAP/CrossSection/blob/master/SignalDoc.csv) | 科学设定与运行配置分开，因子可回溯到研究定义 | 版本化研究契约，绑定文献、实现差异、窗口、可用滞后、方向、成本及主要对照 |
| [Alphalens 数据校验](https://github.com/stefan-jansen/alphalens-reloaded/blob/main/src/alphalens/utils.py) | 时间对齐、覆盖损失解释和拒绝门槛 | 月度完整日历和数据覆盖闸门，不填补缺失，不按事后收益筛除样本 |
| [PyPA 打包规范](https://packaging.python.org/en/latest/tutorials/packaging-projects/)、[GitHub Actions Python](https://docs.github.com/en/actions/tutorials/build-and-test-code/python) | 从安装后的包验证交付，而不只从源码运行 | 离线 wheel 构建安装、工作区外命令核验、跨平台 CI 配置 |

这里没有照搬外部项目的价格前填、全样本前瞻收益过滤或自动模型搜索。框架的功能丰富程度也不是本系统已达到同等成熟度的证据。

## 配置和科学契约

入口为 `python -B -m digalpha workflow CONFIG.toml`。配置限制 64 KiB、1..16 个顺序步骤，只接受 `schema_version/name/allow_network/steps` 及各步骤的已知字段。整数不接受布尔值代替，未知参数、重复 ID、未来依赖、路径逃逸和不允许的操作在执行前拒绝。

当前接入七种操作：

- `synthetic_seasonality`：内存生成工程测试样本，支持明确种子与重采样次数。
- `seasonality_study`：读取三个固定的美国公开月度源，必须在配置中明确 `allow_network=true`。
- `verify_study`：复核前一步或本地已有报告；支持已有回放器覆盖的各研究类型，保持离线。
- `factor_mixture`、`size_momentum`、`size_hedge`、`hedge_controls`：从绑定哈希的已有报告读取月度输入，统一保存来源、科学契约、覆盖和运行信息；支持研究之间的类型约束依赖，再接独立复核。

所有工作流都不提供任意 Python 模块、shell、pickle 或 LLM 调用入口。网络策略默认关闭，真实数据步骤也仅允许三个预设 HTTPS 地址的 GET；内层策略不能扩大外层权限。该保护作用于内置数据请求器，不宣称是操作系统网络沙箱。

`research_contracts.py` 将文献与科学参数独立版本化并计算哈希。每份新工作流研究结果保存契约和覆盖审计，计划去重保存相同契约。季节性要求 49 个行业及五列因子完整、1969-07 起连续月历、324 月开发期、至少 24 月评价期；零缺失、零前填、零事后收益过滤。报告明确区分 240 月预热、开发前未使用月份、开发与评价月份。完整行业组合数据不等于完整个股历史池或历史时点数据。

新增四类操作固定 1964-01 起月历、至少 24 月评价期，文献条目保留完整来源快照。覆盖 schema v2 按研究分段：大小盘动量为 600 月历史／36 月过渡，融合和原对冲为 312 月校准／324 月过渡，静态对照区分 312 月输入前史／324 月开发期目标。不能用相同分段名称暗示不同方法拥有相同训练过程。

## 运行、恢复与失败

工作开始前生成 job ID，保存规范配置、实现代码、运行环境、目录卡、研究契约及外部输入哈希。事件是有顺序和前序哈希的不可变小型 JSON：`planned → step_started → step_succeeded → completed`；失败／中断另有事件，恢复须显式使用原 job ID。

每个步骤必须同时产生 JSON 和 HTML，确认大小与 SHA256 后才提交 `step_succeeded`。恢复前重新检查配置、代码、环境、目录卡、研究契约以及已提交步骤的输入输出；有变化就拒绝复用。完整成功的工作流再次恢复只核验，不重复计算或写事件。尚未提交的步骤可以重试，旧失败和残留产物保留。

0.25.1 还比较当前源文件与该进程加载时的指纹，源码改变后拒绝启动任何新工作流；升级必须重启进程。取消请求在步骤开始及提交前生效，取消为终止状态。导出在所有写锁／任务锁可获取时进行，包含有界清单和哈希，恢复先验证完整暂存目录再发布，不覆盖旧目录或删除原研究。

跨进程排他使用 Windows/Linux 内核文件锁，进程退出即释放；一字节 lease 文件保留以避免删除竞争。状态查询读取事件并检查锁，不因旧文件就推断进程仍活跃或已经死亡。恢复失败任务的校验阶段也显示正在运行，而非停留在旧失败状态。

0.24 将底层写入和计划登记也迁到内核锁，使用持久保留的零字节 `.write.lease`／`.experiment.lease`。旧版排他创建锁残留时拒绝继续，由操作方核查；不按文件时间自动破锁。测试已经覆盖进程强制结束后的锁释放，不把本地锁行为推广到网络文件系统。

每个事件最多 64 KiB，每个 job 最多 512 个事件。新运行及未完成恢复要求保留 128 KiB 事件／失败空间，研究操作的有效容量相应降低。整个研究目录继续受 32 MiB 限制，单份报告最多 2 MiB。这个预留只约束本工作流执行；其他旧命令或外部进程仍可能消耗剩余空间。

多文件发布不是文件系统事务。存储器先写好并刷新全部临时文件，再逐文件发布；发布途中进程退出或磁盘故障仍可能留下部分工件。只有成功事件代表步骤提交，系统不承诺 exactly-once。未提交的报告可能需要人工审查，也不会被自动删除、自动认定成功或无条件当作新证据。

0.24 的因子库将上述规则变为强制接纳条件：工作流结果须匹配成功提交、任务／步骤／尝试号及实现指纹；JSON 和 HTML、所有登记输入重新检查哈希。未提交结果和无效配对单独展示，不累计因子证据；提交链损坏直接拒绝构建。摘要缓存也每次执行该检查。发布器自动绑定来源与发布模式，避免操作模块遗漏字段后被误当成普通历史报告。旧版成对报告仍保留，但明确没有工作流提交证明。

## 操作示例

```powershell
# 验证配置，不创建研究目录或执行任务
python -B -m digalpha workflow examples/workflows/synthetic-seasonality.toml --validate-only

# 内存合成样本 → 固定研究 → 独立复核，不联网
python -B -m digalpha workflow examples/workflows/synthetic-seasonality.toml

# 明确允许三个公开源的真实月度研究
python -B -m digalpha workflow examples/workflows/us-seasonality.toml

# 复核本工作区已有结果；其他工作区须替换配置中的报告文件名
python -B -m digalpha workflow examples/workflows/verify-existing.toml

python -B -m digalpha workflow-status JOB_ID
python -B -m digalpha workflow examples/workflows/verify-existing.toml --resume JOB_ID
python -B -m digalpha doctor
```

`doctor` 只读检查预算、严格 JSON、报告身份、JSON/HTML 配对、遗留文件、瞬时锁状态及工作流提交链和关联哈希，并列出未接纳报告，不自动修复。它不代替数值回放，也不认证源数据真实性；核验稳定库存应先停止写入。

## 交付检查

```powershell
python -B tools/check_distribution.py --unit-tests
python -B tools/check_distribution.py
python -B tools/check_release.py --store .digalpha
```

第一条运行全套单元测试并禁止 Python 网络审计事件；第二条仅用已安装构建工具，在临时目录离线生成 wheel、`--target` 安装，再从工作区外核验命令、版本、资源、完整合成研究／独立复核、重复恢复和快照恢复。导入／查询阶段禁止写文件，研究只写入临时工作目录，安装目录内容不变，临时产物在退出后清理。第三条运行单机配置的八项完整验收。这个测试保护不等于操作系统沙箱。

GitHub Actions 已配置 Windows/Linux × Python 3.11/3.13。依赖安装步骤需要包索引；测试与打包检查本身离线。当前未上传或触发远程 CI，不能把本地通过表述为整个矩阵已通过。

0.24 本地验收为 358 项测试通过；包括八次真实子进程强制终止，以及提交丢失、配对丢失、上游篡改、提交链语义错误和缓存失效检查。离线 wheel 安装验证通过。故障注入使用临时合成工件，不删除实际研究，也不声称验证了金融收益、整机断电或长期服务负载。

## 继续推进的验收项

| 后续能力 | 验收要求 | 当前边界 |
|---|---|---|
| 扩展研究操作注册表 | 研究使用同一配置／契约／恢复接口 | 七种操作及四类月度研究已统一；其余旧 CLI 明确作为未迁移探索入口保留 |
| 可执行研报定义 | 人工确认的来源、公式、方向、数据可用时间有统一 schema 和版本 | 季节性和四类月度研究已有结构化契约／来源快照；任意论文仍需人工核对，不能自动生成可信公式 |
| 个股历史时点数据 | 有历史股票池、退市、公司行为和发布时点的适配器及测试 | 公开行业组合无法补足这些字段，不能据此认证股票 alpha |
| 更全面的覆盖审计 | 各月输入、资格、信号、标签及组合筛选损失可解释并受门槛控制 | 注册月度研究有零缺失覆盖和分段审计；个股历史资格仍依赖待取得的历史时点数据 |
| 更可靠的研究检验 | 年度依赖校准、跨轮搜索记录和真正前向评价 | 本轮季节性只有预设敏感性检验，历史已被重复观察 |
| 本地长期研究流程 | 崩溃恢复、任务取消、容量边界、归档恢复及连续作业 | 已纳入单机验收；容量满时停止新写入，不自动删除记录，不承诺无限历史容量 |
| 超出单机交付的服务能力 | 服务可用性、断电、跨机器工件与权限模型 | 不在当前已选范围；需要另外定义环境、负载与验收指标 |

表中区分已实现的单机流程和仍需扩展的能力；已实现部分以具体运行记录证明，待扩展项不能追认通过。工程可复现性和统计可靠性分别验证，任一测试通过都不自动把研究候选提升为可交易因子。
