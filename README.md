# digAlpha — research-report-mining

公开研究驱动的单机因子研究系统，包含美国公开组合研究和中国本地行情实验：**研究来源 → 明确公式 → 复现或代理实现 → 暴露与成本诊断 → 改良实验 → 复核 → 保留全部结果**。

当前版本 **0.38.0**。传统 NumPy/pandas 计算核心，LLM 默认关闭，不需要 API key。适合在有限存储下进行可追溯的研究；不包含下单功能，也不将历史探索结果直接认定为可交易 alpha。

**中国数据检查更新：已有 Qlib 文件在 2020-09-28 出现集中价格归一化断点，0.30／0.31 的中国结果暂停用于收益与 IC 比较。** 新版先检查价格口径，未通过便停止实验；原报告保留，因子库显示阻塞原因。详见[价格完整性检查](docs/china_price_integrity.md)。此前的回放一致只证明计算可复现，不能证明价格口径正确。

0.33.0 进一步区分[收益字段口径和衔接证据](docs/china_return_basis.md)：原来的 1,062 条收益差异均与 `close/factor` 还原的源价格收益一致，不能统称为坏行情；但旧压缩包缺少跨断点报价，仍不足以修复归一化断点。新增诊断不自动重标度或解除阻塞。

0.34.0 增加[本地 VWAP 数据契约检查](docs/china_quote_contract.md)，分别验证实际覆盖、收益方向、复权变化和价格单位。宽表批量读取在同一真实样本的三轮交替测试中将中位耗时从 10.18 秒降到 7.08 秒，数值与来源信息一致，不新增行情缓存。

0.35.0 用本地公司行为与参考价格追查股份单位、差异化分红和分位取整，并新增[原生 VWAP 研究入口](docs/china_native_vwap.md)。它用原生复权收益和不受日内价格缩放影响的振幅，独立运行 VWAP 排序改写实验；原 Qlib 开盘价格链和旧阻塞结果不会被自动修复或解封。

0.36.0 增加[完整样本评估](docs/china_complete_case.md)：利用现有 loopera 早盘收益，只评估信号及收益链条完整的股票月份；局部缺失不再阻塞整月。打分和原始分组先于结果筛选，报告覆盖率及条件样本 IC／组差，不生成事后筛样本的组合净值。

0.37.0 增加[完整样本收益差诊断](docs/china_attribution.md)：先复核已有实验，再用固定的市值／行业及风格模型分解高低组差，比较相同月份上的改良前后差异。原信号和分组不变，只保存小型月度统计。

0.38.0 增加[改良稳定性检查](docs/china_stability.md)：直接复用已有月度报告，在两套模型共同可用的月份上比较三步改良，按年份、最佳／最差月份和绝对差异最大的月份做剔除检查。不重读行情、不重新拟合，只增加诊断证据。

## 从空目录运行

需要 Python 3.11+。依赖只有 NumPy、pandas；安装依赖需要访问包索引，下面的合成研究流程完全离线。

```powershell
git clone https://github.com/qiyang-chen/research-report-mining.git
cd research-report-mining
python -m pip install -e .

python -B -m digalpha operations
python -B -m digalpha --store .digalpha-demo workflow examples/workflows/synthetic-seasonality.toml
python -B -m digalpha --store .digalpha-demo workflow-list
python -B -m digalpha --store .digalpha-demo doctor
python -B -m digalpha --store .digalpha-demo library --view
python -B -m digalpha --store .digalpha-demo storage
```

打开生成的 `.digalpha-demo/library.html` 查看因子库。示例在内存中产生合成月度输入，再执行固定研究和独立数值复核；合成结果只证明工程逻辑，不证明真实市场收益。任务输出包含 `job_id`，再次使用相同配置和 `--resume JOB_ID` 可验证并复用成功步骤。

`examples/workflows/us-seasonality.toml` 是明确允许网络的美国公开月度研究。`monthly-research.toml` 与 `verify-existing.toml` 引用原工作区已有报告，克隆后应先取得并核验自己的输入、替换文件名；它们不是无需数据的入门示例。

## 已有能力

- 35 张研究卡及文献来源；保留低表现因子、失败实验和未确认的改良假设。
- NBER 资产定价／公司金融、美联储 FEDS 官方 RSS 的按需增量检查；跨源去重、修订留存、离线待审阅列表，不下载 PDF、不自动提取公式。
- 动量、季节性、波动率管理、因子融合、大小盘暴露、动态对冲及静态对照等研究；明确区分公开组合代理和个股严格复现。
- 开发／评价分离、可用时间限制、成本情景、成对比较、联合区间和重复使用历史的登记。
- 七种注册操作、严格 TOML 配置、科学契约、输入类型与覆盖检查、版本及内容哈希。
- 不可变研报审阅、缺数据待办、来源及公式证据、冻结的离线实验计划；执行时复核审阅、代码和输入版本。
- 不可变计划／任务事件、进程崩溃恢复、协作式取消、未提交结果隔离、有界备份和验证恢复。
- 完整数值回放及摘要缓存；缓存命中仍核验内容与工作流提交记录。
- 中国理想振幅实验：原地读取已有 Qlib ZIP、按列读取市值／行业／交易限制，固定四组比较，缺失月份保留，原始数据不复制。
- 中国报价缺口分类与持仓会计：受限卖出保留持仓，未成交买入保留现金，未知持仓价格暂停估值，费用按情景实际成交额扣款。
- 中国收益口径与归一化衔接诊断：逐标识对照已有两个 ZIP，区分原始／复权收益，验证断点两侧重叠，不保存行情矩阵。
- 本地 VWAP 收益诊断：校验两份文件的日期轴、实际非空覆盖和共同样本上的时间方向；不把复权变化差异直接解释为价格错误。

公式、数据、统计边界见 [数据契约](docs/data_contract.md)；日常命令、取消、恢复与归档见 [运行手册](docs/operations.md)。

## 使用已有中国数据

```powershell
python -B -m digalpha china-data-audit --qlib-zip D:\existing-data\qlib.zip --context-root D:\existing-data\backtest
python -B -m digalpha china-complete-study --qlib-zip D:\existing-data\qlib.zip --context-root D:\existing-data\backtest
python -B -m digalpha china-complete-replay .digalpha\run-REPLACE.json --qlib-zip D:\existing-data\qlib.zip --context-root D:\existing-data\backtest
python -B -m digalpha china-attribution .digalpha\run-COMPLETE.json --qlib-zip D:\existing-data\qlib.zip --context-root D:\existing-data\backtest
python -B -m digalpha china-attribution-replay .digalpha\run-ATTRIBUTION.json --qlib-zip D:\existing-data\qlib.zip --context-root D:\existing-data\backtest
python -B -m digalpha china-stability .digalpha\run-ATTRIBUTION.json
python -B -m digalpha china-stability-replay .digalpha\run-STABILITY.json
python -B -m digalpha china-price-audit --qlib-zip D:\existing-data\qlib.zip --context-root D:\existing-data\backtest --report
python -B -m digalpha china-amplitude-study --qlib-zip D:\existing-data\qlib.zip --context-root D:\existing-data\backtest
python -B -m digalpha china-vwap-study --qlib-zip D:\existing-data\qlib.zip --context-root D:\existing-data\backtest
python -B -m digalpha china-vwap-replay .digalpha\run-REPLACE.json --qlib-zip D:\existing-data\qlib.zip --context-root D:\existing-data\backtest
python -B -m digalpha china-amplitude-replay .digalpha\run-REPLACE.json --qlib-zip D:\existing-data\qlib.zip --context-root D:\existing-data\backtest
```

路径是示例，需替换为已有数据。这些命令均离线，不解压行情、不调用 LLM。价格审计未通过时返回退出码 2；`--report` 仍保存诊断。默认使用记录在数据中的历史中证 500 成分；仅保存输入哈希、固定协议、月度统计和小型报告。它是独立 CLI 实验，尚未加入注册工作流或中国研报自动订阅。

第一轮真实中国实验暴露了日历与价格端点缺失：对齐日历后，146 个计划月份中仅 15 个具备整个比较股票池的完整收益，不能据此确认完整区间的收益或显著性。输入契约、公式、四组改良、实际观察和复核范围见[中国研报实验](docs/china_research.md)。

0.31.0 将股票池 IC 与实际持仓所需的价格覆盖分开，保持原来四个信号不变：

```powershell
python -B -m digalpha china-gap-audit --qlib-zip D:\existing-data\qlib.zip --context-root D:\existing-data\backtest
python -B -m digalpha china-execution-study --qlib-zip D:\existing-data\qlib.zip --context-root D:\existing-data\backtest
python -B -m digalpha china-execution-replay .digalpha\run-REPLACE.json --qlib-zip D:\existing-data\qlib.zip --context-root D:\existing-data\backtest
```

缺口审计只输出到终端，不新建研究目录。若上下文目录有 `S_DQ_VWAP_0930_1000.csv`，只核对同日期是否存在报价，不把它当开盘价格使用。交易限制表无法证明其开盘前已可获得，因此持仓核算结果仍是条件情景。详见[缺口诊断与持仓会计](docs/china_execution.md)。

## 如何收集和分析研报

```powershell
python -B -m digalpha research-feeds
python -B -m digalpha research-poll
python -B -m digalpha research-inbox --report
```

第二条命令显式联网检查三个官方订阅源；第三条离线生成可打开的 JSON／HTML 待审阅列表。新采集只保存增量 JSON，无变化不新建历史文件；每轮仅原子替换一个最多 8 KiB 的运行状态文件。只留标题、作者、原文链接、有则保留的发布日期、最多 1800 字符摘要片段和内容哈希。

Windows 上可安装每 30 分钟检查一次的任务，复用已有 Python，无额外虚拟环境、数据库或 LLM。克隆仓库本身不会启用计划任务：

```powershell
.\tools\research_schedule.ps1 -Mode Plan
.\tools\research_schedule.ps1 -Mode Install
.\tools\research_schedule.ps1 -Mode Status
python -B -m digalpha research-status
```

任务通过 `pythonw.exe -B` 隐藏运行，采用当前用户最低权限，不保存密码；需要用户已登录、电脑开机联网，锁屏可以继续，休眠时不主动唤醒。错过时允许恢复后运行一次，不代表能补齐已从 RSS 消失的历史。使用 `-Mode Disable` 可停用。

**RSS 采集与正式研报审阅共用 2 MiB 子预算，同时计入原 32 MiB 总预算。**旧订阅记录、阅读视图、最新状态及未提交暂存均计入；预留 16 KiB 用于状态替换，满额拒绝新增，不自动删除旧研究。定时任务不会生成 HTML 或不断追加失败日志；异常和容量状态通过 `research-status` 与任务的退出码查看。

`research-status` 分别检查三个来源的最近成功时间，默认超过 75 分钟为 `stale`，缺少来源为 `incomplete`，退出码为 2；可用 `--feeds` 指定期望来源、`--max-age-minutes` 调整阈值。成功检查但没有新论文仍是正常状态，不能把论文发布时间当采集健康度。

`research-review-template`、`research-review-submit`、`research-reviews`、`research-review-plan` 提供人工审阅到固定实验的入口。缺数据先保留为 `deferred`；已实现方法可绑定现有输入，不新增行情下载。详见[研报审阅与离线实验计划](docs/research_reviews.md)。

原有 `research-scan` 读取 OpenSourceAP 的小型复现目录，`catalog.json` 保存已整理的研究卡。新增 RSS 论文先做字面关键词提示，仍需人工核对原文公式、数据时点和市场范围，才可实现和检验。完整的来源、文件位置、审阅步骤及局限见 [研报到因子的处理流程](docs/research_pipeline.md)。

## 32 MiB 到底限制什么

限制的是每个选定的**研究目录**（默认 `.digalpha`），不是源码目录、Git 历史、Python 安装或进程内存。1 MiB = 1,048,576 字节，32 MiB = 33,554,432 字节。

研究目录保存 JSON／HTML 报告、实验计划、任务记录及可重建索引。部分研究 JSON 包含用于独立复算的精简月度输入和组合路径；不会批量保存原始股票、分钟行情或数据源 ZIP。报告和派生索引各有单文件上限，写入前还会检查替换过程中的临时占用。

原工作区完成 0.25.1 验收并更新页面时为 28,538,922 字节，约 27.2 MiB。这个数不随仓库一起下载：`.digalpha*`、原始数据、生成输出和密钥文件均排除在 Git 之外。预算不足时拒绝新写入，不自动删除弱因子或失败实验；归档本身也不会自动释放源目录空间。

0.26.0 的 `storage` 命令按文件元数据汇总报告、计划、工作流、索引、暂存和其他文件，显示字节、MiB、剩余额度及最大的十个文件。它不读取报告正文、不写记录，不会创建缺失目录；原始文件检测只按扩展名标记候选，不再无条件声称原始数据为零。

## 验证和交付证据

```powershell
python -B tools/check_distribution.py --unit-tests
python -B tools/check_repository.py
python -B tools/check_distribution.py
```

测试禁止网络访问；安装验证在临时目录离线构建 wheel，从工作区外安装的包执行研究、独立复核、恢复和快照往返，随后清理临时产物。[GitHub Actions](.github/workflows/ci.yml) 配置 Windows/Linux × Python 3.11/3.13，远程结果以仓库 Actions 记录为准。

发布检查读取 Git `HEAD` 中实际提交的内容，限制 1024 个文件、单文件 2 MiB、整体 8 MiB，并检查禁入路径、常见密钥格式和公开文档链接。它是源码发布预算，独立于每个研究目录的 32 MiB 预算；常见格式扫描不能保证识别所有秘密。尚未提交的改动不属于该检查对象。

[0.25.1 本机验收证据](docs/evidence/release-0.25.1.json)记录 378 项测试、八步真实研究、349 份工件归档恢复、五份真实研究复核和 64 个连续数值复核作业全部通过。它是原 Windows／Python 3.13.5 环境与当时源文件指纹的历史记录，不能代替新克隆、新依赖版本或新改动的测试。

`tools/check_release.py --store PATH` 是绑定原环境和五份既有研究的完整本机验收，需要 [release-profile.json](release-profile.json) 指定的输入；不要求为运行单元测试或离线示例下载这些历史记录。完整范围见 [单机验收标准](docs/single_machine_acceptance.md)。

## 研究边界与继续开发

参考 Qlib、OpenSourceAP、Alphalens 的工作流、研究定义和覆盖审计设计，具体对应见 [工程设计](docs/industrialization.md)。当前支持公开月度组合研究与有界本地输入；任意研报的公式仍需人工核对。历史时点个股池、退市／公司行为、真实执行成本、跨目录搜索次数合并和多天服务可用性，不能用本次工程验收替代。

本地历次研究及负面结果说明见 [研究历史](docs/research_history.md)和[优化记录](docs/optimization_log.md)。其中 `.digalpha` 链接依赖原工作区的本地报告，在 GitHub 上不会附带实验数据；可公开随仓库查看的验收摘要保存在 `docs/evidence/`。
