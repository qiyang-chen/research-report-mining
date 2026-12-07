# 研究与迭代历史（截至 0.25.1）

这是首次发布前的本地研究记录。下文 `.digalpha` 报告链接仅在保存了对应实验目录的原工作区有效；该目录不上传到 GitHub，也不随克隆下载。可随仓库查看的工程验收证据见 [0.25.1 验收 JSON](evidence/release-0.25.1.json)，从零运行方法见 [README](../README.md)。

# digAlpha

美国公开研究驱动的轻量因子研究工程：**研究来源 → 明确公式 → 复现或代理实现 → 暴露与成本诊断 → 改良版本 → 留存研究记录**。

采用传统计算核心 + 可选 LLM 研究助手。默认离线，不需要 API key；不会自动下载股票历史或分钟数据。当前为 0.25.1，交付范围是当前 Windows 电脑上的有界单机研究系统，不含下单功能。持续优化与实验期间不调用 LLM API。

已有批量中性化、共享回测计算、分块读取、开发期筛选、组合暴露约束及因果滚动岭回归。新增质量审计、仅开发期的 IC 衰减/延迟诊断、完整诊断网格联合区间、美国已发表因子的月度波动率管理实验与离线结果复核。实测与负面结果见 [优化与实验记录](optimization_log.md)。

## 快速运行

Python 3.11+，依赖仅 NumPy、pandas。当前工作环境已具备依赖，可以直接运行，无需新建虚拟环境或下载大型包。

```powershell
cd D:\freshmen2\digAlpha
python -B -m digalpha demo
python -B -m digalpha catalog
python -B -m digalpha storage
python -B -m digalpha runs
python -B -m digalpha performance
python -B -m digalpha library --view
```

`demo` 在内存中生成 40 个合成证券、1008 个工作日的样本，运行 9 个信号并输出 JSON + 可直接打开的 HTML 报告。**合成数据仅验证工程逻辑，不证明真实收益。** 报告包括训练/留出 Rank IC、净收益、净 Sharpe、换手、市值相关、行业暴露、净值与诊断提示。

若在其他环境缺少依赖，可执行 `python -m pip install -e .`。实现没有安装新依赖或创建虚拟环境，岭回归也只使用 NumPy。

## 因子库与研究线索

0.25.1 将因子融合、大小盘动量、动态对冲与静态对照纳入统一注册表、研究契约和八步研究／独立复核工作流。它们复用现有月度输入，无需下载行情；覆盖审计按各自实际历史、校准、过渡或开发时段计数。长期进程发现源码变动后拒绝启动新任务，必须重启解释器，避免旧内存实现被标记成新代码。

新增任务列表、协作式取消、有界快照及经过逐文件校验的恢复。归档不删除原件、不覆盖现有目标；临时失败和未提交工件仍保留。研究目录达到 32 MiB 时停止新写入，不能把有限磁盘承诺成无限历史容量。

```powershell
python -B -m digalpha operations
python -B -m digalpha workflow examples/workflows/monthly-research.toml --validate-only
python -B -m digalpha workflow examples/workflows/monthly-research.toml
python -B -m digalpha workflow-list
python -B tools/check_release.py --store .digalpha
```

0.25.1 已通过选定 Windows 单机范围的八项完整验收：**378 项离线测试、安装后的完整流程、四类真实研究对照、真实库健康、归档后五份研究复算、64 个连续计算作业及代码／原件不变检查**。八步工作流恢复没有新增或改写文件。研究目录现为 **27.2 MiB／32 MiB**，无原始行情文件或 LLM 调用记录。[最终验收记录](../.digalpha/run-20261207T125651Z-80bbdd6a.html)、[验收标准与实现指纹](single_machine_acceptance.md)、[运行手册](operations.md)。

任何失败或未执行项都会使总结果失败；初验、人工复查及一次验收脚本错误均保留在[优化记录](optimization_log.md)，修正后重新执行全部检查。最终结论对应上述具体记录，不将本机验收推广为长期服务可用性或因子盈利认证。

0.24 补上结果接纳与崩溃恢复边界：因子库每次核验工作流提交记录、输出及上游哈希，命中缓存也不跳过检查；未提交或缺少配对的报告保留并隔离。发布器自动绑定任务来源，旧报告明确标注没有工作流提交证明。底层写锁和计划锁改为进程退出即释放的内核锁，旧锁与未完成文件不会自动删除。

0.24 增加真实子进程强制终止测试，覆盖暂存、部分发布、提交前、提交后和完成记录写入后的中断，以及两类锁的并发排他。该版本的 **358 项离线测试通过**，wheel 工作区外安装核验通过；远程 CI、断电持久性和多机运行不属于本次单机验收保证。恢复、版本升级与损坏处理见[运行手册](operations.md)。

0.23 新增严格 TOML 工作流、版本化研究契约、可执行覆盖闸门、不可变任务事件、哈希校验恢复及只读 `doctor`。参考 Qlib、OpenSourceAP 和 Alphalens 的工程设计，继续使用本项目的传统计算核心。该版本先接入季节性研究及已有报告复核，0.25.1 再接入四类月度研究；其他旧命令尚未全部迁移。详细边界、开源参考及后续验收项见[工业化路线](industrialization.md)。

```powershell
python -B -m digalpha workflow examples/workflows/synthetic-seasonality.toml --validate-only
python -B -m digalpha workflow examples/workflows/verify-existing.toml
python -B -m digalpha doctor
python -B tools/check_distribution.py --unit-tests
python -B tools/check_distribution.py
```

真实离线审计工作流 `c83a070572b549ec` 已完成季节性及静态对冲两项复核，再次恢复复用了两项结果，研究目录没有新增或修改文件。完整执行使用六个有顺序与哈希链的事件；失败或未提交输出不会自动被认定成功。Windows 本机的 343 项离线测试和 wheel 安装门禁通过，GitHub Actions 已配置 Windows/Linux × Python 3.11/3.13，但未触发远程 CI。

0.22 增加美国行业收益季节性实验：历史同月均值、非同月长期反转、同月减非同月、剔除动量／波动率排名影响，以及固定动量融合。八种方案、十项对照、三种成本和四种推断方法全部固定保存，采用官方月度 49 行业数据；它是研究代理，不是个股研报的严格复现。

```powershell
python -B -m digalpha seasonality-performance
python -B -m digalpha seasonality-study
python -B -m digalpha verify-study .digalpha/run-20261207T112018Z-d6429d59.json
```

季节性完整目标计算由直接滞后算法的 176 ms 降至共享累计和的 8.59 ms，实测提速 **20.50 倍**；临时分配峰值从 3.36 MB 增至 7.92 MB，未声称降低内存。[基准](../.digalpha/run-20261207T111950Z-97283cab.json)。

真实评价期为 2017-01 至 2026-09，共 117 月。融合方案在开发期净 Sharpe 为 0.513，高于普通动量的 0.279；评价期分别为 **−0.046 与 0.325**。融合方案月均交易额约为动量的 2.8 倍，且无摩擦时也未胜过动量。主要 Sharpe 差 −0.371，联合区间 [−0.890, 0.148]；十项比较没有确认的正改善。所有弱结果完整留存，没有反转方向或重新选窗口。[完整实验](../.digalpha/run-20261207T112018Z-d6429d59.html)、[独立复核](../.digalpha/run-20261207T112311Z-0d51c381.html)：40 个区间、72 组诊断及 5,400 条组合月份通过。

0.21 将五种固定推断方法应用于已有的动态对冲／静态配置实验，保持原组合、成本和收益路径不变，补充每项区间宽度、配对影响分数的序列相关及时间聚合诊断。12 条组合路径在 15 项对照中共享计算，同区块设置还共享重采样和累计和；五种方法整组计算由 163 ms 降至 63 ms，约快 **2.58 倍**，完整结果与逐方法实现数值一致。[工程基准](../.digalpha/run-20261201T232252Z-39fb34d5.json)。

```powershell
python -B -m digalpha inference-grid-performance
python -B -m digalpha study-inference .digalpha/run-20261201T221906Z-cd05db09.json --calibration .digalpha/run-20261201T225622Z-228587b4.json
python -B -m digalpha verify-study .digalpha/run-20261201T232307Z-b0e86099.json
```

真实实验仍未确认动态调整带来的增量：各半滚动对启动冻结的 Sharpe 差为 **−0.041**，五种方法的联合区间全部包含零。主要新方法 b12/l6 的区间为 **[−0.116, 0.035]**，全宽 0.151，明显小于十五项对照的平均全宽 0.397；不能用全组平均宽度代表某个因子的精度。所有动态对静态比较均没有联合区间确认的正改善。不同方法增加或减少的正区间只出现在配置对不对冲的比较中，新方法并非一概更严格。[完整敏感性报告](../.digalpha/run-20261201T232307Z-b0e86099.html)保留所有方法；[独立标量复核](../.digalpha/run-20261201T232350Z-a248a51b.html)核对全部 75 个区间、32 组诊断和 1,404 条源组合月份，重现原研究 15 个主区间。

这次审计仅引用原报告及模拟协议，结果 JSON 约 37 KiB，没有复制月度路径或增加市场因子证据。新增的十二个月算术收益和诊断考虑序列协方差，不能当作复利净值的年度 Sharpe，也不会替换旧指标。

0.20 增加配对 Sharpe 的 HAC 学生化区间候选方法，在每次区块重采样中重新估计标准误；保留旧方法，先用相同模拟样本比较覆盖率、误报率、检出率和区间宽度。新方法的 Bartlett 方差通过累计和计算，与独立逐列／逐滞后算法完整核对。117 月 × 15 对照 × 999 次重采样，三次中位数从 772 ms 降至 52 ms，约快 14.77 倍；这仍比旧非学生化方法的 21 ms 更慢约 2.49 倍，不能把两种不同区间当作数值等价优化。[工程基准](../.digalpha/run-20261201T225028Z-1fd784b0.json)。

```powershell
python -B -m digalpha studentized-performance
python -B -m digalpha compare-inference
```

方法比较在运行前保存完整协议，固定旧方法 b3/b12 和新方法 b6/l6、b12/l6、b12/l12（b 为区块月数，l 为 HAC 滞后数），主要方法为 b12/l6。沿用四种已知真值过程，使用新随机种子 48271；每种过程 200 个样本、999 次重采样。新方法的设计受上一轮校准启发，这些模拟仍不构成新的市场证据，现有因子区间不自动切换。

正式结果体现了取舍：高斯 AR(0.6) 中，主要新方法把联合覆盖率从旧 b3 的 71% 提高到 93.5%，任一正误报从 17% 降到 3%；真实增量 +0.5 的检出率却从 12% 降到 1.5%。独立高斯下覆盖率由 97% 降到 92.5%。因此它保留为实验性推断方法，不能称为全面优于旧方法。所有五种方法和模拟误差区间均收入[完整方法比较](../.digalpha/run-20261201T225622Z-228587b4.html)及因子库；[独立复核](../.digalpha/run-20261201T225708Z-9e164d9c.html)检查 4,000 条诊断、140 组汇总及 40 次标量算法重跑。

0.19 增加 `calibrate-sharpe`：先保存固定模拟协议，再用已知真值检验当前 Sharpe 区间的覆盖率、正误报率和信号检出率。四种固定过程包括独立高斯、AR(1)=0.6、带 AR 的 t(5) 厚尾和持续波动聚集；五种区块全部保留，不按结果选择。默认每种过程 200 次模拟、每次 117 月 × 15 项对照，999 次重采样。模拟收益只在内存中，保存紧凑的逐次判断与半宽；不增加因子库的市场证据。

```powershell
python -B -m digalpha calibrate-sharpe
```

研究中的 Sharpe 字段采用月度均值／标准差 × √12。存在序列相关时，它不等同于年度聚合收益的 Sharpe；新校准检验的是现有指标本身，不改写历史数值。这个区分依据美国 MIT Andrew Lo 的 [The Statistics of Sharpe Ratios](https://rpc.cfainstitute.org/research/financial-analysts-journal/2002/the-statistics-of-sharpe-ratios)，模拟过程和区块检验是本项目的固定设计，不声称复现论文全部方法。

正式校准发现：3 月区块下，独立高斯的联合覆盖率为 96%，高斯 AR(0.6) 只有 66.5%（Wilson 区间 59.7%—72.7%）、任一正误报率为 21%；t(5) AR 的覆盖率为 67%。两个 AR 过程的全部预设区块均未达到名义 95% 的覆盖率点估计，不能靠挑更长区块宣称检验已经可靠。当前[因子库](../.digalpha/library.html)展示完整校准表和边界，历史正区间保留为探索性记录。[模拟报告](../.digalpha/run-20261201T223534Z-6783751a.html)、[4,000 条诊断与 40 次冻结算法核对](../.digalpha/run-20261201T223607Z-b52e5bf2.html)。

0.18 新增启动时冻结、开发期平均仓位两种因果静态对照，检验上一轮改善是否需要持续更新 beta。复用同一份月度输入引用，无行情下载。各半组合的成本情景 Sharpe：不对冲 0.180、启动冻结 0.526、开发期冻结 0.338、滚动 0.485。滚动相对启动冻结的差异为 −0.041，十五项比较的联合区间为 [−0.340, 0.258]；五种区块长度、两个随机种子均未确认增量改善。静态仓位只使用评价前信息，但研究设计来自已观察结果，仍是重复历史上的探索。[完整对照](../.digalpha/run-20261201T221906Z-cd05db09.html)、[独立复核](../.digalpha/run-20261201T222314Z-c71261d1.html)。

```powershell
python -B -m digalpha hedge-controls .digalpha/run-20261201T213946Z-e5508584.json
python -B -m digalpha verify-study .digalpha/run-20261201T221906Z-cd05db09.json
python -B -m digalpha bootstrap-performance
```

区块重采样改为受限批量计算，保留旧实现作为独立数值基准。同样的 117 月 × 15 对照 × 4999 次重采样，三次中位数从 256 ms 降至 109 ms，约快 2.34 倍，区间最大差异为零；临时分配峰值从 1.72 MiB 增至 2.45 MiB。七份旧研究也通过离线复算，没有改写历史报告。[性能记录](../.digalpha/run-20261201T221820Z-9ce298fc.json)、[历史兼容审计](../.digalpha/run-20261201T221903Z-d0f4112e.json)。

0.17 增加只用过去信息的市场对冲实验与事后收益归因。直接引用上一轮报告及其内容哈希，**零行情下载、不重复保存月度输入矩阵**；归档时需保留被引用的源报告。三种规模组分别比较不对冲、冻结历史 beta、过去 60 个月且滞后两个月的滚动 beta，权益总敞口统一为 2。

```powershell
python -B -m digalpha size-hedge .digalpha/run-20261201T213946Z-e5508584.json
python -B -m digalpha verify-study .digalpha/run-20261201T215734Z-d9d261cd.json
python -B -m digalpha hedge-attribution .digalpha/run-20261201T215734Z-d9d261cd.json
```

主要滚动对冲方案的历史成本情景 Sharpe 为 0.485，冻结比例为 0.166；九项比较的预设联合区间中，主要差异为正。但[事后归因](../.digalpha/run-20261201T220026Z-6b38e4ea.html)显示，全评价期平均仓位对照的 Sharpe 也约 0.485，收益增加主要来自平均市场敞口，尚不能证明动态择时优势。该平均仓位含未来信息，只用于解释已有结果，没有被收入可交易候选。[原始实验](../.digalpha/run-20261201T215734Z-d9d261cd.html)、[独立逐月 OLS 复核](../.digalpha/run-20261201T215808Z-b879568f.html)。这些仍是重复观察历史上的探索性证据，不是确认的新 alpha。

0.16 根据美国 AQR／芝加哥大学的 [Fact, Fiction and Momentum Investing](https://www.aqr.com/-/media/AQR/Documents/Journal-Articles/JPM-Fact-Fiction-and-Momentum-Investing.pdf)，增加动量大小盘与组内加权方式诊断。只请求三份官方月度文件，合计 140,714 字节；不请求日行情或个股历史。固定六组方案、七项联合对照，主要比较大盘市值加权动量与大小盘各半的标准组合。

```powershell
python -B -m digalpha size-momentum
python -B -m digalpha verify-study .digalpha/run-20261201T213946Z-e5508584.json
python -B -m digalpha library --view
```

2017—2026-09 的年化 1% 总成本拖累情景下，市值加权各半／小盘／大盘 Sharpe 分别为 0.183／0.432／−0.016。所有七项对照的联合区间均跨零，未确认剔除小盘带来改善。大小盘赢家的超额贡献接近，差距主要来自输家空头；这不等于证明未来应该偏向小盘。成本是固定情景，不是实际交易测量。保存约 105 KiB 月度聚合输入，离线复核 702 条评价路径、90 组指标和 21 个区间全部通过。[完整实验](../.digalpha/run-20261201T213946Z-e5508584.html)、[独立复核](../.digalpha/run-20261201T214001Z-7665b6d4.html)。

0.15 增加内容哈希校验的索引摘要缓存及[固定入口页面](../.digalpha/library.html)。每次仍完整读取、校验原报告，只有新增或变化的文件需要重新解码；不缓存月度路径或行情矩阵。已有 82 份 JSON/计划的三次交替基准中，查询中位数从 239 ms 降到 136 ms，约快 1.75 倍，临时分配峰值从 6.55 MiB 降到 3.48 MiB。首次建缓存约 307 ms，缓存约 408 KiB；不是减少原文件读取字节数或冷盘基准。[完整等价与性能记录](../.digalpha/run-20261201T212727Z-214c938b.json)。

`library --view` 更新同一个 HTML，避免每次查看新增整份快照；所有原实验和旧快照保留。`library --report` 仍可显式追加不可变 JSON/HTML 快照，`--no-cache` 可完整解析核对，`library-performance` 复跑性能与完整内容一致性检查。

0.14 增加美国价值／动量／经营盈利因子的固定融合实验，只有两份月度源文件，实际合计约 17.2 KiB。比较单因子、等权、冻结逆波动率、冻结及滚动最小方差，附成分收益、方差贡献与描述性风险回归。

```powershell
python -B -m digalpha factor-mixture
python -B -m digalpha mixture-performance
python -B -m digalpha verify-study .digalpha/run-20261201T210925Z-bda1c4ba.json
```

所有因子权重非负、合计 1；滚动风险窗口固定 60 个月，信息滞后 2 个月。批量风险配置的固定基准约快 27 倍，临时内存峰值约 0.54 MiB。真实历史评价中，价值＋动量降低波动，但未改善预设成本情景下的 Sharpe；全部 10 组结果与 13 项比较保留。[融合实验](../.digalpha/run-20261201T210925Z-bda1c4ba.html)、[独立逐月复核](../.digalpha/run-20261201T210939Z-843cb1fd.html)、[该轮因子库快照](../.digalpha/run-20261201T211055Z-d20612aa.html)。这项研究是公开因子的配置和风险分散，不等于发现新的个股 alpha。

0.13 增加发表后日期的月度动量改编实验：使用 French 每月分组的十分组收益，风险估计也来自同一月度序列，避免把每天重新分组的日频动量当作月频组合。数据截至 2026-09，两份源文件合计约 291 KiB，只在内存读取。

```powershell
python -B -m digalpha momentum-extension
python -B -m digalpha verify-study .digalpha/run-20261201T205320Z-79aa942e.json
# 单独核对作者日/月收益差异是否能用小数精度解释
python -B -m digalpha momentum-audit --ca-bundle 'C:\Users\chenqy\anaconda3\Lib\site-packages\certifi\cacert.pem'
```

该实验固定 6／12 个月方差窗口、11 个组合和 14 项比较，1950—1989 年校准风险尺度，2017—2026 年评价；期间的扩展回归只按预设时点使用已成熟收益更新。所有改善的联合区间仍跨零，没有挑出“最佳窗口”。[发表后历史实验](../.digalpha/run-20261201T205320Z-79aa942e.html)、[从月度输入独立重拟合的复核](../.digalpha/run-20261201T205332Z-7215665e.html)、[最新因子库](../.digalpha/run-20261201T205437Z-1ed33178.html)。小体积月度派生输入约 128 KiB，可离线复核回归、校准、仓位、成本和区间；不保存原始日行情。

0.12 新增美国原作者动量组合的“动量崩溃”研究：在两种股票分组口径上固定比较 12 个方案，所有日收益只在内存读取，保存月度派生实验结果。

```powershell
python -B -m digalpha crash-study
# 若作者网站在当前 Python 环境缺少 CA 链，可显式指定已有 PEM 信任包；不关闭 TLS 验证
python -B -m digalpha crash-study --ca-bundle 'C:\Users\chenqy\anaconda3\Lib\site-packages\certifi\cacert.pem'
python -B -m digalpha crash-performance
python -B -m digalpha verify-study .digalpha/run-20261201T203745Z-6ffcee61.json
```

这项命令显式下载作者约 15.8 MiB 的压缩包及小型市场文件，不把压缩包、文本或原始矩阵写到磁盘。1927—2016 年是已发表、已观察的历史；固定使用 1950—1989 年校准、1990—2016 年回顾评价。主要方案只使用前两个月及更早的信息。动态预测相对简单波动率缩放的联合区间仍跨零，不能据此认定发现新 alpha。[完整实验](../.digalpha/run-20261201T203745Z-6ffcee61.html)、[离线复核](../.digalpha/run-20261201T204046Z-be44d70a.html)。

作者原始日收益复合值与月收益存在超出舍入误差的差异，保留各自定义并报告差异，不静默拼接或修正。报告中的成本是情景代理；WML 乘数 1 对应多 1、空 1，总敞口 2，乘数上限 2 对应总敞口 4，不使用资金净值或 CAGR 来包装这些收益差。

```powershell
# 离线汇总已保存的定义与实验；默认只输出摘要
python -B -m digalpha library

# 更新固定 HTML 入口，不追加快照；支持搜索、分类、失败筛选和版本关联
python -B -m digalpha library --view

# 确有需要时追加一份独立 HTML + JSON 快照
python -B -m digalpha library --report

# 显式读取小型研究目录元数据；不下载行情或执行上游代码
python -B -m digalpha research-scan --category Price --limit 12
python -B -m digalpha research-scan --signals High52,MaxRet,IdioVol3F,MomSeason,PriceDelayRsq,Coskewness,BetaFP,Mom6m,Mom12m
```

当前[因子库索引](../.digalpha/library.html)包含 241 个分类条目、508 条记录：35 张当前研究卡、9 条历史文献线索，以及分开存放的合成信号、行业信号、自然月组合、收益路径组合、仓位管理、beta、已发表因子融合、大小盘动量、市场对冲与季节性。新增记录含交付验收的重复复算，不能按条数解释为独立市场证据。12 行业和 49 行业分别存放。这些不是 241 个已验证因子，也不是同一尺度下的收益排名；工作流审计也不代表独立证据。滚动对冲仍相对启动静态仓位判断，避免仅凭战胜不对冲就标成动态改善。

每个条目关联定义版本、来源、父项或组合输入，以及原实验报告。当前研究卡只提供模板关联，不覆盖旧报告中的公式；不同数据域的同名信号不会合并结果。区分开发期、留出、诊断、未确认改善与破产终止。没有被选中的候选保持“只有开发期结果”，不会补造留出指标。正区间也只是探索性证据，不自动升级为可交易策略。

`research-scan` 来自 [美联储发布的 Chen 与 Zimmermann 研究](https://www.federalreserve.gov/econres/feds/open-source-cross-sectional-asset-pricing.htm)及其[开放复现项目](https://github.com/OpenSourceAP/CrossSection)。当前目录 331 条、约 183 KB；默认按类别和标识符选条目，不按上游 t 值选优。原论文和作者不都来自美国，入口是美国研究机构发布的国际合作研究。保存选中条目的书目信息、代码链接、上游分类及元数据哈希，状态统一为待核对；不会把 2021 年论文的数量与当前目录数量混淆。

公式仍需逐篇核对。例如 [High52 的上游定义](https://github.com/OpenSourceAP/CrossSection/blob/master/Signals/pyCode/Predictors/High52.py)使用拆股调整价格，当前面板的含分红总收益价格不能无声替代它；[MaxRet](https://github.com/OpenSourceAP/CrossSection/blob/master/Signals/pyCode/Predictors/MaxRet.py)聚合自然月内最大日收益，不能直接当作任意 21 日窗口的严格复现。库中的代码链接指向上游可变分支，元数据 SHA-256 不等于代码提交哈希。

实验登记后发生的程序异常会自动另存失败记录，关联原计划；写入仍受相同存储限制。只有计划但没有结果时标记为完成情况未知，不猜测失败原因。过去的首次 beta 批量中止已按实际执行输出补录，并明确标注为事后记录；原计划和后续完整实验不修改。

## 官方日收益精度与旧口径对照

```powershell
# 显式读取一个受限官方行业源，检查价格往返造成的排名变化
python -B -m digalpha return-precision

# 离线测量内容校验和独立副本的读取成本
python -B -m digalpha return-performance

# 官方研究默认保留解析后的源日收益；此开关复现旧价格反推方式
python -B -m digalpha path-study --return-basis price
```

0.11 起，官方行业适配器在内存中保留解析后的资产日收益；首行仍按原约定置为缺失。日收益先复合成价格再反推，会带来约 1e-16 的微差；排名遇到并列值时，这种微差可能被放大。49 行业样本中，相同的 +1% 收益反推后有三种浮点值，导致 IDMAG 部分目标发生变化。[精度诊断](../.digalpha/run-20261201T201238Z-34ad8c8d.html)。

源收益存为不可变的内存字节，每次读取检查价格内容哈希和日期/列名，返回独立副本。原地改动价格、换掉价格或改标签，都会拒绝继续使用不匹配的源收益；需要重新绑定已核对来源，或显式退回价格反推。开发期前缀切片同时切片绑定信息。现有 CSV 模式仍按价格计算收益，磁盘上不新增行情缓存。

这项改动优先保证精度。5000×100、三次试验每次十次访问的基准中，带校验的读取约 2.52 毫秒，价格反推约 2.35 毫秒；临时跟踪峰值约 4.04 MB 对 12.01 MB，另有 4 MB 源收益常驻内存。不能把临时峰值当成总 RSS，也不声称这一步读取更快。[最终基准](../.digalpha/run-20261201T201234Z-3fcdfff5.json)。

`beta-study`、`calendar-study`、`path-study` 都可通过 `--return-basis source|price` 明确口径，默认 `source`，计划与报告记录选择。同一官方输入下，旧口径逐值复现了 0.10 的八个路径组合；源口径的 IDMAG Sharpe 为 0.023776，旧口径为 0.025793，仍未确认改善。选择源口径出于数据忠实度，不按本轮收益选优。[源口径实验](../.digalpha/run-20261201T201417Z-7eef376a.html)、[口径核对](../.digalpha/run-20261201T201723Z-1bbbe48d.json)。

## 已存实验的离线复核

```powershell
# 已发表因子波动率管理、beta、自然月和收益路径实验均可复核
python -B -m digalpha verify-study .digalpha/run-20261201T193012Z-34705c11.json --bootstrap-repeats 999
```

`verify-study` 读取最多 2 MiB 的单份 JSON，不连接数据源。对于逐日资金账本实验，它检查已保存月份的资金恒等式、交易费与换手关系、净值链、共同市场/RF 序列、失败前缀，再独立重算十个可由月度记录得到的汇总指标。原始区间按原实验次数复算；另固定报告 1、3、6 个月区块敏感性，不选取最有利区块。IC 只从已保存 IC 序列核对均值和区间，没有重建原始横截面相关系数。

四份真实报告共 46 个组合，其中一个破产终止，合计 4,783 条月度账本、450 个汇总字段和 42 个原始配对区间均通过检查。三种区块设置下仍没有正的联合改善下界。这是已有历史的内部一致性证据，不是新增市场验证。[收益路径复核报告](../.digalpha/run-20261201T194138Z-22271f76.html)。

月度记录无法精确复算逐日最大回撤、最高漂移杠杆、原始信号、实际每日借券和融资费；对日频风险字段只检查必要上下界。失败事件的日频损益、仅存汇总的开发期和非基准成本情景也明确列为未重建。没有原始输入时，不把复核通过解释成完整重跑或数据来源认证。旧文件保持不变，新记录关联原文件 SHA-256。

## 收益路径与条件动量

```powershell
# 固定 8 个组合、3 个费用情景；默认 49 行业，原始数据只驻留内存
python -B -m digalpha path-study
```

这一组研究来自美国作者的 [Frog in the Pan](https://academicweb.nd.edu/~zda/Frog.pdf)。项目在动量赢家和输家内部偏向较连续的收益路径，保留连续型、离散型及三个加权版本。固定对照包含 12 个月的三分组动量、12 个月排名动量及旧 11 个月排名动量；均跳过最近一个月。当前是行业组合上的月度持有实验，与原论文的个股分组和六个月持有不同。

本项目要求形成期至少 200 个日收益、覆盖率不低于 90%，所有组合使用同一信号时点可用池。ID 保留零收益日的分母，IDZ 剔除零日；IDMAG 使用论文印刷公式的权重，并明确采用项目自己的并列排名规则。方向计数使用前缀和复用重叠窗口，幅度排名在各窗口内批量计算；整数系数先求和、最后统一除法，避免浮点求和拆开理论并列值。原始价格、日收益和逐资产信号数组都不保存。

组合规则、主要对照、连续型减离散型比较和费用情景先登记再评估。开发期只作描述，不选优；跨留出边界的持有区间剔除。三种情景分别为交易/年借券/额外年融资费率 0/0/0、10/100/50、25/300/100 bps，每个情景都按相同目标仓位重新运行逐日账本，无摩擦情景仍计现金 RF。

2018-01-02 至 2026-09-01 的 104 个区间中，主要版本 `fip_id_tilt` 的超额 Sharpe 为 0.017，12 个月三分组基线为 0.183，差值联合区间约 [-0.940, 0.607]。连续型减离散型的差值为 -0.356，联合区间也含零。全部八个组合及三个费用情景保留，没有确认的改善；不能根据本轮结果反向选取离散型并宣称有效。[实验与成本归因](../.digalpha/run-20261201T193012Z-34705c11.html)。

报告同时保存形成期动量强度、ID、持仓数量和集中度，以检查条件筛选改变的其他暴露。组合权重 Rank IC 包括可用池中未持仓的资产，不等于原始 ID 的独立因子 IC。旧 11 个月动量对照的全部汇总指标与逐月账本字段和上一轮完全一致。[固定对照核对](../.digalpha/run-20261201T193118Z-656c865a.json)。

### 路径计算效率与数值版本

```powershell
# 无网络：固定合成样本，保留旧逐证券算法，比较时间、分配峰值及目标权重
python -B -m digalpha path-performance --days 5000 --assets 100 --repeats 3

# 同一次官方输入上增加旧/新算术对照，不额外下载数据
python -B -m digalpha path-study --verify-previous-arithmetic
```

5000 日 × 100 个证券、三次中位数：旧路径计算 0.7973 秒，批量版 0.3211 秒，约 2.48 倍；跟踪分配峰值降低 37.1%。这是五项路径指标的计算基准，不是网络或整条研究流程的加速；峰值排除已驻留输入，也不等于进程 RSS。[基准](../.digalpha/run-20261201T195003Z-6b7b8724.json)。

旧 IDMAG 将每日小数权重逐项求和，同一收益集合的 100 种排列产生了 11 个相差约 1e-17 的浮点值。新版先加总有符号整数权重，统一除以 `15*N`，同一集合得到严格相同的数值，不按观测顺序拆开并列值。这是数值修正，不能声称所有组合完全不变，也没有对输入收益做任意取整。

真实 49 行业核对中，四项其他指标以及七个组合的定义、汇总和全部逐月账本完全不变。IDMAG 的理论并列修正改变部分仓位，但超额 Sharpe 仅从 0.025810 变为 0.025793，仍未确认改善。新旧定义、结果及对照全部保留，不按收益选择算术版本。[修正后实验](../.digalpha/run-20261201T195237Z-50e47ecc.html)、[对照核对](../.digalpha/run-20261201T195405Z-dd504995.json)、[新版账本复核](../.digalpha/run-20261201T195256Z-b327218e.html)。

## 自然月 MAX、特质波动率与固定融合

```powershell
# 显式读取约 1.21 MiB 官方压缩数据到内存，不保存原始文件
python -B -m digalpha calendar-study

# 无联网的批量/逐证券 FF3 回归数值与效率对照
python -B -m digalpha calendar-performance --assets 100 --repeats 3
```

`calendar-study` 独立实现 [Bali、Cakici、Whitelaw 的 MAX/MAX5](https://pages.stern.nyu.edu/~rwhitela/papers/max%20jfe.pdf)和 [Ang 等人的 FF3 特质波动率](https://business.columbia.edu/sites/default/files-efs/pubfiles/1096/joff.pdf)思路，按完整自然月计算。FF3 使用官方三因子日频文件，不从五因子文件截取同名列。原论文的个股分组及加权组合与本项目不同，当前测试 12 或 49 个行业研究组合，不能据此确认或否定个股异象。

固定 13 个组合：MAX、MAX5、总波动率、特质波动率、控制总波动率与反转后的 MAX5 排名残差、残差与动量的等权排名融合，分别用最近完整月和额外滞后一个月；另有自然月 12-2 动量基线。至少 15 个有效日收益，残差标准差采用 `ddof=1`；这是明确的项目约定。首个源月份与最后未确认完整月份不使用，缺失日收益不填补。常量残差信号对应现金仓位和未定义 IC，不能用数值噪声制造排名。

两年预热后，开发期只用于描述和信号相关性检查，不选优；跨入留出的持有区间剔除。组合按排名构造目标总敞口 1、净敞口 0，信号后下一交易日收盘执行，使用已有逐日资金账本。控制变量上的排名残差在再次排名构造组合后，不保证组合敞口中性。额外滞后月份也不证明官方历史版本当时已经发布。

本轮留出 2018-01-02 至 2026-09-01，共 104 个完整区间；13 个组合均保留，没有联合区间确认的 Sharpe 改善。固定主要对照 `mom_max5_blend_lag1` 的超额 Sharpe 为 -0.126，动量基线为 0.225，差值联合区间约 [-1.543, 0.840]。低特质波动率 IC 为正，但完整列的联合区间仍包含零；残差 MAX5 有两个不完整 IC 序列，报告单列有效月均值，不纳入完整列联合推断。[实验报告](../.digalpha/run-20261201T185326Z-c919b6ac.html)。

效率基准为 120 个月 × 100 个证券，含两种缺失观测模式，三次中位数：批量回归 0.0356 秒，逐证券回归 0.3690 秒，约 10.37 倍，最大数值差约 1.04e-17。仅比较月度 FF3 残差波动率计算，不代表读取或整条实验流程提速；不同证券缺失模式越分散，收益越小。[基准记录](../.digalpha/run-20261201T185255Z-8dc98191.json)。

新研究卡可关联原 MaxRet/IdioVol3F 线索，原扫描状态作为历史保留。此前两轮 12 行业记录的收益相同，第二轮仅补充诊断，不代表两份独立金融证据。

## 49 行业稳健性与读取效率

```powershell
# 同样 13 个固定组合，在更细的官方美国行业划分上评估
python -B -m digalpha calendar-study --industries 49

# 离线比较 ZIP 解析耗时、跟踪内存峰值和逐值一致性
python -B -m digalpha source-performance

# 显式下载七个受限官方源，核对新旧解析路径；不保存数据
python -B -m digalpha source-verify
```

49 行业实验使用[官方 SIC 行业分类](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html)，两个压缩源合计约 4.15 MiB，全部在内存中处理。实验先登记固定主要对照、基线、行业数、预热、执行和推断约定；公式、费用、留出范围与 12 行业实验一致。两套行业组合共享美国市场历史，不被当作独立市场验证。

104 个留出区间中，固定融合额外滞后一月的超额 Sharpe 为 0.023，动量基线为 0.276；差值联合区间约 [-1.419, 0.913]。13 个 IC 序列这次都完整，但仍没有联合区间确认的改善。更细的横截面消除了此前的常量残差月份，没有把这些弱信号变成已验证 alpha。[49 行业报告](../.digalpha/run-20261201T190423Z-a3ac7eb5.html)。

官方源读取器每批最多 2048 行文本，采用 128 KiB 解压缓冲、64 KiB 单行限制、最多 200 万个选中数值单元；不会保留整段选中 CSV 文本。12 行业 ZIP/展开成员分别限制 2/8 MiB；49 行业为 8/32 MiB。FF 数据文件继续使用 2/5 MiB 限制。源日期乱序、重复、列数变化、空/重名字段和无分隔的混合数据段会明确报错。

固定合成 ZIP 基准中，9391 行 × 49 列的选中切片：三次中位数约 0.102→0.090 秒，解析约快 1.13 倍；跟踪内存峰值约 33.2→9.9 MiB，减少 70.3%，数值差为零。此内存统计不含已驻留的输入 ZIP，也不是进程总内存；耗时不含下载或内存跟踪。首轮分块实现曾变慢，原始基准保留；后续根据剖析修复了逐行解压与逐列类型配置开销。[最终基准](../.digalpha/run-20261201T190521Z-5119d49f.json)。

七个真实官方文件的日期、列名和数值均与冻结的旧式解析路径一致，差为零，验证报告保存各文件内容哈希。该检查证明解析一致性，不证明官方数据历史可得性或原数据本身正确。[真实源核对](../.digalpha/run-20261201T190814Z-22d03262.json)。

## 候选挖掘与实验

```powershell
# 内存中的合成数据；21 个预设候选，只验证工程流程
python -B -m digalpha discover

# 可选加入三个因果滚动岭回归组合，候选数增至 24；不使用 LLM
python -B -m digalpha discover --learned-blend

# 显式联网，内存读取约 1 MiB 的官方美国行业收益 ZIP；不保存原始数据
python -B -m digalpha industry-study --start 1990-01-01 --holdout-start 2018-01-01

# 推断层的噪声/信号对照，以及组合构造消融
python -B -m digalpha calibrate
python -B -m digalpha controls-check
```

`discover` 在开发期内分三个按时间排列的验证块，用“块净 Sharpe 中位数减去其标准差的一半”选择候选。选择冻结后只检查被选候选和事先规定的基础动量。收益标签不得跨越训练/验证或开发/留出边界。采用联合时间区块重采样，对同一轮全部候选做探索性的 max-t 校正；不会根据留出收益改方向、挑参数或自动批准实盘。

`--learned-blend` 加入固定输入、三个预设惩罚参数的滚动岭回归。目标为横截面收益排名，过去每个已实现日期等权；最多用最近 36 个持有期，至少需要 12 期。信号时刻只允许使用退出时间已到的训练标签。模型可按固定规则利用较早留出期中已经实现的标签做在线更新；后续留出信息不可用于当下预测。拟合轨迹记录训练标签截止时间和系数。

每轮先保存不可变的 `plan-*.json`，登记候选、成本、规则和留出范围。再次使用本地同一数据来源的重叠留出区间，会标记为探索性复用。已识别的美国股票研究来源之间，即使换了下载地址，也会标注相同市场时段曾被观察；不会当作独立历史。这个登记只了解本目录已有实验，不证明外部从未见过数据。

`industry-study` 使用 [Dartmouth 的 12 个美国行业组合](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_12_ind_port.html)，包含 14 个动量/反转窗口与波动率缩放候选；加岭回归后为 17 个。行业研究组合既不是个股，也不保证可直接交易，不会伪造市值、成交额或个股行业信息。原始 ZIP 在内存中处理、逐行选取需要的区段。

## 已有因子与美国研究来源

| 研究来源 | 基础信号 | 本项目改良假设 | 实现边界 |
|---|---|---|---|
| [Dartmouth 动量定义](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_10_port_form_pr_12_2.html) | 12–2 动量 | 波动率缩放 + 市值/行业残差化 | 用交易日近似月份；不是其原始组合收益复现 |
| [Dartmouth 短期反转](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_st_rev_factor.html) | 21 日反转 | 跳过最近一天 + 残差化 | 不等同于按市值分组加权的 ST_Rev |
| [AQR Betting Against Beta](https://www.aqr.com/insights/research/journal-article/betting-against-beta) | 252 日 OLS 低 beta 代理 | 市值/行业残差化 | 没有声称复现论文的 beta 估计、杠杆或 BAB 组合 |
| [NYU Amihud](https://www.cis.upenn.edu/~mkearns/finread/amihud.pdf) | 收益绝对值/美元成交额的 21 日均值 | 对数变换 + 残差化 | 原研究主要用年度度量；短窗口是这里的实验变体 |

行业处理也参考 [AQR Low-Risk Investing Without Industry Bets](https://www.aqr.com/insights/research/journal-article/low-risk-investing-without-industry-bets)。四个改良信号再组成固定等权的排名组合；权重和信号方向事先固定，没有根据留出收益挑选。

另外保留质量和经营盈利能力两个研究条目，状态为等待历史时点财务数据。来源、公式、父因子、实现差异、风险、下一步实验都在 `digalpha/catalog.json`。**改良属于待检验假设，不预设比原因子好。** 所有版本及负面结果均留存，不自动删掉弱因子，也不自动把表现好的版本标成可实盘。

## 真实数据如何接入

已有数据使用 CSV 接口读取，原文件不复制进项目，不缓存计算矩阵：

```powershell
python -B -m digalpha run D:\your-data\daily_slice.csv --provenance "数据商、数据版本、历史股票池与复权约定"

# 对已有大文件按日期和证券筛选；不复制数据或写入转换缓存
python -B -m digalpha run D:\your-data\large_history.csv --start 2010-01-01 --end 2024-12-31 --symbols "AAA,BBB,CCC,DDD,EEE,FFF,GGG,HHH,III,JJJ" --provenance "数据商与历史时点约定"
```

字段：`date,symbol,total_return_close,dollar_volume,market_close,market_cap,sector,eligible`。

详细定义和缺失值规则见 [数据约定](data_contract.md)。历史股票池、退市收益、当时可知的市值/行业信息必须由数据来源提供。没有这些数据时，本工程不会用今天的成分股和财务数据伪造历史，也不会把一个小规模免费样本宣称为全市场验证。

可以单独检查官方真实因子收益文件：

```powershell
python -B -m digalpha benchmark
```

这条命令才会联网，从 Dartmouth 下载一份小型美国五因子月度收益 ZIP，在内存解压和统计，只保存摘要、下载字节数与 SHA-256。它验证官方数据适配器，**不验证本项目个股因子公式的市场表现**。官方因子收益没有在这里扣除交易成本。

## 回测约定

- 收盘 t 生成信号，t+1 收盘执行，t+1+h 收盘结束持有期；默认 h=21 个输入交易日，区间不重叠。
- 高低分位多空组合总敞口为 1：多头 0.5、空头 -0.5。相同分数不通过证券代码强行打破平局。
- 默认交易成本为每单位实际成交额 10 bps；计入初始建仓、持仓漂移后的再平衡、最后清仓。不是仅按目标权重变化计费。
- 空头费率默认年化 100 bps，按期初空头名义金额估算。现金利率/融资收益设为零，不模拟冲击成本、借券失败或税费。
- 筛选条件只用信号时刻的信息：21 日平均美元成交额至少 500 万、市值至少 5 亿、当时可投资。
- 保留前 252 日预热；后续时间按 70%/30% 分成训练/留出，剔除收益标签跨越切分边界的窗口。两段分别从现金开始并清仓。
- 分数中性化不保证最终分位组合也中性，所以另报组合市值与行业暴露。
- 不对持有证券的缺失退出价格填零或静默剔除；遇到这类数据直接停止并报告。
- `demo/run` 固定计算九个基础/改良信号；`discover` 进行预设网格筛选，可额外启用滚动岭回归。查看过的留出集会变成研究样本；继续调参后必须用新的时段验证。留出观察数不足会标注，端点净值回撤可能低估期内回撤。

组合构造可通过 `--portfolio-method` 设置为 `quantile`（默认分位组合）、`buffered_quantile`（固定 10 个百分位的退出缓冲）、`neutral_rank`（在权重层对净敞口、市值和行业做约束）。`neutral_rank` 只用于有历史时点市值/行业的个股数据；约束在调仓时成立，期间会漂移，不包含市场 beta 约束。

`--max-asset-weight 0.03` 限制单证券绝对权重。达到限制时统一缩小整个组合、保留现金，以维持已有中性约束；此时总敞口可能低于 1。报告显示实际总敞口、最大持仓及组合暴露。降低换手或暴露不保证提高收益。

成本敏感性示例（每次另存独立实验，不覆盖原结果）：

```powershell
python -B -m digalpha demo --cost-bps 25
```

## 数据质量与信号诊断

```powershell
# 默认合成数据；已有 CSV 可使用 --csv、--provenance、--start、--end、--symbols
python -B -m digalpha audit
python -B -m digalpha diagnose --horizons 1,5,21,63 --delays 1,5,21

# 官方行业数据，仅诊断开发期，所有标签严格早于留出边界
python -B -m digalpha diagnose --industry --holdout-start 2018-01-01 --bootstrap-repeats 999
```

`audit` 报告必需字段缺失、价格内部断档、连续零收益、大幅收益跳变和可投资数量。不自动修补或改变股票池；事后才能识别的断档掩码绝不进入交易筛选。行业组合缺少个股市值/成交额是预期限制。审计不能认证退市处理、历史股票池或数据发布时间。

`diagnose` 报告不同持有期/执行延迟的 Rank IC、排名持续性、市值相关和信号间冗余。共同采样日期保证每个单元内收益标签不重叠；保留时间区块重采样。逐项区间与完整网格的联合探索性区间分开显示，缺失单元不冒充已经校正。默认最多 2000 个日期、64 MiB 标签缓存，不自动按结果调整参数。

## 月度波动率管理研究

```powershell
python -B -m digalpha volatility-study --start-month 1964-01 --holdout-month 2018-01

# 用已有小报告离线重算，不下载数据，不调用 LLM
python -B -m digalpha verify-study .digalpha\run-20261201T175926Z-63b21092.json --bootstrap-repeats 999
```

研究来自 Moreira 与 Muir 的 [NBER / Yale 论文](https://www.nber.org/papers/w22208)。使用四份 [Dartmouth 官方文件](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)，本轮合计约 253 KB，处理后释放，不保存 ZIP 或原始序列。月收益直接用官方月度定义；日数据只用于按自然月计算方差，不把每日多空收益简单复利冒充官方月收益。

固定比较六个因子 × 三种方法 × 两种滞后，共 36 个对照：方差倒数、上限 2 倍的方差倒数、上限 2 倍的波动率倒数；滞后一个或两个自然月。训练期估计缩放常数后冻结，仓位上限随后施加；不采用原论文的全样本缩放，不对留出结果排序选优。预设主要对照为市场因子的方差倒数、2 倍上限、滞后两个月。

这是已发表因子上的风险管理实验，和个股因子挖掘分开。单月方差使用日收益的样本方差；额外延迟一个月也不能证明数据当时已经公开。默认费用按目标倍数变化收取 10 bps，超过 1 倍的敞口另计年化 50 bps 融资情景；这些只是代理，缺少成分持仓时不能算真实成交额、漂移、借券和底层因子成本。费用可由 `--overlay-cost-bps` 与 `--financing-spread-bps` 指定。报告展示超额收益均值、波动率、Sharpe、成对差值及联合区间，不展示缺少现金组合定义的可投资净值或 CAGR。

`verify-study` 从保存的派生结果交叉复核各个版本、费用敏感性和基线指标，并固定比较 1、3、6 个月重采样区块。旧报告保持不变，新增报告记录原文件 SHA-256。它验证数值内部一致性，不认证原始来源、训练输入或历史时点正确性，也不产生新的市场证据。

## Beta 估计与组合构造对照

```powershell
python -B -m digalpha beta-study --start 1990-01-01 --holdout-start 2018-01-01
python -B -m digalpha ledger-performance --repeats 3
```

该实验依据 [Frazzini 与 Pedersen 的 BAB 方法](https://pages.stern.nyu.edu/~afrazzin/pdf/Betting%20Against%20Beta%20-%20Frazzini%20and%20Pedersen.pdf)，并显式保留与论文的差异。四个估计器是原有 252 日 OLS、其收缩版本、分开估计一年波动率与五年相关性的版本，以及对应收缩版本。后两者采用自然年窗口、单日对数收益波动率、连续三日对数收益的重叠相关性，至少要求 120 个波动率观测和 750 个有效配对相关性端点；不填补缺失收益。

每个估计器分别使用总敞口 1 的排名组合、两边按各自 beta 倒数缩放的组合，以及总目标敞口上限 2 的变体，共 12 个固定对照。统一收缩不会改变排名，因此排名组合是重复性对照；按 beta 缩放后杠杆会变化。分母非正或接近零时直接报出定义问题，不靠临时设下限修饰公式。

`beta-study` 下载 12 行业组合与官方日度市场/无风险收益，共约 1.19 MiB，只在内存使用。原有行业等权市场代理在这个实验中替换为官方 `Mkt-RF + RF`。这是行业组合实验，不是原论文的美国个股 BAB 复现；没有构造不存在的市值或行业字段。

新增账本逐日更新持股与现金，上月末信号在下一交易日收盘执行，按月再平衡，最后完整清仓。交易费用按包含漂移的实际账本成交额计算；现金按官方日 RF 计息，负现金加收融资利差，空头借券按日历天数/365 收费。参数为 `--cost-bps`、`--borrow-bps`、`--financing-spread-bps`，默认分别为 10、100、50 bps；短卖所得可用，不模拟保证金、借券失败、底层行业成分调仓及冲击成本。

组合破产时保留失败日期、终止净值与此前完整期间；不继续计算完整收益指标。其他固定对照独立运行，失败版本不删除。联合区间只覆盖完整结果并明确列出失败版本，不能当作对结果筛选后的确认性检验。报告同时展示估计 beta、实际市场暴露、日收盘回撤和费用影响；目标敞口限制在扣费前的调仓时成立，之后可能漂移。

`ledger-performance` 在合成样本上比较 12 个账本批量计算与逐个计算，逐项核对指标和期间结果。当前实测约 11 倍加速、数值差异为零；这不是与旧版端点回测的速度比较，也不是 alpha 证据。

## 存储约束

| 内容 | 默认行为/上限 |
|---|---|
| 原始行情、分钟数据、研报 PDF | 不保存、不批量下载 |
| 计算出的完整因子矩阵 | 仅在内存中 |
| 本地 CSV 输入 | 不复制；整读上限 32 MiB；有筛选条件时分块扫描已有大文件，只保留最多 64 MiB/25 万行；稠密面板最多 200 万格 |
| 候选信号矩阵 | 内存估算上限 128 MiB；超过时要求缩小切片 |
| 官方在线数据 | 单次压缩响应最多 2 MiB；月度 CSV 最多 5 MiB，行业 CSV 最多 8 MiB |
| 单份 JSON/HTML 报告 | 各最多 2 MiB |
| 可重建索引摘要缓存、当前 HTML 页面 | 各最多 2 MiB；只允许替换两个专用文件名 |
| 默认 `.digalpha` 目录 | 报告、索引缓存/页面与助手调用记录合计最多 32 MiB |

达到上限会拒绝新写入，**不会自动删除研究历史**。需要长期积累时可明确归档旧报告。`--store` 可以指定一个外部的小型记录目录；上限按每个目录计算，不是整块硬盘的全局配额。`python -B` 避免额外生成 Python 字节码缓存。

摘要缓存和固定页面是可重建的派生文件，原实验 `run-*`、计划 `plan-*` 和旧快照不允许原地替换。更新派生文件前预算包括旧文件与临时新文件同时存在的峰值；空间不足时缓存可跳过而仍返回索引，明确要求生成页面则报错。内容未变时不重写文件。

报告记录随机种子或已解析面板指纹、实现源码哈希、运行库版本、参数、研究卡片快照和来源，方便追溯。面板指纹避免为校验再扫描一遍大文件；它随 pandas 行哈希实现版本可能变化。在线 ZIP 仍记录原始压缩内容 SHA-256。用户 CSV 本身仍由用户管理，程序不会替用户维护数据版本。没有安装大型训练框架。

新报告使用紧凑 JSON，保留完整浮点精度和所有字段，阅读入口为 HTML；旧记录不修改。本轮 beta 结果按同样内容测量，可从约 1.39 MiB 降至约 0.99 MiB，减少约 28% 的空白开销。

`performance` 专门测量读取、计算和评估。它会在系统临时目录生成一个受限的小 CSV 测试文件，退出时自动清除；基准采用三次热缓存运行中位数，不代表冷盘吞吐。普通数据读取、因子实验不生成这类临时文件。

## 可选 LLM 研究助手

不用 LLM 也能完成因子计算与评估。默认 `research` 只生成手工研究卡模板：

```powershell
python -B -m digalpha research --source aqr_bab --text examples\research_note.txt
```

如果以后要开启 API，需要同时满足环境开关和命令开关：

```powershell
$env:DIGALPHA_LLM_ENABLED = "1"
$env:DIGALPHA_LLM_MODEL = "你选择的兼容模型"
# 用你自己的密钥管理方式设置 DIGALPHA_LLM_API_KEY；不要把真实密钥写入仓库。
python -B -m digalpha research --source aqr_bab --text examples\research_note.txt --enable-llm
```

默认服务地址为 `https://api.openai.com/v1`，也可通过 `DIGALPHA_LLM_BASE_URL` 配置 HTTPS Chat Completions 兼容服务；服务必须支持 `max_completion_tokens`。`.env.example` 只是字段说明，程序不自动加载 `.env`。接口字段依据 [官方 Chat Completions API 文档](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)。

助手只接收指定文本片段与来源元数据，不发送行情或整个项目；每次片段最多 24,000 UTF-8 字节，输出最多 1,500 completion tokens，每个存储目录每天最多 3 次请求（UTC 日界线），失败也计数且不自动重试。这是请求数与 token 限制，**不是精确美元费用上限**；实际费用取决于服务商和模型。

输出经过结构验证，始终标成待审阅草稿。助手不能执行返回的公式/代码、自动修改因子库、自动挑选参数或下单。没有进行过真实模型 API 调用；API 路径用模拟响应测试。

## 维护与验证

0.23 全套 343 项离线自动化测试通过，Windows 本机 wheel 构建、隔离安装及工作区外命令检查通过；最新工程优化与真实实验结果分别记录，不把计算加速当作因子收益改善。

```powershell
python -B -m unittest discover -s tests -v
```

测试覆盖：未来数据不改变过去信号/岭回归预测、收益缺失不填充、下一收盘执行、手算盈亏、费用与持仓漂移、训练留出隔离、中性化、优化前后数值一致性、流式读取、组合约束、噪声/注入信号对照、实验登记、存储预算、API 默认关闭与调用配额。它们验证实现约束，不替代金融假设的实证研究。

另有因子库检查：数据域与行业数量隔离、旧定义版本保留、未选候选无虚构留出、失败与未完成计划区分、索引不反复导入自身、书目选择不按 t 值排名，以及页面转义。自然月模块另测独立标量公式、不同缺失掩码、奇异回归、完美拟合的数值噪声、未来因子修订隔离和月末执行边界。读取器覆盖跨块重复、错误日期/列数、资源边界和 pandas 写时复制模式。新增缓存检查覆盖内容变化、损坏重建、源代码变化、当前目录更新、容量与替换失败隔离，性能基准比较整个索引内容。

本机还用已有 Edge 验证了索引的搜索、无匹配、分类、失败筛选和谱系链接；没有安装浏览器或新包。可选的 `tools/check_library_browser.py` 使用本机 Windows Edge 和已安装的 `websocket-client`，不属于核心运行依赖；它使用临时浏览器配置并在退出后清理。

代码分工：`data.py` 读取；`factors.py` 信号与改良；`backtest.py` 端点评估；`quality.py` / `diagnostics.py` 审计与诊断；`factor_data.py` / `volatility.py` 月度风险管理；`beta.py` / `beta_study.py` beta 复现与对照；`calendar_signals.py` / `calendar_study.py` 自然月特征与固定融合；`ledger.py` 逐日资金账本；`replay.py` 离线结果核对；`catalog.json` / `library.py` 研究卡与证据库；`sources.py` 书目扫描；`research.py` 可选助手；`storage.py` 小存储；`report.py` 报告；`cli.py` 命令入口。

真实个股验证仍需要可提供历史时点美国股票池、退市和公司行为的数据源。BAB 的估计和组合公式已有独立实现，但严格个股复现、财务因子和分钟级网络仍未实现。后续继续扩大美国研究来源、改进可证伪的实验假设与归因；目前没有确认可实盘 alpha。
