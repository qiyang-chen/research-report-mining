# 本地研究系统运行与故障处理

> 仓库发布说明：本文的 `.digalpha` 报告链接仅适用于原本地研究目录，实验数据不随 Git 分发。可直接查看的历史验收证据见 [0.25.1 JSON](evidence/release-0.25.1.json)，新克隆的运行方式见 [README](../README.md)。

本手册适用于当前 Windows 单机研究流程。跨平台 CI 配置存在不等于已经通过远程验证。网络文件系统、多机并发、机器断电、实盘下单和无人值守服务不在已验证范围内。完整交付标准见[单机验收](single_machine_acceptance.md)。

## 日常运行

在工程目录执行，使用同一 Python 和同一份代码。LLM 保持关闭。

0.26.0 可先运行 `python -B -m digalpha storage` 查看按类别统计的逻辑文件字节、MiB、剩余额度和最大文件。这个只读查询不读取报告内容，不会创建缺失目录，不会删除或写入任何记录；原始数据候选只依据文件扩展名。源码、Git 历史、Python 环境和内存不计入选定研究目录的 32 MiB。

```powershell
python -B -m digalpha doctor
python -B -m digalpha workflow examples/workflows/verify-existing.toml --validate-only
python -B -m digalpha workflow examples/workflows/verify-existing.toml
python -B -m digalpha library --view
```

`verify-existing.toml` 引用本工作区已有的真实研究，执行独立数值复核而不下载行情。其他工作区需替换输入文件名。新研究可用合成示例验证流程，真实季节性配置则明确允许三个固定数据源。操作范围仍由白名单限制。

```powershell
python -B -m digalpha operations
python -B -m digalpha workflow examples/workflows/monthly-research.toml --validate-only
python -B -m digalpha workflow examples/workflows/monthly-research.toml
python -B -m digalpha workflow-list
```

月度研究示例包含因子融合、大小盘动量、动态对冲、静态对照及各自独立复核，合计八步。已有月度输入绑定来源报告与内容哈希；没有网络下载，也没有把已经观察的历史改称新样本。不同输入类型的步骤不能错误串接，已隔离结果不能直接成为新步骤的输入。

执行后保留输出中的 `job_id`。研究结果、计划和事件均为不可变文件；修改公式应产生新版本、新计划和新运行。不要直接修改历史 JSON 来“修复”收益或绕过哈希验证。

## 进程结束后的恢复

```powershell
python -B -m digalpha workflow-status JOB_ID
python -B -m digalpha doctor
python -B -m digalpha workflow examples/workflows/verify-existing.toml --resume JOB_ID
```

状态 `incomplete` 表示缺少终止事件，不意味着数值计算从未执行；`failed` 或 `interrupted` 保留已记录的失败信息。恢复验证全部已提交输入输出后，跳过成功步骤，重试未提交步骤。成功提交后、写入整个工作流完成记录前发生中断，也不会重算已经提交的步骤。

已完成的工作流再次恢复只读核验，不追加事件。配置、实现代码、Python／NumPy／pandas／工程版本、目录卡或契约变化时恢复会拒绝。升级时先停止旧进程，更新文件后重启解释器；运行器发现源码与加载时指纹不同也会拒绝新任务。升级后可以查询旧状态和复核旧数据，但不能把新代码伪装成原任务继续执行；应显式创建新运行。保留原环境与代码版本是操作方的部署责任，系统不会自行安装旧依赖。

## 取消任务

```powershell
python -B -m digalpha workflow-cancel JOB_ID --reason "Stop after the current calculation"
python -B -m digalpha workflow-status JOB_ID
```

取消请求是不可变小文件，重复请求不会覆盖原原因。运行器在下一步骤开始前，以及当前计算完成、提交输出之前检查它。正在进行的 NumPy 运算不会被强杀；看到请求并记录 `cancelled` 之前，状态仍可能是 `running`。尚未提交的输出保留并隔离，已提交步骤保持原样。

`cancelled` 是终止状态，不能通过 `--resume` 撤销；继续研究需显式创建新任务。完成后的任务不接受新的取消请求。请求与完成的竞态可能留下未生效请求，最终以工作流事件状态为准，不能凭请求文件认定取消已完成。

## 写锁与并发

底层写入和计划登记分别使用 `.write.lease`、`.experiment.lease`，二者是持久保留的零字节内核锁文件。工作流另有一字节任务锁。进程退出或被强制结束会释放内核锁；文件存在本身不意味着仍有进程占用。不要删除这些文件，否则可能导致不同进程持有不同文件对象的锁。

并发写入竞争采用立即报错，不无限等待、自动重试或按 PID／文件时间猜测归属。`doctor` 显示瞬时锁状态；核验稳定库存前先停止新的研究写入。不要同时使用新旧版本写同一目录。

旧版 `.write.lock`、`.experiment.lock` 是另一种锁协议。如果遇到它们，新版本保留并拒绝获取相应写锁。先核查旧进程及其所属任务、确认已停止，再按操作方的归档流程处理旧锁。程序不自动删除、越过或推断它已过期。

## 结果进入因子库的条件

| 报告情况 | 因子库行为 |
|---|---|
| 工作流结果，提交事件及所有关联哈希有效 | 纳入并标注“工作流提交已核验” |
| 工作流产生文件，但没有对应成功提交 | 保留文件，列入暂未纳入证据的报告，不累计因子证据 |
| JSON／HTML 缺失配对、页面为空或超过上限 | 保留并隔离，不推断完成 |
| 旧版成对报告，无工作流来源 | 保留原研究证据，标注“历史报告，未追认工作流提交” |
| 新版独立命令成对报告 | 标注无工作流提交记录，不追认工作流保证 |
| 提交日志损坏、上游或已提交输出哈希变化 | 索引报错，停止本次构建，不静默跳过坏记录 |

命中摘要缓存也会重新验证提交记录、上下游工件和报告配对，不能凭旧缓存让失去提交证明的结果继续进入证据。运行期间可能看到保守的暂时隔离，完成后再次构建即可；不要求全库同时更新的事务快照。

发布器自动给工作流内的报告绑定任务、步骤、尝试号、实现指纹和发布模式，操作模块漏传这些字段也不会被当作普通历史报告。失败记录和未提交研究仍可直接查看，隔离不等于删除或断言因子无效。

## 不完整文件、损坏与预算

写入先将所有工件暂存、刷新，再逐个发布。多文件发布没有全局原子性；进程终止可能留下 `.pending-*` 或部分成品。它们计入 32 MiB 预算，`doctor` 会提示，系统不自动清理，也不承诺在所有故障下都能写出终止事件。

若已有提交记录但文件哈希不一致，不要改提交记录去匹配新文件。先保留目录、事件和错误，再与可信备份逐项比对；无法恢复原内容时，应将该运行视为不可验证，在新的完整目录中重做研究。系统不自动修复，也不提供签名认证。

预算不足时停止新写入。不要为继续挖因子直接删除失败实验或低收益实验；应由操作方显式归档完整引用闭包，并在恢复演练验证后安排后续目录。没有自动删除／轮转功能，也没有通过复制大量原始行情扩容。

## 显式归档和恢复

先准备自己选定的备份父目录；归档不能放在被归档的研究目录内，目标归档文件和恢复目录都必须不存在。

```powershell
python -B -m digalpha snapshot-export D:\research-backups\digalpha-snapshot.zip
python -B -m digalpha snapshot-check D:\research-backups\digalpha-snapshot.zip
python -B -m digalpha snapshot-restore D:\research-backups\digalpha-snapshot.zip .digalpha-restored
python -B -m digalpha --store .digalpha-restored doctor
python -B -m digalpha --store .digalpha-restored library --view
```

导出同时获取计划、写入及任务锁；有活动任务时立即拒绝。归档包含研究、计划、事件、取消请求及需要人工审查的未提交工件，逐文件登记大小和 SHA256；可重建页面／缓存与通用锁不打包。压缩文件和展开内容分别受 32 MiB 约束，单文件仍沿用报告、计划、事件各自上限。

恢复验证完整清单与内容，在新建的临时目录写入并检查健康状态，最后发布到新目标；不会合并或覆盖现有目录。路径穿越、重复大小写名称、符号链接、超限和内容不一致均拒绝。原来需要人工审查的报告恢复后仍需审查，不会因备份而变成成功结果。失败时清理的仅是本次创建的临时副本，原目录与现有目标保持不变。

导出本身不释放原目录空间，系统也不会自动删掉源文件。正式验收使用临时归档和恢复副本，完成后清理，只留下小型验收记录。快照哈希是本地完整性校验，不是对能同时改写清单和内容的攻击者的身份认证。

## 交付验收

研报的采集新鲜度通过 `research-status` 查询，默认成功检查超过 75 分钟或缺少预期来源时返回 2；任务是否启用仍须查询 Windows 计划任务。正式审阅、缺数据待办及绑定离线工作流的步骤见[研报审阅与离线实验计划](research_reviews.md)。

```powershell
python -B tools/check_distribution.py --unit-tests
python -B tools/check_distribution.py
python -B tools/check_release.py --store .digalpha
```

故障测试在独立临时目录启动真实子进程，在暂存、部分发布、提交前、提交后及完成记录写入后的检查点强制结束进程；另测写锁和计划锁的并发排他及退出释放。被测计算使用明确的合成小型报告，验证的是存储／调度语义，不证明金融收益。全量测试另外包含真实计算的合成工作流、独立数值回放及数学性质检查。

安装验收离线构建 wheel，在工作区外安装并运行查询、完整合成研究／复核、重复恢复及快照恢复，验证版本、资源和导入来源，随后清理临时产物。完整发布验收另检查真实研究数值对照、真实库恢复和至少 64 个连续计算作业。测试进程及安装查询设有 Python 审计约束；这不是操作系统级沙箱。

本轮证明的是进程崩溃恢复与本地工件一致性。断电持久性、共享磁盘锁语义、磁盘满／损坏的全面故障矩阵、长期负载、数据源历史修订以及历史时点个股可用性，仍需独立验收。哈希链不能防御能重写整个目录的攻击者；工程检查也不能将探索性因子自动认证为可交易 alpha。
