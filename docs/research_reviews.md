# 研报审阅与离线实验计划

0.29.0 将人工核对保存为小型、不可变记录。全流程不调用 LLM，不下载全文或新行情。当前按用户要求暂缓新增数据接入，缺数据的研究保留为待办。

## 创建和提交审阅

```powershell
python -B -m digalpha research-inbox
python -B -m digalpha research-review-template --source-type feed --source PAPER_ID
python -B -m digalpha research-review-template --source-type catalog --source nyu_amihud
python -B -m digalpha research-reviews
```

模板和列表只输出到终端。`PAPER_ID` 替换为已保留 RSS 论文的 `paper_id`；也可选 `catalog` 中的来源 ID。模板冻结当时的来源元数据、内容哈希及来源记录引用，公式保持空白，不猜测公式或执行审阅文本中的代码。

把模板保存为 UTF-8 JSON 后填写。PowerShell 7 可用 `| Set-Content -Encoding utf8NoBOM review-draft.json`。草稿放在受管理的 `.digalpha` 以外；它不计入研究目录预算，请只保留需要的少量工作文件。正式提交的 JSON 受预算限制。

| `decision.status` | 含义 | 可以执行吗 |
| --- | --- | --- |
| `draft` | 未完成核对 | 不可以 |
| `deferred` | 等待数据、方法澄清等；必须写审阅者和原因 | 不可以 |
| `rejected` | 暂不采用；保留理由及历史 | 不可以 |
| `reviewed` | 审阅者声明已填写完整证据 | 还须满足输入、实现和版本约束 |

`reviewed` 必填：审阅者、理由、原公式、原文 HTTPS 链接、页／章节／公式位置、所需字段、可得时间与滞后、股票池、实现差异、评价设计。`data_status` 可为 `missing`、`saved_proxy` 或 `synthetic`。缺数据时即使方法已审阅，也不生成执行计划。新公式可完成审阅、保持 `protocol=null`，等待编写和验证实现。

这些是人工声明。系统检查结构、引用和执行约束，不能证明原文支持该公式，也不鉴别审阅者身份。`reviewed` 不是因子上线批准。

```powershell
python -B -m digalpha research-review-submit review-draft.json
python -B -m digalpha research-reviews
```

提交只保存 `review-<完整 SHA256>.json`，不会回测。相同内容且实现版本未变时不新增文件。重新获取模板会绑定上一份审阅，修改后追加新版本；旧草稿不能覆盖新的判断，全部历史保留。

## 绑定已有计算方法

有本地月度输入时，可选 `factor_mixture`、`size_momentum`、`size_hedge` 或 `hedge_controls`。模板必须指定相邻报告原文件名；提交时核验类型、月度输入、覆盖范围、哈希及递归引用。没有输入时先使用不带 `--operation` 的待补数据模板。

```powershell
python -B -m digalpha research-review-template --source-type catalog --source us_value_momentum_everywhere --operation factor_mixture --input-file EXISTING_RUN.json
```

`EXISTING_RUN.json` 是占位符，替换为研究目录内原始命名的 `run-YYYYMMDDTHHMMSSZ-xxxxxxxx.json`。不复制大数据。保留系统提供的 `protocol.contract_sha256`，人工填写该固定实现与论文的差异。

工程检查可选 `synthetic_seasonality`，无须输入文件，`data_status` 必须为 `synthetic`。已有输入若为合成数据，同样不能标成真实市场代理。重复使用已有市场输入也不增加独立样本。

正式计划冻结科学契约、参数、输入引用，以及“研究 + 独立复核”两步配置。`formula` 只是可审查的文字，修改它不会改变注册计算函数。新公式仍需编程、测试和登记；计划只代表注册方法的改编，不能声称自动严格复现论文。

```powershell
python -B -m digalpha research-review-plan REVIEW_FILE.json
# PowerShell 7：保存上面的输出为 UTF-8、无 BOM 的小型 TOML
python -B -m digalpha research-review-plan REVIEW_FILE.json | Set-Content -Encoding utf8NoBOM reviewed.toml
python -B -m digalpha workflow reviewed.toml
python -B -m digalpha workflow reviewed.toml --resume JOB_ID
```

`REVIEW_FILE.json` 替换为提交命令返回的完整审阅文件名。导出只读，不执行实验；导出与实际执行都检查最新审阅、当前来源、代码版本、科学契约及所有输入引用。步骤开始和结果提交前再次核对，发生变化时停止；未提交输出保留并隔离。

工作流的 `research_review` 字段绑定审阅文件，不能保留绑定却修改参数、输入或步骤。独立普通工作流仍可用，但没有绑定的结果不能宣称来自正式审阅计划。`workflow --validate-only` 只查配置结构，不替代 `research-review-plan` 的本地依赖核验。

## 存储和归档

- 正式审阅每份最多 32 KiB，每个目录最多 128 份（含修订）。与 RSS 共用 **2 MiB 子预算**，计入 **32 MiB 总预算**；实验结果计入总预算。满额拒绝写入，不自动删旧文件。
- 保存简短证据说明和链接，不保存大段原文、PDF、原始行情；列表不生成 HTML，模板不批量创建文件。
- `doctor` 核对哈希、修订链及工作流绑定，快照保存全部审阅并验证恢复。旧代码或过期采集状态限制新执行，但不因此破坏历史归档。
- 哈希是本地一致性核验，不是签名或防恶意改写系统。审阅不会自动晋级为因子有效性证据。

测试覆盖缺数据、元数据修订、参数／代码／输入变更、失败输出隔离、容量、恢复，以及合成工作流的计算和独立复核。工程检查通过不表示发现有效 alpha。
