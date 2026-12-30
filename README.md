<img src="ark_evidence/web/folio.svg" width="166" align="right" alt="原文引用定位">

# Ark Evidence · 方舟文档助手

在本地查询[火山方舟开发者文档](https://docs.volcengine.com/docs/ark?lang=zh)。查配置时返回章节和链接，查参数时说明字段、默认值与适用条件。用户可以沿引用回到原文。

[检索与引用](RETRIEVAL.md)　·　[工具与评估](EVALUATION.md)　·　[逐题评测](results/evaluation/验证集对照.csv)　·　[人工抽检](results/evaluation/人工抽检对照.csv)　·　[自动化检查](https://github.com/JayChen0610/ark-evidence/actions)

## 快速查看

下载仓库 ZIP 并解压，用浏览器打开 `results/evaluation/report.html`。滑动阈值可比较误答和拒答，切换批次可查看修复前后的逐题答案。「人工校准」列出模型与人工的分歧。查看报告无需安装 Python 或模型。

| 想了解什么 | 入口 |
| --- | --- |
| 如何从 430 个文档片段中检索和定位原文 | [检索实验](results/retrieval.html) · [引用核验](results/citations.html) · [检索基线代码](https://github.com/JayChen0610/ark-evidence/tree/bacfd12f419c03eaf537c843c708d9b22b1e8e87) |
| 怎样查目录、查参数和处理多轮追问 | [查询工具](ark_evidence/lookup/catalog.py) · [字段定义](ark_evidence/lookup/fields.py) · [会话与降级](ark_evidence/lookup/runtime.py) |
| 为什么采用不同阈值 | [交互报告](results/evaluation/report.html) · [阈值扫描](results/evaluation/阈值扫描.csv) · [运行策略](ark_evidence/lookup/policy.json) |
| 如何复查误答和误拒 | [检索失败](results/evaluation/检索失败.csv) · [理解失败](results/evaluation/理解失败.csv) · [表达失败](results/evaluation/表达失败.csv) |
| 如何独立打分 | [抽检工作台](results/evaluation/review.html) · [脱敏评分](data/benchmarks/review-scores.json) · [校准代码](ark_evidence/lookup/calibration.py) |

## 试问三句

- **Windows CMD 临时环境变量在哪配？** 返回「环境变量配置指南 → Windows 配置说明 → Command Prompt (CMD) → 临时配置」及链接。
- **Chat API 的 stream 怎么设？** 返回字段 `stream`、默认值 `false` 及流式返回说明。只问 `strict` 时先列出同名字段，用户可按序号选择。
- **API Key 的白名单能按工作日限制访问吗？** 这批文档仅说明权限设置，无法确认按工作日限制访问。证据不足时明确拒答。

## Results

检索实验在 10 篇文档上比较了三种方案。32 道测试题的 Recall@3 从纯向量的 87.50% 提高至混合检索的 92.19%。加重排后达到 95.31%，平均耗时从 47 ms 增至 1,143 ms，默认保留混合检索。

问答评测共 192 个不同题干，96 个问题在文档中没有答案。引用支持率按实际作答计算，未覆盖拒答率和有用问题误拒率分别按无答案题和有答案题计算。

| 批次 | 引用支持率 | 未覆盖拒答率 | 有用问题误拒率 |
| --- | ---: | ---: | ---: |
| V 独立首测，48 题 | 19/21 · 90.48% | 24/24 · 100% | 3/24 · 12.50% |
| V 修复后同题复测，48 题 | 24/24 · 100% | 24/24 · 100% | 0/24 · 0% |
| D、H、F 已见题回归，144 题 | 70/70 · 100% | 72/72 · 100% | 2/72 · 2.78% |

**工具可靠性。** [65 个模拟会话](results/evaluation/工具回放.csv)共调用 74 次，71 次成功（95.95%），平均每位模拟用户提问 1.14 次。三次注入故障均计为失败。超时或异常时切换至 BM25 普通检索，检索也失败时说明无法核实。

**单变量优化。** H 首测 7 条失败中，理解偏差占 4 条。固定候选、模型和提示词，仅将阈值从 0.50 提至 0.96，理解失败降为 0 条，通过数从 41/48 提升至 45/48。后续单独核验参数字段并保留参数阈值 0.50。

![误答率与拒答率随阈值变化的实测曲线](results/evaluation/误答率与拒答率权衡曲线.png)

## Methods and limitations

- 生成与初筛均使用本地 Qwen3-4B-Instruct。36 条人工抽检中，双方同判合格 29 条，同判不合格 4 条，评分一致率 91.7%。其中 12 条是有意选入的历史难例。一致率只衡量本批次的评分差异。
- 最终回归仍误拒 Java 依赖名和突发流量处理建议两题。V 修复后使用同一批问题复测，对全新问题的效果有待验证。
- 结果对应 [2026 年 12 月 22 日文档快照](data/snapshot.json)。仓库保留引用片段和来源信息，排除原文全文、模型权重、缓存、运行日志、密钥和原始人工评分备份。

## Run locally

查看已保存的结果和运行离线检查可使用 Python 3.12。部分测试需要本地快照，未安装时会跳过。安装 Node.js 后可一并测试抽检页和报告的交互逻辑。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.2.6
python -m unittest discover -s tests -v
```

在 Apple Silicon Mac 上使用本地模型时，继续执行以下命令。需安装 curl，首次运行会从官方文档站和 ModelScope 下载数据。如果上游文档已更新，请先核对版本与引用行，再复现实验。

```sh
python -m pip install -r requirements-mlx.txt
python -m ark_evidence.corpus fetch
python -m ark_evidence.corpus build
python -m ark_evidence.corpus check
python -m ark_evidence.retrieval.download --runtime
python -m ark_evidence.qa.download
python -m ark_evidence.web --open
```

本地服务使用 `127.0.0.1:18756`。命令行支持 `python -m ark_evidence --chat` 和 `python -m ark_evidence --stats`。配置工具只预览命令。可选的旧版 `--backend ark` 会向远端发送问题和检索片段，可能产生费用，本次评测使用本地模型。
