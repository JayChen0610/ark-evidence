# Ark Evidence · 查询工具与问答评测

[工具与问答评测报告](results/evaluation/report.html) · [人工校准](results/evaluation/report.html#calibration) · [抽检对照](results/evaluation/人工抽检对照.csv) · [逐题记录](results/evaluation/逐题明细.csv) · [检索实验](RETRIEVAL.md)

方舟文档助手将两种只读查询工具与混合检索结合，支持引用定位、配置预览、会话统计和超时降级。实验使用 2026 年 12 月 22 日归档的 10 篇 Markdown 文档，共 430 个切片。所有成绩限定于这份快照。报告和抽检页可以直接在浏览器打开，不依赖模型。

## 运行方式

先按[项目首页](README.md#run-locally)准备环境和语料。网页与命令行共用同一套策略。模型首次加载需要时间。输入「strict 参数怎么设？」后可选编号，或先问「参数怎么设？」再补充 stream。请勿输入真实密钥。

```sh
python -m ark_evidence.web --open
python -m ark_evidence "Windows CMD 临时环境变量在哪配？"
python -m ark_evidence "Chat API 的 stream 参数怎么设？" --json
python -m ark_evidence --chat
python -m ark_evidence --stats
```

## 工具、会话与异常

| 模块 | 用途 |
|---|---|
| [目录和参数](ark_evidence/lookup/catalog.py) | route 判断查询类别。lookup 接收问题、工具名和可选的候选编号。目录返回 section、url，参数另含 parameter、default。claims 通过从 1 开始的编号指向 evidence 中的原文。|
| [70 个字段](ark_evidence/lookup/fields.py) | 记录字段、默认值、设置提示、适用条件和原文行号。未注明、依模型变化、示例值与真正的 null 分开处理。|
| [路由和回退](ark_evidence/lookup/runtime.py) | 先检查敏感信息。工具限时 700 毫秒，最多 4 个在途线程，超时、异常、繁忙或无效结果切换到 BM25。无可靠证据就明确拒答。普通问题走向量和 BM25 混合检索，取前三片。|
| [证据核验](ark_evidence/lookup/quality.py) | A 为基线提示词，B 增加适用范围与拒答要求。比较模型 Y、N 两个首 token 的 logit 差，经 sigmoid((Y−N)/4) 得到排序分数。分数不表示准确率。参数类单独核验，避免误拦“未注明默认值”。|
| [运行策略](ark_evidence/lookup/policy.json) | 使用 A。目录和问答阈值 0.96，参数阈值 0.50。多候选检查与问题是否相关，缺字段直接反问。阈值以下拒答并移除候选结论。|
| [网页服务](ark_evidence/web/__main__.py) | POST /ask 传 question，可附匿名 user 和上一次追问返回的 session。续问令牌 15 分钟内单次有效。GET /stats 查看本机统计。|

本机日志 .runtime/events.jsonl 只保留时间、匿名用户摘要、会话号、轮次、路由、动作、状态、降级与耗时，不保存提问正文。网页以同一浏览器本地标识计一位用户，命令行以一个进程计一位用户。平均问询数等于问询总数除以不同用户数，另列每会话轮数。统计范围为文档问答，配置预览表单独立。未发生调用时成功率为空。原始问题仅在内存中用于承接追问。模拟回放的日志与日常问答分开。

## 可复验的实验

```sh
python -m ark_evidence.corpus check
python -m unittest discover -s tests -v
python -m ark_evidence.lookup.measure
python -m ark_evidence.lookup.report
```

精确重建需要与 data/snapshot.json 一致的原文和切片。缺少快照时仍可查看报告、运行离线测试并核对已发布的人工评分。完整重跑会改写同名结果，建议保留原记录。下面的命令使用本机 GPU，第一条固定评分只测工具执行逻辑，第二条启用真实模型，第三条重跑冻结的问答策略。

```sh
python -m ark_evidence.lookup.replay
python -m ark_evidence.lookup.replay --model
python -m ark_evidence.lookup.final_run dev test blind acceptance
python -m ark_evidence.lookup.report
```

离线实验按输入、提示和模型复用 .bench-cache/evaluation 下的同一推理输出。更改生成逻辑时应换用空缓存。缓存耗时不能作为线上延迟。在线问答和真实工具回放不读取答案缓存。真实回放另存 [replay-model.json](results/evaluation/replay-model.json)，故障注入、动作断言和每个问题都可追溯。

## 如何读结果

- [D、H 题集](data/benchmarks/lookup.json) 各 48 题。先在 D 对照普通检索基线、工具版 A 与 B。再用 19 档阈值比较两版，优先满足目标、通过数高、误答少、误拒少，其余相同选接近 0.50 的方案并保留 A。A 与 B 均有 18 条问题走生成，其余由工具或前置检查处理，不能把这些算成提示词改善。
- H 首测有 7 条失败，理解 4、表达 2、检索 1。冻结原始候选、模型和提示，只改阈值，H 的通过数从 41 提升到 45。D 和 H 共 96 题中，0.96 和 0.97 同分，取较低的 0.96。随后才加路由修正和参数专用判据。图中使用单阈值实验，不把后续修改的收益计入这轮对照。
- [F 题集](data/benchmarks/blind.json) 另测 48 题，首测错 3 条。修正删除动作的同义词、自动操作证据和未知字段路径后，D、H、F 共 144 条只报告回归效果。首测及后续成绩留在不同文件。历史目录逻辑见 results/evaluation/catalog-final-to-v1.patch 与 catalog-final-to-v2.patch，原始提示、逐题输出和评分提示均在对应实验 JSON 内。
- [V 验证集](data/benchmarks/acceptance.json) 独立出题，未参与阈值选择。48 条题干均与前 144 条不同，24 道正例中 12 道与旧题共享至少一个证据切片。全部题目及参考标签由 AI 根据快照编写。每组正、负各 24 道，各含 8 道目录、8 道参数和 8 道普通问答。不能推断对全新文档或线上用户的泛化能力。
- 误答率按错误实答数除以全部问题。总拒答率按明确拒答数除以全部问题。引用支持率按满足原文定位、命中标注来源、模型判引用支持的实答数除以全部实答。无答案题即使贴上相似的真引文也不算支持。无答案题只有明确拒答才通过。正例的追问和拒答均计误拒。所有指标按题计，不按引用行数计。
- [检索失败](results/evaluation/检索失败.csv)、[理解失败](results/evaluation/理解失败.csv)、[表达失败](results/evaluation/表达失败.csv) 按批次保留主因。候选缺失、路由无结果记检索，错误处理限定条件或答非所问记理解，已有依据却发生引用格式或字段校验失败记表达。重复批次不能相加当独立样本。
- V 集独立首测为 43/48，其中 19/21 条回答有引用支持，24/24 道无答案题拒答，3/24 道有答案题误拒。保留 acceptance-A-3-initial 文件。随后增加对指定文档、标识符及子章节的正文检索，修复同一参数的设置与缺省连问。该批同题复测为 48/48，见 acceptance-A-3-final。修复后尚无新一批独立数据，不能把复测推为线上表现。
- 生成、核验和事后评分均使用本地 Qwen3-4B-Instruct-2507 4bit，提示词独立，但同模型会有相关偏差。评分看引文及参考要点，生成和核验看不到标签。原始评分与规则复算分开保存，模型误判不回填成正确标签。

## 人工抽检与评分校准

批次 `2773dd84` 已评完 36 条。V 同题复测抽取正负各 12 条，另加 H 和 F 首测的 10 条错例、普通检索基线的 2 条误拒。V 样本 24/24 一致，历史难例 9/12 一致。合计 33/36 一致（91.7%）。抽检有意多选难例，仅用于核对初筛与真人判断之间的偏差。

| 初筛结果 | 人工合格 | 人工不合格 |
| --- | ---: | ---: |
| 模型合格 | 29 | 0 |
| 模型不合格 | 3 | 4 |

F25、H25、H37 均为人工合格、模型不合格。前两题要核对权限章节是否说明特定条件，后一题要区分「文档未注明」和「没有上限」。最终版均明确拒答。对双方合格的答案，增加预期动作与实际动作的交叉核对，另列出 5 条历史误拒。最终版 D02、D16、H03 已通过，H17、H20 仍被误拒。此项核对只用于离线评测，保留原始两组评分及问答阈值。

运行 `python -m ark_evidence.lookup.report` 时使用[脱敏评分](data/benchmarks/review-scores.json)重建汇总和逐题对照。程序依据页面相同的紧凑 JSON 计算 SHA-256，逐项检查题号、分数与双向误判统计。批次或汇总不一致时停止，避免将旧评分套用到更改过的回答。完整重做实验请另存副本并移出旧评分，再重新抽检。

持有浏览器原始备份时，可在项目目录核对导出时间、逐条评分时间和数据格式，然后重算报告。若已有不同评分，导入命令会停止。公开仓库不含原始备份，评分文件中只保留批次、文件摘要、题号、分数和汇总。另附[独立复核工作台](results/evaluation/review.html)，新浏览器不会自动填入已发布的分数。

```sh
python -m ark_evidence.lookup.calibration "/path/to/review-export.json"
python -m ark_evidence.lookup.report
```
