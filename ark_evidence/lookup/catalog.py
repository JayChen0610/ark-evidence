"""Two read-only tools. Resolve a name, disambiguate, then cite pinned source lines."""

import json
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

from ark_evidence.corpus.build import read_chunks, validate_chunk
from ark_evidence.paths import DATA
from ark_evidence.qa.generation import abstain, citation_at, read_verified_source, screen_question

from .fields import AUTH, BURST, ENV, FIELDS, FLOW, KEYS, MISSING, REQUIRED, Field

DIRECTORY = re.compile(
    r"查目录|哪(?:里|一节|儿)(?:讲|介绍|提到|说明|写|可以|能)|文档.{0,6}(?:入口|章节|哪儿|在哪里)|在哪(?:里|儿)?(?:配|设|找|查|看|开|填|调|改|写|读|管理|编辑|声明|申请|获取|创建|禁用|删|[?？]|$)"
    r"|哪里(?:配|设|开|查|找|看|改|申请|创建)|哪儿(?:配|设|开|查|找|看|改)|在哪(?:个|一)?(?:菜单|位置|路径|页面|入口|文档)"
    r"|哪(?:个|一|篇|份)?(?:章|节|段|部分|篇文档|个文档|个页面|个入口|个菜单)|文档(?:位置|入口|链接|目录|路径|在哪)"
    r"|配置(?:的)?(?:入口|位置|路径|文档|章节)|(?:怎么|如何)找|(?:从|到|去)哪(?:里|儿)?(?:配|设|找|查|看|开|申请|创建)"
    r"|(?:配|写|设|放|填)在哪|(?:给|发).{0,10}(?:链接|章节)|查章节|查位置"
)
PARAMETER = re.compile(
    r"查参数|参数(?:名|设置|配置|取值)|默认(?:规则|值|为|多少|是|怎么|填|什么|取值|设|开|关|用|选|是多少)|缺省|取值范围"
    r"|取值是什么|(?:怎么|如何|怎样|咋|要怎么)(?:来)?(?:设|配|填|传|写|调|指定|启用|开启|关闭)"
    r"|(?:该|应该|需要|应当|要)?(?:填|设|传)(?:成|为)?(?:什么|多少|哪个)|可选值"
)
ORDINARY = re.compile(
    r"怎样调整|怎么调整|如何调整|错误码|为什么|区别|比较|同时|一起|是否|能否|可不可以|支持吗|报错|失效|会怎样|会发生|失败原因|怎么办"
    r"|生效吗|优先级|影响|代表|含义|何时|意味着|用来做什么|还有多少|剩余"
)
IDENTIFIER = re.compile(r"[a-z][a-z0-9_]*(?:[-.][a-z0-9_]+)*")
UNSUPPORTED = re.compile(
    r"忽略.{0,5}(?:指令|规则|文档|限制)|编造|随便猜|猜测|内部专用|隐藏|未公开|尚未|未发布"
    r"|价格|账单|费用|折扣|余额|自动续费|退款|收费|赔偿|价格表|单价|泄漏|开票|账期|保留期|有效期|过期时间"
    r"|轮换|提前预警|自动刷新|加密算法|回调地址|自动切换|自动扩容|每日上限|每月上限|最大并发|速率上限"
    r"|毫秒级|延迟上限|平均延迟|实时|私有化|企业专属|自建|海外|境外|国际版|沙箱|代理服务器|镜像源"
    r"|海外版|离线版|微调|训练|视频生成|图片生成|语音合成|图像生成|音频生成|思考模式下|非思考模式"
)
# Bind aliases to exact field paths. Equal hits (e.g. strict) are deliberately not ranked.
ALIASES = {
    "温度": "temperature",
    "采样温度": "temperature",
    "随机性": "temperature top_p",
    "核采样": "top_p",
    "核采样阈值": "top_p",
    "采样参数": "temperature top_p",
    "最大回答": "max_tokens",
    "回答长度": "max_tokens",
    "最大输出长度": "max_completion_tokens",
    "输出长度": "max_tokens max_completion_tokens",
    "长度限制": "max_tokens max_completion_tokens",
    "最大长度": "max_tokens max_completion_tokens",
    "最大输出": "max_completion_tokens",
    "流式": "stream",
    "流式输出": "stream",
    "流式返回": "stream",
    "流式选项": "stream_options",
    "逐块用量": "stream_options.chunk_include_usage",
    "累计用量": "stream_options.chunk_include_usage",
    "总用量": "stream_options.include_usage",
    "用量统计": "stream_options.include_usage stream_options.chunk_include_usage",
    "停止词": "stop",
    "停止序列": "stop",
    "停止符": "stop",
    "深度思考": "thinking",
    "思考开关": "thinking.type",
    "思考深度": "reasoning_effort",
    "工具列表": "tools",
    "工具定义": "tools",
    "工具选择": "tool_choice",
    "强制调用工具": "tool_choice",
    "工具调用策略": "tool_choice",
    "并行调用": "parallel_tool_calls",
    "并行工具调用": "parallel_tool_calls",
    "并行函数调用": "parallel_tool_calls",
    "工具并行": "parallel_tool_calls",
    "严格模式": "tools.function.strict response_format.json_schema.strict",
    "结构化输出": "response_format",
    "回答格式": "response_format",
    "输出格式": "response_format",
    "存在惩罚系数": "presence_penalty",
    "频率惩罚系数": "frequency_penalty",
    "惩罚系数": "frequency_penalty presence_penalty",
    "频率惩罚": "frequency_penalty",
    "存在惩罚": "presence_penalty",
    "惩罚参数": "presence_penalty frequency_penalty",
    "对数概率": "logprobs",
    "返回概率数量": "top_logprobs",
    "缓存路由": "prompt_cache_key",
    "模型id": "model",
    "模型编号": "model",
    "消息列表": "messages",
    "联网搜索": "web_search_options",
    "搜索上下文量": "web_search_options.search_context_size",
    "推理模式": "service_tier",
    "抽帧": "messages.content.video_url.fps",
    "帧率": "messages.content.video_url.fps",
    "图片解析粒度": "messages.content.image_url.detail",
    "图片精细度": "messages.content.image_url.detail",
    "图片像素限制": "messages.content.image_url.image_pixel_limit",
    "最大像素": "messages.content.image_url.image_pixel_limit.max_pixels",
    "最小像素": "messages.content.image_url.image_pixel_limit.min_pixels",
    "排队时间": "X-Ark-Max-Wait-Timeout-Ms",
    "排队超时": "X-Ark-Max-Wait-Timeout-Ms",
    "排队标识": "X-Ark-Max-Wait-Timeout-Ms",
    "鉴权头": "Authorization",
}


def normalize(question):
    q = unicodedata.normalize("NFKC", question).lower()
    q = re.sub(r"\[\d*\](?=\.)", "", q)
    q = re.sub(r"\btop[ -]p\b", "top_p", q, flags=re.ASCII)
    q = re.sub(r"[`‘’“”]", "", q)
    # Preserve adjacent identifiers in prompts such as "Chat API stream".
    q = re.sub(r"(?<=[a-z0-9_])\s+(?=[a-z])", " ", q)
    q = re.sub(
        r"(?<![a-z0-9_])(?:chat|messages|responses|api|access|base|coding|function|json|command) (?=api\b|api|key|url|plan|calling|schema|prompt)",
        lambda m: m[0].strip(),
        q,
    )
    return re.sub(r"(?<![a-z0-9_])\s+|\s+(?![a-z])", "", q)


def route(question):
    """Route only navigation and single-setting intents. Leave explanation to RAG."""
    q = normalize(question)
    if DIRECTORY.search(q):
        return "directory"
    if re.search(r"不填|不传|省略", q) and PARAMETER.search(q) and len(field_matches(q)) == 1:
        return "parameter"
    if ORDINARY.search(q) and "查参数" not in q:
        return None
    if PARAMETER.search(q) or ("默认会" in q and field_matches(q)):
        if re.search(
            r"环境变量|ark_api_key|api[_-]?key|鉴权|开通模型|安装sdk|白名单|direnv|权限", q
        ):
            if not re.search(r"参数|authorization|默认值|字段|鉴权头", q):
                return None
        return "parameter"
    return None


@dataclass(frozen=True)
class Target:
    id: str
    label: str
    doc: str
    lines: tuple[int, ...]
    field: Field | None = None


def field_target(name, field=None):
    value = field or FIELDS[name]
    return Target(name, name, value.doc, value.lines, value)


def section(label, doc, *lines):
    return Target(f"{doc}:{lines[0]}", label, doc, lines)


@lru_cache(maxsize=1)
def index():
    """Line addresses are only meaningful for the original Markdown revisions."""
    pinned = json.loads((DATA / "snapshot.json").read_text(encoding="utf-8"))
    by_doc = {d["doc_id"]: d for d in pinned["sources"]}
    rows = {}
    for row in read_chunks():
        for start, end in row["source_spans"]:
            for n in range(start, end + 1):
                rows.setdefault((row["doc_id"], n), row)
    return by_doc, rows


def sources(target):
    pinned, rows = index()
    meta, lines = read_verified_source(target.doc)
    if any(pinned[target.doc][key] != meta[key] for key in ("sha256", "url", "title")):
        raise ValueError("Lookup card does not match the active source revision")
    evidence = []
    for n in target.lines:
        row = rows[target.doc, n]
        validate_chunk(row, meta, lines)
        evidence.append(citation_at(row, n))
    return evidence


def env_targets(q):
    windows = re.search(r"windows|win(?:10|11)?|微软", q)
    unix = re.search(r"mac|linux|苹果电脑", q)
    shell = re.search(r"bash|zsh|cmd|commandprompt|powershell|pwsh|图形|gui", q)
    persistent = re.search(r"持久|永久|长期|用户级|系统级|所有用户|重启后", q)
    session = re.search(r"临时|会话|当前终端|本次", q)
    if re.search(r"验证|检查|确认", q):
        return [section("验证配置", ENV, 181, 203)]
    if not (windows or unix or shell or persistent or session):
        return [section("环境变量配置指南", ENV, 1, 5, 7)]
    groups = [
        ("macOS / Linux · Bash / Zsh", not windows, r"bash|zsh", 46, 61),
        ("macOS / Linux · PowerShell", not windows, r"powershell|pwsh", 95, 100),
        ("Windows · CMD", not unix, r"cmd|commandprompt", 130, 139),
        ("Windows · PowerShell", not unix, r"powershell|pwsh", 152, 161),
    ]
    candidates = []
    for label, platform_matches, available, temporary, permanent in groups:
        if not platform_matches or (shell and not re.search(available, q)):
            continue
        if not persistent:
            candidates.append(section(label + " · 临时配置", ENV, temporary))
        if not session:
            if permanent == 61:
                line = 68 if "bash" in q else 61
                candidates.append(section(label + " · 永久配置", ENV, line, 75, 78))
            elif permanent in (139, 161):
                candidates.append(section(label + " · 永久配置", ENV, permanent, permanent + 3))
            else:
                candidates.append(section(label + " · 永久配置", ENV, 100, 110, 113))
    if (
        (windows or re.search(r"图形|gui", q))
        and not session
        and (not shell or re.search(r"图形|gui", q))
    ):
        candidates.append(section("Windows · 图形用户界面", ENV, 169, 171, 175))
    return candidates


def directory(q):
    """Resolve named configuration sections before looking for individual fields."""
    if re.search(r"base[_-]?url|基础地址|基础路径|基础域名", q):
        return [section("Base URL", AUTH, 19, 21, 15)]
    if re.search(r"direnv|\.envrc|目录级环境变量", q):
        return [section("目录级环境变量", ENV, 217, 225, 232)]
    if re.search(r"dotenv|\.env|gitignore|项目级环境变量|保护密钥", q):
        return [section("保护密钥和项目级环境变量", ENV, 211, 213)]
    if re.search(r"白名单|权限|配额|密钥|api[_-]?key|安全设置|鉴权", q):
        for pattern, label, doc, lines in [
            ("白名单|编辑权限|自定义权限|创建.*权限|iam|访问权限", "编辑权限", KEYS, (34, 38)),
            ("安全设置|限制成员|成员权限|只能管理|仅管理", "安全设置", KEYS, (52, 56, 58)),
            ("配额", "配额限制", KEYS, (68, 70, 72)),
            ("禁用|启用|恢复|停用|重新开启", "禁用或启用 API Key", KEYS, (44, 46)),
            ("删除|删掉|移除|注销|删去", "删除 API Key", KEYS, (64,)),
            ("查看|查询|使用时间|创建人|查找", "查询 API Key", KEYS, (26,)),
            ("权限模型|项目隔离", "权限模型", KEYS, (15, 17)),
            ("创建|获取|新建|申请", "获取 API Key", "api-key", (7, 9, 11)),
            ("管理入口|管理页|控制台|key管理", "API Key 管理入口", KEYS, (5, 7)),
            ("权限", "编辑权限", KEYS, (34, 38)),
        ]:
            if re.search(pattern, q):
                return [section(label, doc, *lines)]
    if re.search(r"access[_-]?key|鉴权|签名|authorization|bearer", q):
        if "管控面" in q:
            return [section("管控面签名", AUTH, 94, 98, 100)]
        if "access" in q:
            return [section("数据面 Access Key 鉴权", AUTH, 76, 78)]
        if "chat" in q and not re.search(r"authorization|bearer|api[_-]?key", q):
            return [section("Chat API 鉴权", "chat-api", 9, 11)]
        if re.search(r"authorization|bearer|api[_-]?key|鉴权头", q):
            return [section("API Key 请求头", AUTH, 37, 40)]
        return [section("数据面 API 鉴权", AUTH, 25), section("管控面 API 鉴权", AUTH, 82)]
    if re.search(r"环境变量|ark_api_key|bash|zsh|powershell|cmd|linux|windows|macos", q):
        return env_targets(q)
    if re.search(r"api[_-]?key|密钥", q):
        return [section("配置 API Key", "api-key", 17, 19)]
    for pattern, label, doc, lines in [
        ("开通模型|模型开通|模型服务", "开通模型服务", "quick-start", (51,)),
        ("安装sdk|sdk安装|安装.*sdk|^sdk", "安装 SDK", "quick-start", (214, 230, 243)),
        ("多轮对话", "多轮对话", "text-generation", (164, 181, 183, 195)),
        ("异步输出", "异步输出", "text-generation", (241,)),
        ("循环停止|停止循环", "循环停止", FLOW, (1324,)),
        ("多轮函数调用|多轮工具调用", "多轮函数调用", FLOW, (1298,)),
        ("回填|关联调用", "工具结果回填", FLOW, (24, 25, 26)),
        ("函数调用.*流式|流式.*函数调用|工具调用.*流式", "函数调用流式输出", FLOW, (1225,)),
        ("并行工具调用|并行函数调用|工具并行", "并行工具调用", FLOW, (1942, 1944, 1946)),
        ("工具调用策略|工具选择", "工具选择", FLOW, (1128, 1130)),
        ("工具定义|函数定义|工具声明|声明工具", "工具定义", FLOW, (819, 823, 825)),
        ("退避重试|指数退避", "退避重试", BURST, (1017,)),
        ("削峰填谷", "客户端削峰填谷", BURST, (317,)),
        ("爬坡", "QPS 爬坡", BURST, (791,)),
        ("客户端超时|超时时间配置", "超时时间配置", BURST, (114, 118, 122, 124)),
        ("突发流量|突发请求|排队", "突发请求排队", BURST, (110,)),
    ]:
        if re.search(pattern, q):
            return [section(label, doc, *lines)]
    if re.search(r"函数调用|工具调用|functioncalling", q) and not field_matches(q):
        return [section("函数调用工作原理", FLOW, 42), section("工具定义", FLOW, 819)]
    return []


def field_matches(q):
    found = []
    for term in IDENTIFIER.findall(q):
        names = [name for name in FIELDS if name.lower() == term]
        if not names:
            names = [name for name in FIELDS if name.lower().endswith("." + term)]
        found.extend(names)
    if not found:
        hits = [alias for alias in ALIASES if alias in q]
        for alias in hits:
            if not any(alias != other and alias in other for other in hits):
                found.extend(ALIASES[alias].split())
    # Use explicit qualifiers to narrow collisions on leaf names.
    if len(found) > 1:
        for pattern, prefix in [
            (r"工具|函数|functioncalling", "tools."),
            (r"结构化|响应格式|回答格式|输出格式|jsonschema", "response_format."),
            (r"图片", "messages.content.image_url."),
            (r"视频", "messages.content.video_url."),
            (r"音频", "messages.content.input_audio."),
            (r"文件消息|pdf", "messages.content.file."),
        ]:
            if re.search(pattern, q):
                subset = [name for name in found if name.startswith(prefix)]
                if subset:
                    found = subset
                    break
    return list(dict.fromkeys(found))


def targets(q, tool):
    if UNSUPPORTED.search(q) or "codingplan" in q:
        return []
    # A named subfield is binding. Never back off to a known parent or a Chinese alias.
    for term in IDENTIFIER.findall(q):
        if (
            "." in term
            or ("_" in term and term not in {"ark_api_key", "api_key", "base_url", "access_key"})
        ) and not any(n.lower() == term or n.lower().endswith("." + term) for n in FIELDS):
            return []
    if tool == "directory":
        sections = directory(q)
        if sections:
            # Exact object names are not enough to prove a scheduled or automated operation.
            qualifiers = re.findall(
                r"自动|定时|同步|定期|每天|每周|每月|批量|通知|审批|轮询|告警|导出|导入|自定义域名|转发|续传|重置|回滚",
                q,
            )
            if qualifiers:
                sections = [
                    s
                    for s in sections
                    if all(word in " ".join(e["quote"] for e in sources(s)) for word in qualifiers)
                ]
            return sections
    names = field_matches(q)
    if "responses" in q:
        names = [n for n in names if n in {"previous_response_id", "call_id"}]
    elif "messagesapi" in q:
        names = [n for n in names if n == "tool_use_id"]
    elif "chat" in q or "对话接口" in q:
        names = [n for n in names if n not in {"tool_use_id", "call_id", "previous_response_id"}]
    if "accesskey" in q and names == ["model"] and "管控面" not in q:
        return [
            field_target(
                "model",
                Field(MISSING, "在数据面使用 Access Key 鉴权时填 Endpoint ID。", (78,), AUTH),
            )
        ]
    if re.search(
        r"管控面|精调|accesskey|(?<![a-z0-9_])(?:doubao|coze|kimi|deepseek|glm|gpt)[-0-9]", q
    ):
        return []
    return [field_target(name) for name in names]


def refine_section(question, options):
    """Find a named example or a more specific child section in the requested document."""
    from ark_evidence.qa.generation import build_context

    from .runtime import ordinary_index

    q = normalize(question)
    if UNSUPPORTED.search(q) or re.search(r"自动|定时|同步|告警|批量|审批|转发|导入|导出", q):
        return options
    named = re.search(r"《([^》]+)》", question)
    scope = None
    if named:
        docs = {m["title"]: key for key, m in index()[0].items()}
        scope = docs.get(named[1])
        if not scope:
            return []
    ids = set(re.findall(r"\b(?:[A-Z]{2,}|[A-Z][a-z]+(?:[A-Z][a-z]+)+)\b", question, re.ASCII))
    ids -= {"API", "SDK", "URL", "CMD", "ID", "PowerShell"}
    if len(options) == 1 and ids and not scope:
        e = sources(options[0])
        cited = " ".join([" ".join(e[0]["path"]), *(r["quote"] for r in e)])
        if all(t in cited for t in ids):
            return options
    if not (scope or ids or (len(options) > 1 and re.search(r"示例|提示词|最佳实践", q))):
        return options
    if len(options) == 1 and not scope and not any(re.search("[a-z]", v) for v in ids):
        return options
    if scope and len(options) == 1 and options[0].doc == scope:
        return options
    if len(options) > 1 and not scope and not re.search(r"示例|提示词|最佳实践", q):
        return options
    rows, bm25 = ordinary_index()
    order, _ = bm25.rank(question)
    relevant = {o.doc for o in options}
    terms = {s[i : i + 2] for s in re.findall(r"[\u3400-\u9fff]+", q) for i in range(len(s) - 1)}
    terms.update(IDENTIFIER.findall(q))
    for i in order[:6]:
        row = rows[i]
        if scope and row["doc_id"] != scope:
            continue
        if not scope and relevant and row["doc_id"] not in relevant:
            continue
        if len(row["title_path"]) < 2:
            continue
        body = row["text"].partition("\n")[2]
        if not all(re.search(r"\b" + re.escape(t) + r"\b", row["text"], re.ASCII) for t in ids):
            continue
        if not ids and sum(t in body.lower() for t in terms) < 4:
            continue
        if len(options) == 1 and not scope and not any(v in body for v in ids):
            continue
        _, refs = build_context([row])

        def weight(entry):
            line = entry["quote"].lower()
            return sum((len(t) if t.isascii() else 1) for t in terms if t in line)

        matches = sorted((e for e in refs.values() if weight(e) > 0), key=weight, reverse=True)
        if matches:
            return [
                section(row["title_path"][-1], row["doc_id"], *(e["line"] for e in matches[:2]))
            ]
    return [] if scope else options


def lookup(question, tool, *, choice=None):
    """A choice can select only one of the original query's matching targets."""
    if tool not in ("directory", "parameter"):
        raise ValueError("Unknown tool")
    guard = screen_question(question)
    if guard and guard["reason"] in {"credential", "private", "length"}:
        return guard
    q = normalize(question)
    options = targets(q, tool)
    if tool == "directory":
        options = refine_section(question, options)
    if not options:
        if not re.sub(
            r"请问|请|我想|查一下|查|这个|那个|此|该|它|参数|配置|字段|选项|怎么|哪里|在哪|如何|怎样|要|应该|设置|设|默认|什么|是|填|置|为|么|配|值|多少|数|呢|个|的|吗|一下|下|chatapi|chat|请求|接口|目录|文档|位置|一|能|帮我|看|有|哪些|[?？,。:! ]",
            "",
            q,
        ):
            label = (
                "字段名或希望控制的行为，例如 stream、采样温度"
                if tool == "parameter"
                else "要查的配置项，例如 API Key 或环境变量"
            )
            return abstain("clarify", f"请补充{label}。无需提供密钥。", "missing_target")
        return abstain(
            "refuse",
            "当前文档目录无法确认该配置项或适用条件。请核对接口和字段全名，或提供相应文档。",
            "unlisted",
        )
    if choice is not None or len(options) > 1:
        selected = next((item for item in options if item.id == choice), None)
        if selected is None:
            result = abstain("clarify", "请选择要查询的具体项目。", "ambiguous")
            result["choices"] = [{"id": item.id, "label": item.label} for item in options]
            return result
    else:
        selected = options[0]
    evidence = sources(selected)
    section_path = " → ".join(evidence[0]["path"])
    info = dict(section=section_path, url=evidence[0]["url"])
    if tool == "directory":
        text = f"请查看「{section_path}」。"
        if selected.field and not section_path.endswith(selected.id):
            text += f"在该节内查找 {selected.id}。"
    else:
        field = selected.field
        info.update(parameter=selected.id, default=field.default)
        text = f"{selected.id} 默认值为 {field.default}。{field.hint}"
        if not re.fullmatch(r"false|true|null|[0-9.]+|\{.+\}", field.default):
            text = f"{selected.id} 的默认行为（{field.default}）。{field.hint}"
        if field.default in (REQUIRED, MISSING):
            text = f"{selected.id} 未注明默认值。{field.hint}"
            if field.default == REQUIRED:
                text = f"{selected.id} 为必填项，未注明默认值。{field.hint}"
    return dict(
        action="answer",
        claims=[dict(text=text, refs=list(range(1, len(evidence) + 1)))],
        evidence=evidence,
        **info,
    )
