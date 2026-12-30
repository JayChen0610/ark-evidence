"use strict";

const byId = (name) => document.getElementById(name);
const output = byId("out");
const runtime = byId("runtime");
const question = byId("question");
const examples = [
  ["查目录", "macOS 用 Zsh，ARK_API_KEY 永久配置在哪一节？"],
  ["查参数", "Chat API 的 temperature 参数怎么设？"],
  ["缺参数", "这个参数怎么设？"],
  ["多个匹配", "strict 参数怎么设？"],
  ["普通问答", "限流指标 IPM 统计的是什么？"],
  ["文档未覆盖", "Chat API 的 frequency_penalty_decay 参数怎么设？"]
];
let continuation = "";
let topic = "";
let actor = crypto.randomUUID();
try {
  actor = localStorage.getItem("ark.local.actor") || actor;
  localStorage.setItem("ark.local.actor", actor);
} catch {}
let configuring = false;

function append(parent, tag, text = "", className = "") {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  parent.append(node);
  return node;
}

async function updateRuntime() {
  try {
    const response = await fetch("/health");
    const state = await response.json();
    byId("engine-state").textContent = state.loaded ? "模型已加载" : "首次提问时加载";
    byId("process").textContent = "Python · PID " + state.pid;
    byId("corpus").textContent = state.documents
      ? state.documents + " 篇文档 · " + state.chunks + " 个切片 · 混合检索"
      : "未找到文档";
    byId("snapshot").textContent = state.snapshot || "—";
    const stats = await (await fetch("/stats")).json();
    byId("summary").textContent = stats.questions ?
      "本机累计 · 工具成功 " + stats.success + "/" + stats.calls +
      "  ·  已降级 " + stats.fallbacks + " 次  ·  每次会话 " + stats.questions_per_session.toFixed(2) +
      " 问  ·  每位本机用户 " + stats.questions_per_user.toFixed(2) + " 问" : "";
  } catch {
    byId("engine-state").textContent = "服务未启动";
  }
}

function toggleRuntime(open) {
  runtime.setAttribute("aria-expanded", String(open));
  byId("runtime-details").hidden = !open;
  if (open) updateRuntime();
}

runtime.onclick = () => toggleRuntime(byId("runtime-details").hidden);
document.addEventListener("click", (event) => {
  if (!runtime.contains(event.target) && !byId("runtime-details").contains(event.target)) {
    toggleRuntime(false);
  }
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !byId("runtime-details").hidden) {
    toggleRuntime(false);
    runtime.focus();
  }
});

function setMode(preview) {
  configuring = preview;
  continuation = "";
  question.placeholder = "例如，Chat API 的 stream 参数怎么设？";
  byId("chat").setAttribute("aria-pressed", String(!preview));
  byId("config").setAttribute("aria-pressed", String(preview));
  byId("settings").hidden = !preview;
  byId("input").hidden = byId("examples").hidden = preview;
  byId("title").replaceChildren(preview ? "配置预览" : "方舟文档助手");
  append(byId("title"), "span", ".");
  byId("subtitle").textContent = preview
    ? "核对适用于当前终端的 ARK_API_KEY 命令。"
    : "查配置位置、参数默认值和用法，逐行核对官方原文。";
  byId("run-label").textContent = preview ? "预览" : "提问";
  byId("hint").textContent = preview
    ? "仅生成占位命令，不执行。"
    : "仅在本机处理，请勿填写密钥。";
  output.hidden = true;
  byId("busy").textContent = "";
}

function updateOptions() {
  const windows = byId("platform").value === "Windows";
  const shells = windows ? ["PowerShell", "CMD"] : ["Zsh", "Bash", "PowerShell"];
  const scopes = [new Option("当前会话", "session"), new Option("当前用户", "user")];
  if (windows) scopes.push(new Option("所有用户", "machine"));
  byId("shell").replaceChildren(...shells.map((shell) => new Option(shell, shell)));
  byId("scope").replaceChildren(...scopes);
}

function section(title) {
  const heading = append(output, "div", "", "section-heading");
  append(heading, "h3", title);
  return heading;
}

function showCitations(entries) {
  section("原文依据");
  entries.forEach((item, index) => {
    const heading = append(output, "div", "", "cite");
    append(heading, "span", "[" + (index + 1) + "]", "ref");
    const link = append(heading, "a", item.path.join(" › "));
    link.href = item.url;
    link.lang = "zh-CN";
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    append(output, "small", "L" + item.line + "  ·  " + (item.updated_at || "undated") + "  ·  " + item.chunk_id.slice(-12));
    const quote = append(output, "div", item.quote, "quote");
    quote.lang = "zh-CN";
    quote.title = item.chunk_id;
    quote.id = "line-" + (index + 1);
  });
}

function showResult(result, title) {
  const labels = {answer: "已回答", clarify: "请补充", refuse: "依据不足", preview: "仅预览", search:"普通检索"};
  output.replaceChildren();
  const meta = append(output, "div", "", "meta");
  append(meta, "strong", labels[result.action]);
  const duration = result.ms < 1 ? "<1 ms" : result.ms < 1000
    ? Math.round(result.ms) + " ms" : (result.ms / 1000).toFixed(2) + " s";
  const routes = {directory:"查目录", parameter:"查参数", qa:"混合检索",guard:"输入检查",bm25:"普通检索",preview:"配置预览"};
  append(meta, "span", (routes[result.route] || result.route) + "  ·  第 " + (result.turn || 1) + " 问  ·  " + duration);
  if (result.turn > 1 && topic) title = topic + "　·　" + title;
  continuation = result.session || "";
  topic = continuation ? title : "";
  if (continuation) {
    question.value = "";
    question.placeholder = "在这里补充条件，或选择下方匹配项";
  } else {
    question.placeholder = "例如，Chat API 的 stream 参数怎么设？";
    if (result.turn > 1) question.value = "";
  }
  append(output, "h2", result.reason === "credential" ? "请先移除敏感内容" : title);
  if (result.message) {
    append(output, "p", result.message).lang = "zh-CN";
    if (result.choices) {
      const choices = append(output, "div", "", "examples");
      result.choices.forEach((v, i) => {
        const button = append(choices, "button", (i+1) + "  " + v.label);
        button.onclick = () => {
          question.value = String(i+1);
          byId("form").requestSubmit();
        };
      });
    }
    if (result.evidence?.length) showCitations(result.evidence);
    if (continuation) {
      const more = append(output, "div", "", "examples");
      const fresh = append(more, "button", "另问一个问题");
      fresh.onclick = () => { setMode(false); question.focus(); };
    }
  } else {
    section(result.commands ? "配置说明" : "结论");
    for (const claim of result.claims) {
      const line = append(output, "p");
      line.lang = "zh-CN";
      claim.text.split("`").forEach((part, i) => {
        if (i % 2) append(line, "code", part);
        else line.append(part);
      });
      for (const ref of claim.refs) {
        const link = append(line, "a", " [" + ref + "]", "ref");
        link.href = "#line-" + ref;
      }
    }
    showCitations(result.evidence);
    if (result.commands) {
      const heading = section("命令");
      const commands = result.commands.join("\n");
      const copy = append(heading, "button", "复制", "copy");
      copy.onclick = async () => {
        try {
          await navigator.clipboard.writeText(commands);
          copy.textContent = "已复制";
        } catch {
          copy.textContent = "请选择命令复制";
        }
      };
      append(output, "pre", commands);
    }
    section("适用范围与来源");
    const sources = new Map(result.evidence.map(e => [e.path.join(" › "), e.url]));
    for (const [path, url] of sources) {
      const link = append(append(output, "div", "", "cite"), "a", path + " ↗");
      link.href = url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
    }
    const trace = append(output, "details");
    append(trace, "summary", result.trace ? "工具调用记录" : "检索记录");
    append(trace, "pre", result.trace ? JSON.stringify(result.trace, null, 2)
      : result.candidates.join("\n") + "\n生成次数 · " + result.attempts);
  }
  output.hidden = false;
  output.focus({preventScroll: true});
  if (output.getBoundingClientRect().top > window.innerHeight * 0.7) output.scrollIntoView();
}

async function submit(event) {
  event.preventDefault();
  const text = question.value.trim();
  if (!configuring && !text) {
    question.focus();
    byId("busy").textContent = "请输入问题或选择示例。";
    return;
  }
  const payload = configuring ? {
    tool: "preview", platform: byId("platform").value,
    shell: byId("shell").value, scope: byId("scope").value
  } : {question: text, session: continuation, user: actor};
  const title = configuring ? [payload.platform, payload.shell, byId("scope").selectedOptions[0].text].join(" / ") : text;
  output.hidden = true;
  const controls = document.querySelectorAll("main button, select, textarea");
  controls.forEach(control => control.disabled = true);
  const start = performance.now();
  const tick = () => {
    const elapsed = (performance.now() - start) / 1000;
    const status = configuring ? "核对配置指南" :
      elapsed > 8 ? "正在本机加载并核验原文" : "核对来源";
    byId("busy").textContent = status + " · " + elapsed.toFixed(1) + " s";
  };
  tick();
  const timer = setInterval(tick, 200);
  try {
    const response = await fetch("/ask", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload), signal: AbortSignal.timeout(30000)
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "本机服务暂时不可用。");
    byId("busy").textContent = "";
    if (result.reason === "credential") question.value = "";
    showResult(result, title);
  } catch (error) {
    byId("busy").textContent = error instanceof TypeError ? "请重新连接本地服务。" : error.message;
  } finally {
    clearInterval(timer);
    controls.forEach(control => control.disabled = false);
    updateRuntime();
  }
}

for (const [name, text] of examples) {
  const button = append(byId("examples"), "button", name);
  button.onclick = () => {
    continuation = "";
    question.value = text;
    question.focus();
    output.hidden = true;
    byId("busy").textContent = "";
    for (const other of byId("examples").querySelectorAll("button")) {
      other.setAttribute("aria-pressed", String(other === button));
    }
  };
}
question.oninput = () => {
  for (const option of byId("examples").querySelectorAll("button")) option.setAttribute("aria-pressed", "false");
};
question.onkeydown = event => {
  if ((event.metaKey || event.ctrlKey) && event.key === "Enter") byId("form").requestSubmit();
};
byId("chat").onclick = () => setMode(false);
byId("config").onclick = () => setMode(true);
byId("form").onsubmit = submit;
byId("platform").onchange = updateOptions;
updateOptions();
updateRuntime();
