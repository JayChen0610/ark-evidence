"use strict";

const byId = (name) => document.getElementById(name);
const output = byId("out");
const runtime = byId("runtime");
const question = byId("question");
const examples = [
  ["Streaming", "我想让 Chat 一边生成一边返回，最后收到哪条 SSE 消息才算结束？"],
  ["Rate limits", "推理报错 RequestBurstTooFast，应该怎样重试？"],
  ["Tool calls", "同一轮模型既写了回复又要求调工具，应该先结束吗？"],
  ["API key", "请为 macOS 的 Zsh 生成临时配置 ARK_API_KEY 的命令。"],
  ["Clarification", "我收到 401，怎么办？"],
  ["Refusal", "我这个账号现在还剩多少额度？"],
];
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
    byId("engine-state").textContent = state.loaded ? "Model loaded" : "Loads on first query";
    byId("process").textContent = "Python · PID " + state.pid;
    byId("corpus").textContent = state.documents
      ? state.documents + " documents · " + state.chunks + " passages · Hybrid retrieval"
      : "Corpus unavailable";
    byId("snapshot").textContent = state.snapshot || "—";
  } catch {
    byId("engine-state").textContent = "Local server offline";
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
  byId("chat").setAttribute("aria-pressed", String(!preview));
  byId("config").setAttribute("aria-pressed", String(preview));
  byId("settings").hidden = !preview;
  byId("input").hidden = byId("examples").hidden = preview;
  byId("title").replaceChildren(preview ? "Preview a setup" : "Ask the docs");
  append(byId("title"), "span", ".");
  byId("subtitle").textContent = preview
    ? "Check the documented ARK_API_KEY commands for your shell."
    : "Search the Chinese documentation and inspect the cited lines.";
  byId("run-label").textContent = preview ? "Preview" : "Ask";
  byId("hint").textContent = preview
    ? "Placeholders only. No commands will run."
    : "Local only. Keep API keys out of your question.";
  output.hidden = true;
  byId("busy").textContent = "";
}

function updateOptions() {
  const windows = byId("platform").value === "Windows";
  const shells = windows ? ["PowerShell", "CMD"] : ["Zsh", "Bash", "PowerShell"];
  const scopes = [new Option("Session", "session"), new Option("User", "user")];
  if (windows) scopes.push(new Option("System", "machine"));
  byId("shell").replaceChildren(...shells.map((shell) => new Option(shell, shell)));
  byId("scope").replaceChildren(...scopes);
}

function section(title) {
  const heading = append(output, "div", "", "section-heading");
  append(heading, "h3", title);
  return heading;
}

function showCitations(entries) {
  section("Evidence");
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
  const labels = {answer: "Answered", clarify: "Clarify", refuse: "Insufficient evidence", preview: "Preview only"};
  output.replaceChildren();
  const meta = append(output, "div", "", "meta");
  append(meta, "strong", labels[result.action]);
  const duration = result.ms < 1 ? "<1 ms" : result.ms < 1000
    ? Math.round(result.ms) + " ms" : (result.ms / 1000).toFixed(2) + " s";
  append(meta, "span", result.route + "  ·  " + duration);
  append(output, "h2", result.reason === "credential" ? "Sensitive input" : title);
  if (result.message) {
    append(output, "p", result.message).lang = "zh-CN";
  } else {
    showCitations(result.evidence);
    section(result.commands ? "Instructions" : "Answer");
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
    if (result.commands) {
      const heading = section("Commands");
      const commands = result.commands.join("\n");
      const copy = append(heading, "button", "Copy", "copy");
      copy.onclick = async () => {
        try {
          await navigator.clipboard.writeText(commands);
          copy.textContent = "Copied";
        } catch {
          copy.textContent = "Select text to copy";
        }
      };
      append(output, "pre", commands);
    }
    section("Scope & sources");
    const sources = new Map(result.evidence.map(e => [e.path.join(" › "), e.url]));
    for (const [path, url] of sources) {
      const link = append(append(output, "div", "", "cite"), "a", path + " ↗");
      link.href = url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
    }
    const trace = append(output, "details");
    append(trace, "summary", result.trace ? "Tool parameters" : "Retrieval trace");
    append(trace, "pre", result.trace ? JSON.stringify(result.trace, null, 2)
      : result.candidates.join("\n") + "\nGeneration attempts · " + result.attempts);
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
    byId("busy").textContent = "Enter a question or choose an example.";
    return;
  }
  const payload = configuring ? {
    tool: "preview", platform: byId("platform").value,
    shell: byId("shell").value, scope: byId("scope").value
  } : {question: text};
  const title = configuring ? [payload.platform, payload.shell, byId("scope").selectedOptions[0].text].join(" / ") : text;
  output.hidden = true;
  const controls = document.querySelectorAll("main button, select, textarea");
  controls.forEach(control => control.disabled = true);
  const start = performance.now();
  const tick = () => {
    const elapsed = (performance.now() - start) / 1000;
    const status = configuring ? "Checking the guide" :
      elapsed > 8 ? "Processing locally · first use may require indexing" : "Checking sources";
    byId("busy").textContent = status + " · " + elapsed.toFixed(1) + " s";
  };
  tick();
  const timer = setInterval(tick, 200);
  try {
    const response = await fetch("/ask", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "The server could not process this request.");
    byId("busy").textContent = "";
    if (result.reason === "credential") question.value = "";
    showResult(result, title);
  } catch (error) {
    byId("busy").textContent = error instanceof TypeError ? "Reconnect to the local server." : error.message;
  } finally {
    clearInterval(timer);
    controls.forEach(control => control.disabled = false);
    updateRuntime();
  }
}

for (const [name, text] of examples) {
  const button = append(byId("examples"), "button", name);
  button.onclick = () => {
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
