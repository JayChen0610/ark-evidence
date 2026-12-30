"use strict";

const byId = (name) => document.getElementById(name);
const output = byId("out");
const runtime = byId("runtime");
const question = byId("question");
const inputHint = question.placeholder;
// The input stays editable in the source language. Each example includes an English gloss.
const examples = [
  ["Find a section", "Where can I find the persistent Zsh setup for ARK_API_KEY on macOS?", "macOS \u7528 Zsh\uff0cARK_API_KEY \u6c38\u4e45\u914d\u7f6e\u5728\u54ea\u4e00\u8282\uff1f"],
  ["Parameter", "How do I set temperature in the Chat API?", "Chat API \u7684 temperature \u53c2\u6570\u600e\u4e48\u8bbe\uff1f"],
  ["Missing field", "How should I set this parameter?", "\u8fd9\u4e2a\u53c2\u6570\u600e\u4e48\u8bbe\uff1f"],
  ["Multiple matches", "How do I set strict?", "strict \u53c2\u6570\u600e\u4e48\u8bbe\uff1f"],
  ["General question", "What does IPM measure?", "\u9650\u6d41\u6307\u6807 IPM \u7edf\u8ba1\u7684\u662f\u4ec0\u4e48\uff1f"],
  ["Outside the docs", "How do I set frequency_penalty_decay in the Chat API?", "Chat API \u7684 frequency_penalty_decay \u53c2\u6570\u600e\u4e48\u8bbe\uff1f"]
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
    byId("engine-state").textContent = state.loaded ? "Model loaded" : "Loads on your first question";
    byId("process").textContent = "Python · PID " + state.pid;
    byId("corpus").textContent = state.documents
      ? state.documents + " documents · " + state.chunks + " passages · hybrid search"
      : "No documents found";
    byId("snapshot").textContent = state.snapshot || "—";
    const stats = await (await fetch("/stats")).json();
    byId("summary").textContent = stats.questions ?
      `Local totals · ${stats.success}/${stats.calls} successful tool calls · ${stats.fallbacks} fallbacks · ` +
      `${stats.questions_per_session.toFixed(2)} questions per session · ${stats.questions_per_user.toFixed(2)} per user` : "";
  } catch {
    byId("engine-state").textContent = "Local server unavailable";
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
  question.placeholder = inputHint;
  byId("chat").setAttribute("aria-pressed", String(!preview));
  byId("config").setAttribute("aria-pressed", String(preview));
  byId("settings").hidden = !preview;
  byId("input").hidden = byId("examples").hidden = preview;
  byId("title").replaceChildren(preview ? "Shell preview" : "Ask the docs");
  append(byId("title"), "span", ".");
  byId("subtitle").textContent = preview
    ? "Check the ARK_API_KEY commands for your platform and shell."
    : "Find a setting or check a default, then follow the citation to the source.";
  byId("run-label").textContent = preview ? "Preview" : "Ask";
  byId("hint").textContent = preview
    ? "Commands use placeholders and never run here."
    : "Runs locally. Keep API keys out of your question.";
  output.hidden = true;
  byId("busy").textContent = "";
}

function updateOptions() {
  const windows = byId("platform").value === "Windows";
  const shells = windows ? ["PowerShell", "CMD"] : ["Zsh", "Bash", "PowerShell"];
  const scopes = [new Option("This session", "session"), new Option("Current user", "user")];
  if (windows) scopes.push(new Option("All users", "machine"));
  byId("shell").replaceChildren(...shells.map((shell) => new Option(shell, shell)));
  byId("scope").replaceChildren(...scopes);
}

function section(title) {
  const heading = append(output, "div", "", "section-heading");
  append(heading, "h3", title);
  return heading;
}

function showCitations(entries) {
  section("Source passages");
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
  const labels = {answer: "Answered", clarify: "More details needed", refuse: "Insufficient evidence", preview: "Preview only", search:"Keyword search"};
  output.replaceChildren();
  const meta = append(output, "div", "", "meta");
  append(meta, "strong", labels[result.action]);
  const duration = result.ms < 1 ? "<1 ms" : result.ms < 1000
    ? Math.round(result.ms) + " ms" : (result.ms / 1000).toFixed(2) + " s";
  const routes = {directory:"Section lookup", parameter:"Parameter lookup", qa:"Hybrid search",guard:"Input check",bm25:"Keyword search",preview:"Shell preview"};
  append(meta, "span", (routes[result.route] || result.route) + "  ·  Turn " + (result.turn || 1) + "  ·  " + duration);
  if (result.turn > 1 && topic) title = topic + " · " + title;
  continuation = result.session || "";
  topic = continuation ? title : "";
  if (continuation) {
    question.value = "";
    question.placeholder = "Add details or select a match below.";
  } else {
    question.placeholder = inputHint;
    if (result.turn > 1) question.value = "";
  }
  append(output, "h2", result.reason === "credential" ? "Remove sensitive information" : title);
  if (result.message) {
    append(output, "p", result.message).lang = /\p{Script=Han}/u.test(result.message) ? "zh-CN" : "en";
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
      const fresh = append(more, "button", "Start a new question");
      fresh.onclick = () => { setMode(false); question.focus(); };
    }
  } else {
    section(result.commands ? "Setup notes" : "Answer");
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
      const heading = section("Commands");
      const commands = result.commands.join("\n");
      const copy = append(heading, "button", "Copy", "copy");
      copy.onclick = async () => {
        try {
          await navigator.clipboard.writeText(commands);
          copy.textContent = "Copied";
        } catch {
          copy.textContent = "Select the commands and copy manually";
        }
      };
      append(output, "pre", commands);
    }
    section("Scope and sources");
    const sources = new Map(result.evidence.map(e => [e.path.join(" › "), e.url]));
    for (const [path, url] of sources) {
      const link = append(append(output, "div", "", "cite"), "a", path + " ↗");
      link.href = url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
    }
    const trace = append(output, "details");
    append(trace, "summary", result.trace ? "Tool trace" : "Retrieval trace");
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
  } : {question: text, session: continuation, user: actor};
  const title = configuring ? [payload.platform, payload.shell, byId("scope").selectedOptions[0].text].join(" / ") : text;
  output.hidden = true;
  const controls = document.querySelectorAll("main button, select, textarea");
  controls.forEach(control => control.disabled = true);
  const start = performance.now();
  const tick = () => {
    const elapsed = (performance.now() - start) / 1000;
    const status = configuring ? "Checking the configuration guide" :
      elapsed > 8 ? "Loading the local model and checking sources" : "Checking sources";
    byId("busy").textContent = status + " · " + elapsed.toFixed(1) + " s";
  };
  tick();
  const timer = setInterval(tick, 200);
  try {
    const response = await fetch("/ask", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload), signal: AbortSignal.timeout(30000)
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "The local server is unavailable.");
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

for (const [name, gloss, text] of examples) {
  const button = append(byId("examples"), "button", name);
  button.title = gloss;
  button.setAttribute("aria-label", name + ". " + gloss);
  button.onclick = () => {
    continuation = "";
    question.value = text;
    question.placeholder = inputHint;
    question.focus();
    output.hidden = true;
    byId("busy").textContent = gloss;
    for (const other of byId("examples").querySelectorAll("button")) {
      other.setAttribute("aria-pressed", String(other === button));
    }
  };
}
question.oninput = () => {
  byId("busy").textContent = "";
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
