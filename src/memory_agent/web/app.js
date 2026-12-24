/* MemoryAgent 前端交互逻辑：原生 JS，无构建步骤、无外部依赖。 */
(() => {
  "use strict";

  const STORAGE_SESSION = "memory_agent_session_id";
  const STORAGE_USER = "memory_agent_user_id";

  const PERSONA_SECTIONS = [
    ["preferences", "偏好"],
    ["background", "背景与经历"],
    ["goals", "目标"],
    ["traits", "性格与沟通风格"],
    ["facts", "其他稳定事实"],
    ["notes", "备注"],
  ];

  const SEARCH_PLACEHOLDER = {
    recollection: "搜索历史阶段总结…",
    archive: "搜索完整对话原话…",
  };

  const SUGGESTIONS = [
    "你好，我叫小林，在上海做后端开发，以后回答尽量简洁、多用表格对比。",
    "我最近在学大模型后训练，目标是能独立完成一次 SFT 实验。",
    "你还记得我之前告诉过你什么吗？",
  ];

  const $ = (selector, root = document) => root.querySelector(selector);

  const state = {
    health: null,
    session: null,
    messages: [],
    sending: false,
    searchLayer: "recollection",
  };

  let messageSeq = 0;

  // ------------------------------------------------------------------ utils
  function icon(name, className = "") {
    return `<svg${className ? ` class="${className}"` : ""} viewBox="0 0 24 24" aria-hidden="true"><use href="#icon-${name}"></use></svg>`;
  }

  const HTML_ESCAPES = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
  function escapeHtml(value) {
    return String(value ?? "").replace(/[&<>"']/g, (ch) => HTML_ESCAPES[ch]);
  }

  function makeMessage(role, content, extra = {}) {
    messageSeq += 1;
    return {
      id: `m${messageSeq}_${Date.now()}`,
      role,
      content: content || "",
      trace: [],
      meta: null,
      pending: false,
      status: null,
      error: false,
      ...extra,
    };
  }

  function splitTableRow(row) {
    return row
      .replace(/^\|/, "")
      .replace(/\|$/, "")
      .split("|")
      .map((cell) => cell.trim());
  }

  function isTableSeparator(row) {
    return (
      row.length > 0 &&
      row.every((cell) => /^:?-{2,}:?$/.test(cell.replace(/\s+/g, "")))
    );
  }

  function buildTableHtml(tableLines) {
    const rows = tableLines.map(splitTableRow);
    let header = null;
    let body = rows;
    if (rows.length >= 2 && isTableSeparator(rows[1])) {
      header = rows[0];
      body = rows.slice(2);
    } else if (isTableSeparator(rows[0])) {
      body = rows.slice(1);
    }
    let html = '<div class="table-wrap"><table>';
    if (header) {
      html += `<thead><tr>${header.map((cell) => `<th>${cell}</th>`).join("")}</tr></thead>`;
    }
    html += `<tbody>${body
      .map((row) => `<tr>${row.map((cell) => `<td>${cell}</td>`).join("")}</tr>`)
      .join("")}</tbody></table></div>`;
    return html;
  }

  // 安全的轻量 Markdown 渲染：先转义，再处理代码块 / 行内代码 / 粗体 / 标题 / 列表 / 表格
  function renderMarkdown(text) {
    let source = String(text ?? "");
    const codeBlocks = [];
    source = source.replace(/```([\w+-]*)\n?([\s\S]*?)```/g, (_, lang, code) => {
      const index = codeBlocks.length;
      const cleanCode = code.replace(/\n$/, "");
      codeBlocks.push(
        `<pre class="code-block"${lang ? ` data-lang="${escapeHtml(lang)}"` : ""}><code>${escapeHtml(cleanCode)}</code></pre>`
      );
      return `\u0000B${index}\u0000`;
    });

    let escaped = escapeHtml(source);
    escaped = escaped.replace(/`([^`\n]+)`/g, "<code>$1</code>");
    escaped = escaped.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");

    const lines = escaped.split("\n");
    const blocks = [];
    let paragraph = [];
    let listType = null;
    let listItems = [];

    const flushParagraph = () => {
      if (paragraph.length) {
        blocks.push(`<p>${paragraph.join("<br>")}</p>`);
        paragraph = [];
      }
    };
    const flushList = () => {
      if (listType && listItems.length) {
        blocks.push(`<${listType}>${listItems.map((item) => `<li>${item}</li>`).join("")}</${listType}>`);
      }
      listType = null;
      listItems = [];
    };

    for (let index = 0; index < lines.length; index += 1) {
      const line = lines[index].replace(/\s+$/, "");
      const trimmedLine = line.trim();
      // Markdown 表格：连续以 | 开头且以 | 结尾的行
      if (trimmedLine.startsWith("|") && trimmedLine.endsWith("|") && trimmedLine.length > 2) {
        const tableLines = [];
        let cursor = index;
        while (cursor < lines.length) {
          const candidate = lines[cursor].trim();
          if (candidate.startsWith("|") && candidate.endsWith("|") && candidate.length > 2) {
            tableLines.push(candidate);
            cursor += 1;
          } else {
            break;
          }
        }
        if (tableLines.length >= 2) {
          flushParagraph();
          flushList();
          blocks.push(buildTableHtml(tableLines));
          index = cursor - 1;
          continue;
        }
      }
      const blockMatch = line.trim().match(/^\u0000B(\d+)\u0000$/);
      if (blockMatch) {
        flushParagraph();
        flushList();
        blocks.push(codeBlocks[Number(blockMatch[1])] || "");
        continue;
      }
      if (!line.trim()) {
        flushParagraph();
        flushList();
        continue;
      }
      const heading = line.match(/^#{1,4}\s+(.*)$/);
      if (heading) {
        flushParagraph();
        flushList();
        blocks.push(`<h4>${heading[1]}</h4>`);
        continue;
      }
      const ul = line.match(/^\s*[-*•]\s+(.*)$/);
      if (ul) {
        flushParagraph();
        if (listType !== "ul") {
          flushList();
          listType = "ul";
        }
        listItems.push(ul[1]);
        continue;
      }
      const ol = line.match(/^\s*\d+[.)]\s+(.*)$/);
      if (ol) {
        flushParagraph();
        if (listType !== "ol") {
          flushList();
          listType = "ol";
        }
        listItems.push(ol[1]);
        continue;
      }
      flushList();
      paragraph.push(line.trim());
    }
    flushParagraph();
    flushList();
    return blocks.join("").replace(/\u0000B(\d+)\u0000/g, (_, index) => codeBlocks[Number(index)] || "");
  }

  async function readError(resp) {
    const text = await resp.text().catch(() => "");
    try {
      const data = JSON.parse(text);
      if (typeof data.detail === "string") return data.detail;
      if (Array.isArray(data.detail) && data.detail.length) {
        return data.detail.map((item) => item.msg || JSON.stringify(item)).join("；");
      }
      if (typeof data.error === "string") return data.error;
      if (typeof data.message === "string") return data.message;
    } catch (_) {
      /* 非 JSON 响应 */
    }
    return text && text.length < 200 ? text : `请求失败（HTTP ${resp.status}）`;
  }

  async function api(path, options = {}) {
    const init = { method: options.method || "GET", headers: { ...(options.headers || {}) } };
    if (options.body !== undefined) {
      init.headers["Content-Type"] = "application/json";
      init.body = JSON.stringify(options.body);
    }
    let resp;
    try {
      resp = await fetch(path, init);
    } catch (_) {
      throw new Error("无法连接后端服务，请确认 memory-agent-web 已启动");
    }
    if (!resp.ok) throw new Error(await readError(resp));
    if (resp.status === 204) return null;
    return resp.json();
  }

  function showToast(message, type = "info") {
    const container = $("#toast-container");
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    toast.innerHTML = `${icon(type === "error" ? "alert" : "check")}<span></span>`;
    toast.querySelector("span").textContent = message;
    container.appendChild(toast);
    window.setTimeout(() => {
      toast.classList.add("out");
      window.setTimeout(() => toast.remove(), 280);
    }, 3400);
  }

  function scrollToBottom() {
    const el = $("#chat-scroll");
    if (el) el.scrollTop = el.scrollHeight;
  }

  // 仅当用户原本就在底部附近时才跟随滚动，避免向上翻看历史时被流式内容强行拉回底部
  function isNearBottom(el, threshold = 120) {
    return el.scrollHeight - el.scrollTop - el.clientHeight <= threshold;
  }

  // ------------------------------------------------------------- health/boot
  async function loadHealth() {
    try {
      const data = await api("/api/health");
      state.health = data;
      const modelText = `${data.provider || "opencode"} · ${data.llm_model || "模型"}`;
      const welcomeModel = $("#welcome-model");
      welcomeModel.innerHTML = `<span class="live-dot"></span><span></span>`;
      welcomeModel.querySelector("span:last-child").textContent = `${modelText} · ${data.embedding_model || "embedding"}`;
      const pill = $("#model-pill");
      pill.innerHTML = `<span class="live-dot"></span><span></span>`;
      pill.querySelector("span:last-child").textContent = modelText;
    } catch (_) {
      $("#welcome-model").innerHTML = `<span class="live-dot" style="background:#c0554a;box-shadow:none"></span><span>后端未连接</span>`;
    }
  }

  function showWelcome() {
    $("#workspace-view").hidden = true;
    $("#welcome-view").hidden = false;
    window.setTimeout(() => {
      const input = $("#user-id-input");
      if (input && window.innerWidth > 720) input.focus();
    }, 60);
  }

  async function restoreSession(sessionId) {
    try {
      const payload = await api(`/api/sessions/${encodeURIComponent(sessionId)}`);
      enterWorkspace(payload, { restoreMessages: true });
    } catch (_) {
      localStorage.removeItem(STORAGE_SESSION);
      showWelcome();
    }
  }

  function enterWorkspace(payload, { restoreMessages = false } = {}) {
    state.session = { ...payload };
    state.sending = false;
    if (restoreMessages) {
      state.messages = (payload.messages || []).map((msg) => makeMessage(msg.role, msg.content));
    } else {
      state.messages = [];
    }
    localStorage.setItem(STORAGE_USER, payload.user_id);
    localStorage.setItem(STORAGE_SESSION, payload.session_id);
    closeSidebar();
    $("#welcome-view").hidden = true;
    $("#workspace-view").hidden = false;
    renderAll();
    updateComposer();
    scrollToBottom();
    if (window.innerWidth > 960) {
      window.setTimeout(() => $("#composer-input").focus(), 80);
    }
  }

  async function startSession(userId) {
    const uid = String(userId || "").trim();
    const errorEl = $("#welcome-error");
    errorEl.hidden = true;
    if (!uid) {
      errorEl.textContent = "请先输入用户 ID，例如 alice";
      errorEl.hidden = false;
      $("#user-id-input").focus();
      return;
    }
    const btn = $("#start-btn");
    const original = btn.innerHTML;
    btn.disabled = true;
    btn.textContent = "正在连接…";
    try {
      const payload = await api("/api/sessions", { method: "POST", body: { user_id: uid } });
      enterWorkspace(payload);
      showToast("会话已开始，试试先介绍一下自己", "success");
    } catch (err) {
      errorEl.textContent = err.message || "启动会话失败";
      errorEl.hidden = false;
    } finally {
      btn.disabled = false;
      btn.innerHTML = original;
    }
  }

  async function newSession() {
    if (!state.session || state.sending) return;
    const userId = state.session.user_id;
    try {
      if (!$("#workspace-view").hidden) showToast("正在开始新会话，旧会话将自动收尾…");
      const payload = await api("/api/sessions", { method: "POST", body: { user_id: userId } });
      $("#search-input").value = "";
      $("#search-results").innerHTML = `<p class="search-placeholder">输入关键词，检索 Milvus 中的历史记忆</p>`;
      enterWorkspace(payload);
      showToast("已开启新会话", "success");
    } catch (err) {
      showToast(err.message || "新建会话失败", "error");
    }
  }

  // --------------------------------------------------------------- rendering
  function renderAll() {
    if (!state.session) return;
    renderHeader();
    renderSidebar();
    renderMessages();
    updateActionButtons();
  }

  function renderHeader() {
    const s = state.session;
    if (!s) return;
    $("#sidebar-user").textContent = s.user_id;
    $("#user-avatar").textContent = (s.user_id.trim().charAt(0) || "U").toUpperCase();
    $("#sidebar-session").textContent = `会话 ${s.session_id.slice(0, 8)}…`;
    $("#header-subtitle").textContent = `user_id: ${s.user_id} · 会话 ${s.session_id.slice(0, 8)}`;
  }

  function renderSidebar(prevPersonaJson = null) {
    const s = state.session;
    if (!s) return;
    const ended = Boolean(s.ended);
    const status = $("#session-status");
    status.className = `status-pill ${ended ? "ended" : "running"}`;
    status.innerHTML = `<span class="status-dot"></span>${ended ? "已结束" : "进行中"}`;

    const turns = Number(s.turn_count) || 0;
    const windowSize = Math.max(1, Number(s.window_size) || 5);
    const progress = Math.min(Math.max(0, Number(s.window_progress) || 0), windowSize);
    $("#stat-turns").textContent = String(turns);
    $("#stat-progress").textContent = String(progress);
    $("#stat-window").textContent = String(windowSize);
    $("#window-bar").style.width = `${Math.round((progress / windowSize) * 100)}%`;
    const progressWrap = $("#window-progress");
    progressWrap.setAttribute("aria-valuemax", String(windowSize));
    progressWrap.setAttribute("aria-valuenow", String(progress));

    let caption;
    if (ended) caption = `会话已结束 · 共 ${turns} 轮`;
    else if (progress === 0 && turns > 0) caption = "已生成回溯总结 · 下一轮起新窗口";
    else caption = `再聊 ${windowSize - progress} 轮将生成回溯总结`;
    $("#window-caption").textContent = caption;

    renderPersona(prevPersonaJson);
    updateActionButtons();

    const searchDisabled = ended || state.sending;
    $("#search-input").disabled = ended;
    const searchBtn = $("#search-btn");
    searchBtn.disabled = searchDisabled || searchBtn.dataset.loading === "1";
    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.disabled = ended;
    });
  }

  function updateActionButtons() {
    if (!state.session) return;
    const ended = Boolean(state.session.ended);
    $("#end-session-btn").disabled = ended || state.sending;
    $("#new-session-btn").disabled = state.sending;
    $("#new-session-top-btn").disabled = state.sending;
  }

  function buildEmptyHero() {
    const wrap = document.createElement("div");
    wrap.className = "empty-hero";
    wrap.innerHTML = `
      <div class="empty-greeting">
        <div class="msg-avatar"><svg viewBox="0 0 40 40" aria-hidden="true"><use href="#icon-logo"></use></svg></div>
        <div class="bubble assistant-bubble markdown">
          <div class="empty-greeting-title">${icon("spark")}你好，我是 MemoryAgent</div>
          <p>我会在三层记忆里记住你：对话自动归档，每满 5 轮生成回溯总结，你的人物画像每一轮都注入上下文。</p>
          <p>试着先做个自我介绍，或者问问我记得什么。</p>
        </div>
      </div>
      <div class="suggestions"></div>`;
    const suggestions = wrap.querySelector(".suggestions");
    for (const text of SUGGESTIONS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "suggestion-chip";
      btn.innerHTML = `${icon("spark")}<span></span>`;
      btn.querySelector("span").textContent = text;
      btn.addEventListener("click", () => sendMessage(text));
      suggestions.appendChild(btn);
    }
    return wrap;
  }

  function buildTraceEl(trace) {
    const wrap = document.createElement("div");
    wrap.className = "memory-trace";
    for (const step of trace) {
      const chip = document.createElement("div");
      chip.className = `trace-chip layer-${step.layer || "core"}${step.state === "error" ? " error" : ""}`;
      if (step.detail) chip.title = step.detail;
      const dot = document.createElement("span");
      dot.className = "trace-dot";
      const label = document.createElement("span");
      label.className = "trace-label";
      label.textContent = step.label || step.name || "记忆工具";
      chip.append(dot, label);
      if (step.summary) {
        const summary = document.createElement("span");
        summary.className = "trace-summary";
        summary.textContent = step.summary;
        chip.appendChild(summary);
      }
      if (step.state === "running") {
        const spinner = document.createElement("span");
        spinner.className = "trace-spinner";
        chip.appendChild(spinner);
      } else if (step.state === "done") {
        const holder = document.createElement("span");
        holder.style.display = "inline-flex";
        holder.innerHTML = icon("check", "trace-check");
        chip.appendChild(holder.firstChild);
      }
      wrap.appendChild(chip);
    }
    return wrap;
  }

  function buildMetaEl(meta) {
    const wrap = document.createElement("div");
    wrap.className = "msg-meta";
    const parts = [];
    if (meta.turnIndex) parts.push(`第 ${meta.turnIndex} 轮`);
    if (meta.turnIndex) {
      if (meta.memoryPending) parts.push("记忆归档中…");
      else if (meta.memoryError) parts.push("记忆归档失败");
      else parts.push("已归档");
    }
    if (!meta.memoryPending && !meta.hideWindowProgress && typeof meta.windowProgress === "number") {
      parts.push(`回溯窗口 ${meta.windowProgress}/${meta.windowSize}`);
    }
    for (const text of parts) {
      const span = document.createElement("span");
      span.textContent = text;
      wrap.appendChild(span);
    }
    if (meta.recollectionCreated) {
      const pill = document.createElement("span");
      pill.className = "meta-pill accent";
      pill.textContent = "已生成回溯总结";
      wrap.appendChild(pill);
    }
    if (meta.memoryError) {
      const pill = document.createElement("span");
      pill.className = "meta-pill error";
      pill.textContent = "后台录入失败";
      pill.title = String(meta.memoryError);
      wrap.appendChild(pill);
    }
    if (meta.personaChanged) {
      const pill = document.createElement("span");
      pill.className = "meta-pill core";
      pill.textContent = "人物画像已更新";
      wrap.appendChild(pill);
    }
    return wrap;
  }

  function buildMessageEl(msg) {
    if (msg.role === "user") {
      const row = document.createElement("div");
      row.className = "msg-row user";
      row.dataset.msgId = msg.id;
      const bubble = document.createElement("div");
      bubble.className = "bubble user-bubble";
      bubble.textContent = msg.content;
      row.appendChild(bubble);
      return row;
    }
    if (msg.role === "system") {
      const row = document.createElement("div");
      row.className = "system-notice";
      row.dataset.msgId = msg.id;
      row.innerHTML = `${icon("check")}<span></span>`;
      row.querySelector("span").textContent = msg.content;
      return row;
    }
    const row = document.createElement("div");
    row.className = "msg-row assistant";
    row.dataset.msgId = msg.id;
    const avatar = document.createElement("div");
    avatar.className = "msg-avatar";
    avatar.innerHTML = `<svg viewBox="0 0 40 40" aria-hidden="true"><use href="#icon-logo"></use></svg>`;
    const body = document.createElement("div");
    body.className = "assistant-body";
    const bubble = document.createElement("div");
    bubble.className = `bubble assistant-bubble${msg.error ? " error-bubble" : ""}`;

    if (msg.trace && msg.trace.length) {
      bubble.appendChild(buildTraceEl(msg.trace));
    }
    if (msg.content) {
      if (msg.error) {
        const text = document.createElement("div");
        text.style.whiteSpace = "pre-wrap";
        text.textContent = msg.content;
        bubble.appendChild(text);
      } else {
        const markdown = document.createElement("div");
        markdown.className = "markdown";
        markdown.innerHTML = renderMarkdown(msg.content);
        bubble.appendChild(markdown);
      }
    }
    if (msg.pending) {
      if (!msg.content) {
        const thinking = document.createElement("div");
        thinking.className = "thinking-line";
        const dots = document.createElement("span");
        dots.className = "thinking-dots";
        dots.innerHTML = "<span></span><span></span><span></span>";
        thinking.appendChild(dots);
        const label = document.createElement("span");
        label.textContent = msg.status || "正在思考…";
        thinking.appendChild(label);
        bubble.appendChild(thinking);
      } else {
        const cursor = document.createElement("span");
        cursor.className = "stream-cursor";
        bubble.appendChild(cursor);
      }
    }
    body.appendChild(bubble);
    if (msg.meta) body.appendChild(buildMetaEl(msg.meta));
    row.append(avatar, body);
    return row;
  }

  function renderMessages() {
    const container = $("#messages");
    container.innerHTML = "";
    const s = state.session;
    if (!state.messages.length && s && !s.ended) {
      container.appendChild(buildEmptyHero());
    }
    for (const msg of state.messages) {
      container.appendChild(buildMessageEl(msg));
    }
    scrollToBottom();
  }

  function updateMessageEl(msg, scroll = true) {
    const old = document.querySelector(`[data-msg-id="${msg.id}"]`);
    if (!old) {
      renderMessages();
      return;
    }
    const fresh = buildMessageEl(msg);
    // 已存在消息的更新不重播入场动画，避免流式/状态更新时闪烁
    fresh.style.animation = "none";
    old.replaceWith(fresh);
    if (scroll) scrollToBottom();
  }

  // 流式增量渲染：原地更新 markdown 与光标，不重建整条消息（避免入场动画重播与 DOM 抖动）
  function updateStreamingMessage(msg) {
    const row = document.querySelector(`[data-msg-id="${msg.id}"]`);
    if (!row) {
      updateMessageEl(msg);
      return;
    }
    const bubble = row.querySelector(".assistant-bubble");
    if (!bubble) {
      updateMessageEl(msg);
      return;
    }
    const scroller = $("#chat-scroll");
    const followBottom = !scroller || isNearBottom(scroller);
    bubble.querySelector(".thinking-line")?.remove();
    let markdown = bubble.querySelector(".markdown");
    if (!markdown) {
      markdown = document.createElement("div");
      markdown.className = "markdown";
      bubble.appendChild(markdown);
    }
    markdown.innerHTML = renderMarkdown(msg.content || "");
    if (!bubble.querySelector(".stream-cursor")) {
      const cursor = document.createElement("span");
      cursor.className = "stream-cursor";
      bubble.appendChild(cursor);
    }
    if (followBottom) scrollToBottom();
  }

  // 流式 delta 合批：同一帧内到达的多个增量只重渲染一次，降低高频 DOM 重建开销
  const pendingStreamMsgs = new Set();
  let streamRafId = 0;

  function flushStreamingMessages() {
    streamRafId = 0;
    const batch = Array.from(pendingStreamMsgs);
    pendingStreamMsgs.clear();
    for (const target of batch) {
      if (target && target.pending) updateStreamingMessage(target);
    }
  }

  function scheduleStreamingRender(msg) {
    pendingStreamMsgs.add(msg);
    if (streamRafId) return;
    streamRafId = window.requestAnimationFrame(flushStreamingMessages);
  }

  function renderPersona(prevPersonaJson = null) {
    const container = $("#persona-content");
    if (!container || !state.session) return;
    const persona = state.session.persona || {};
    container.innerHTML = "";
    const summary = String(persona.summary || "").trim();
    const hasItems = PERSONA_SECTIONS.some(
      ([key]) => Array.isArray(persona[key]) && persona[key].length > 0
    );
    if (!summary && !hasItems) {
      const empty = document.createElement("div");
      empty.className = "persona-empty";
      empty.textContent = "暂无人物画像。多聊几句，助手会自动记住你的偏好、背景与目标。";
      container.appendChild(empty);
    } else {
      if (summary) {
        const el = document.createElement("div");
        el.className = "persona-summary";
        el.textContent = summary;
        container.appendChild(el);
      }
      for (const [key, label] of PERSONA_SECTIONS) {
        const items = Array.isArray(persona[key]) ? persona[key] : [];
        if (!items.length) continue;
        const section = document.createElement("div");
        section.className = "persona-section";
        const labelEl = document.createElement("div");
        labelEl.className = "persona-section-label";
        labelEl.textContent = label;
        const list = document.createElement("ul");
        list.className = "persona-items";
        for (const item of items) {
          const li = document.createElement("li");
          li.textContent = String(item);
          list.appendChild(li);
        }
        section.append(labelEl, list);
        container.appendChild(section);
      }
    }
    const currentJson = JSON.stringify(persona);
    if (prevPersonaJson !== null && prevPersonaJson !== currentJson) {
      container.classList.remove("flash");
      void container.offsetWidth;
      container.classList.add("flash");
    }
  }

  function updateComposer() {
    const s = state.session;
    if (!s) return;
    const input = $("#composer-input");
    const box = $("#composer-box");
    const sendBtn = $("#send-btn");
    const endedBar = $("#ended-bar");
    const ended = Boolean(s.ended);
    const disabled = ended || state.sending;

    input.disabled = disabled;
    box.classList.toggle("disabled", disabled);
    box.hidden = ended;
    endedBar.hidden = !ended;
    sendBtn.disabled = disabled || !input.value.trim();
    if (!disabled) {
      input.placeholder = "和 MemoryAgent 聊聊…（Enter 发送，Shift + Enter 换行）";
    } else if (!ended) {
      input.placeholder = "正在思考，请稍候…";
    }
  }

  function autoResizeComposer() {
    const input = $("#composer-input");
    if (!input) return;
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 160)}px`;
  }

  // -------------------------------------------------------------- SSE 流式对话
  async function consumeSse(resp, onEvent) {
    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    const dispatchBlock = (block) => {
      let eventName = "message";
      const dataLines = [];
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) eventName = line.slice(6).trim();
        else if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
      }
      if (!dataLines.length) return;
      const raw = dataLines.join("\n");
      let data;
      try {
        data = JSON.parse(raw);
      } catch (_) {
        data = { raw };
      }
      onEvent(eventName, data);
    };
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      buffer = buffer.replace(/\r\n/g, "\n");
      let index;
      while ((index = buffer.indexOf("\n\n")) !== -1) {
        const block = buffer.slice(0, index).trim();
        buffer = buffer.slice(index + 2);
        if (block) dispatchBlock(block);
      }
    }
    buffer += decoder.decode().replace(/\r\n/g, "\n");
    if (buffer.trim()) dispatchBlock(buffer.trim());
  }

  function handleStreamEvent(eventName, data, msg) {
    if (!data || typeof data !== "object") return;
    switch (eventName) {
      case "status":
        msg.status = data.message || "正在思考…";
        updateMessageEl(msg);
        break;
      case "tool_start":
        msg.trace.push({
          name: data.name,
          label: data.label,
          layer: data.layer || "core",
          detail: data.detail || "",
          summary: "",
          state: "running",
        });
        msg.status = `${data.label || "调用记忆工具"}…`;
        updateMessageEl(msg);
        break;
      case "tool_end": {
        const reversed = [...msg.trace].reverse();
        const step =
          reversed.find((item) => item.name === data.name && item.state === "running") ||
          reversed.find((item) => item.name === data.name);
        if (step) {
          step.state = data.ok ? "done" : "error";
          step.summary = data.summary || (data.ok ? "已完成" : "失败");
          step.layer = data.layer || step.layer;
          if (data.detail && !step.detail) step.detail = data.detail;
        }
        msg.status = "正在整理回答…";
        updateMessageEl(msg);
        break;
      }
      case "delta":
        if (data.content) {
          const isFirstChunk = !(msg.content || "");
          msg.content = (msg.content || "") + data.content;
          msg.status = null;
          // 首字立即渲染以保证首字出现时间；后续增量在下一帧合批渲染
          if (isFirstChunk) updateStreamingMessage(msg);
          else scheduleStreamingRender(msg);
        }
        break;
      case "final":
        pendingStreamMsgs.delete(msg);
        msg.content = data.content || msg.content || "";
        msg.pending = false;
        msg.status = null;
        updateMessageEl(msg);
        break;
      case "done": {
        const prevPersonaJson = JSON.stringify(state.session ? state.session.persona : {});
        if (state.session) {
          state.session = {
            ...state.session,
            persona: data.persona || state.session.persona,
            persona_markdown: data.persona_markdown || state.session.persona_markdown,
            turn_count: data.turn_count,
            window_progress: data.window_progress,
            window_size: data.window_size,
            memory_pending: Number(data.memory_pending) || 0,
            memory_error: data.memory_error || null,
            core_version: data.core_version ?? state.session.core_version,
          };
        }
        const personaChanged = JSON.stringify(state.session.persona) !== prevPersonaJson;
        msg.meta = {
          turnIndex: data.turn_index,
          memoryPending: Number(data.memory_pending) > 0,
          memoryError: data.memory_error || null,
          recollectionCreated: Boolean(data.recollection_created),
          windowProgress: Number(data.window_progress) || 0,
          windowSize: Number(data.window_size) || 5,
          personaChanged,
        };
        renderSidebar(prevPersonaJson);
        updateMessageEl(msg);
        if (data.recollection_created) showToast("已生成一条回溯记忆，写入 Milvus", "success");
        break;
      }
      case "error":
        throw new Error(data.message || "对话处理失败");
      default:
        break;
    }
  }

  async function refreshSessionSnapshot() {
    if (!state.session) return;
    try {
      const payload = await api(`/api/sessions/${encodeURIComponent(state.session.session_id)}`);
      if (!state.session || state.session.session_id !== payload.session_id) return;
      state.session = { ...state.session, ...payload };
      renderSidebar();
      updateActionButtons();
    } catch (_) {
      /* 会话可能已结束，忽略 */
    }
  }

  // 记忆录入在后台进行：回复先返回并解锁输入，前端轮询快照直到本会话后台队列清空
  async function waitForMemoryIngestion(sessionId, assistantMsg, turnIndex) {
    for (let attempt = 0; attempt < 45; attempt += 1) {
      await new Promise((resolve) => setTimeout(resolve, attempt === 0 ? 500 : 1200));
      if (!state.session || state.session.session_id !== sessionId || state.session.ended) return;
      let payload;
      try {
        payload = await api(`/api/sessions/${encodeURIComponent(sessionId)}`);
      } catch (_) {
        return;
      }
      if (!state.session || state.session.session_id !== sessionId || state.session.ended) return;
      state.session = { ...state.session, ...payload };
      renderSidebar();
      updateActionButtons();
      if (Number(payload.memory_pending) === 0) {
        if (assistantMsg && assistantMsg.meta && assistantMsg.meta.turnIndex === turnIndex) {
          assistantMsg.meta.memoryPending = false;
          assistantMsg.meta.memoryError = payload.memory_error || null;
          // 仅最新一轮展示最终回溯窗口进度；更早的待完成消息避免显示之后轮次的进度
          if (Number(payload.turn_count) === turnIndex) {
            assistantMsg.meta.windowProgress = Number(payload.window_progress) || 0;
            assistantMsg.meta.windowSize = Number(payload.window_size) || 5;
          } else {
            assistantMsg.meta.hideWindowProgress = true;
          }
          updateMessageEl(assistantMsg, false);
        }
        return;
      }
    }
  }

  async function sendMessage(rawText) {
    const input = $("#composer-input");
    const text = String(rawText ?? input.value).trim();
    if (!text || state.sending || !state.session || state.session.ended) return;
    const sessionId = state.session.session_id;
    const userMsg = makeMessage("user", text);
    const assistantMsg = makeMessage("assistant", "", { pending: true, status: "正在连接…" });
    state.messages.push(userMsg, assistantMsg);
    state.sending = true;
    input.value = "";
    autoResizeComposer();
    updateComposer();
    updateActionButtons();
    renderSidebar();
    renderMessages();

    try {
      let resp;
      try {
        resp = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/chat/stream`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ message: text }),
        });
      } catch (_) {
        throw new Error("无法连接后端服务，请确认服务仍在运行");
      }
      if (!resp.ok) throw new Error(await readError(resp));
      if (!resp.body) throw new Error("当前浏览器不支持流式响应");
      await consumeSse(resp, (eventName, data) => handleStreamEvent(eventName, data, assistantMsg));
      if (assistantMsg.pending) {
        assistantMsg.pending = false;
        assistantMsg.status = null;
        if (!assistantMsg.content) {
          assistantMsg.error = true;
          assistantMsg.content = "连接中断，未收到完整回复。请重试。";
        } else {
          assistantMsg.error = true;
          assistantMsg.content += "\n\n（连接中断，回复可能不完整）";
        }
        updateMessageEl(assistantMsg);
      }
    } catch (err) {
      assistantMsg.pending = false;
      assistantMsg.status = null;
      assistantMsg.error = true;
      assistantMsg.content = `请求失败：${err && err.message ? err.message : "未知错误"}`;
      updateMessageEl(assistantMsg);
      showToast("对话请求失败", "error");
    } finally {
      state.sending = false;
      updateComposer();
      updateActionButtons();
      renderSidebar();
      if (!assistantMsg.meta) {
        await refreshSessionSnapshot();
      } else if (assistantMsg.meta.memoryPending) {
        void waitForMemoryIngestion(sessionId, assistantMsg, assistantMsg.meta.turnIndex);
      }
      if (!assistantMsg.pending && window.innerWidth > 960 && state.session && !state.session.ended) {
        $("#composer-input").focus();
      }
    }
  }

  // -------------------------------------------------------------- 结束/检索
  async function endSession() {
    if (!state.session || state.session.ended || state.sending) return;
    const confirmed = window.confirm(
      "结束当前会话？\n\n人物画像将回写到 PostgreSQL，剩余对话会做收尾总结，Redis 工作区随后清理。"
    );
    if (!confirmed) return;
    const sessionId = state.session.session_id;
    $("#end-session-btn").disabled = true;
    try {
      const result = await api(`/api/sessions/${encodeURIComponent(sessionId)}/end`, { method: "POST" });
      state.session.ended = true;
      localStorage.removeItem(STORAGE_SESSION);
      renderSidebar();
      updateComposer();
      updateActionButtons();
      const parts = [`会话已结束：共 ${result.turns} 轮`];
      parts.push(
        result.persona_flushed
          ? `核心记忆已回写 PostgreSQL（version ${result.core_version ?? "?"}）`
          : "核心记忆无变更，未回写 PostgreSQL"
      );
      parts.push(result.final_recollection_id ? "已生成收尾回溯记忆" : "无收尾回溯记忆");
      state.messages.push(makeMessage("system", parts.join(" · ")));
      renderMessages();
      showToast("会话已结束，核心记忆已保存", "success");
    } catch (err) {
      showToast(err.message || "结束会话失败", "error");
      updateActionButtons();
    }
  }

  function renderSearchResults(data) {
    const container = $("#search-results");
    container.innerHTML = "";
    if (!data.results || !data.results.length) {
      const p = document.createElement("p");
      p.className = "search-empty";
      p.textContent =
        data.layer === "recollection"
          ? "没有找到相关的回溯总结。聊满 5 轮后系统会自动生成。"
          : "没有找到相关的归档原话。";
      container.appendChild(p);
      return;
    }
    for (const item of data.results) {
      const card = document.createElement("div");
      card.className = "search-result";
      const head = document.createElement("div");
      head.className = "search-result-head";
      const tag = document.createElement("span");
      if (data.layer === "recollection") {
        tag.className = "search-result-tag layer-recollection";
        tag.textContent = `回溯 · 第 ${item.turn_start}-${item.turn_end} 轮`;
      } else {
        tag.className = `search-result-tag ${item.role === "user" ? "role-user" : "role-assistant"}`;
        tag.textContent = `${item.role === "user" ? "用户原话" : "助手回复"} · 第 ${item.turn_index} 轮`;
      }
      const score = document.createElement("span");
      score.className = "search-score";
      score.textContent = `相似度 ${Number(item.score).toFixed(2)}`;
      head.append(tag, score);
      const text = document.createElement("p");
      text.className = "search-result-text";
      text.textContent = data.layer === "recollection" ? item.summary : item.content;
      const time = document.createElement("p");
      time.className = "search-result-meta";
      time.textContent = `记录时间：${item.created_at_text || "未知"}`;
      card.append(head, time, text);
      container.appendChild(card);
    }
    window.requestAnimationFrame(() => {
      container.scrollIntoView({ block: "nearest", behavior: "smooth" });
    });
  }

  async function searchMemory() {
    if (!state.session || state.session.ended) return;
    const input = $("#search-input");
    const query = input.value.trim();
    if (!query) {
      input.focus();
      return;
    }
    const btn = $("#search-btn");
    if (btn.dataset.loading === "1") return;
    btn.dataset.loading = "1";
    btn.disabled = true;
    btn.textContent = "检索中…";
    const resultsEl = $("#search-results");
    resultsEl.innerHTML = `<p class="search-placeholder">正在向量化检索 Milvus…</p>`;
    try {
      const data = await api(`/api/sessions/${encodeURIComponent(state.session.session_id)}/search`, {
        method: "POST",
        body: { layer: state.searchLayer, query, top_k: 5 },
      });
      renderSearchResults(data);
    } catch (err) {
      resultsEl.innerHTML = "";
      const p = document.createElement("p");
      p.className = "search-error";
      p.textContent = err.message || "检索失败";
      resultsEl.appendChild(p);
    } finally {
      btn.dataset.loading = "0";
      btn.textContent = "检索";
      btn.disabled = Boolean(state.session && (state.session.ended || state.sending));
    }
  }

  // ------------------------------------------------------------------ 侧栏/事件
  function openSidebar() {
    $("#sidebar").classList.add("open");
    $("#sidebar-backdrop").classList.add("show");
  }

  function closeSidebar() {
    $("#sidebar").classList.remove("open");
    $("#sidebar-backdrop").classList.remove("show");
  }

  function bindEvents() {
    $("#start-form").addEventListener("submit", (event) => {
      event.preventDefault();
      startSession($("#user-id-input").value);
    });

    const input = $("#composer-input");
    input.addEventListener("input", () => {
      autoResizeComposer();
      updateComposer();
    });
    let composing = false;
    input.addEventListener("compositionstart", () => {
      composing = true;
    });
    input.addEventListener("compositionend", () => {
      composing = false;
    });
    input.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey && !event.isComposing && !composing) {
        event.preventDefault();
        if (!state.sending && state.session && !state.session.ended) sendMessage();
      }
    });
    $("#send-btn").addEventListener("click", () => sendMessage());

    $("#new-session-btn").addEventListener("click", newSession);
    $("#new-session-top-btn").addEventListener("click", newSession);
    $("#restart-btn").addEventListener("click", newSession);
    $("#end-session-btn").addEventListener("click", endSession);

    $("#menu-btn").addEventListener("click", openSidebar);
    $("#sidebar-close").addEventListener("click", closeSidebar);
    $("#sidebar-backdrop").addEventListener("click", closeSidebar);
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") closeSidebar();
    });

    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (btn.disabled) return;
        state.searchLayer = btn.dataset.layer;
        document.querySelectorAll(".seg-btn").forEach((item) => {
          const active = item === btn;
          item.classList.toggle("active", active);
          item.setAttribute("aria-selected", active ? "true" : "false");
        });
        $("#search-input").placeholder = SEARCH_PLACEHOLDER[state.searchLayer] || "搜索记忆…";
        $("#search-results").innerHTML = `<p class="search-placeholder">输入关键词，检索 Milvus 中的历史记忆</p>`;
      });
    });

    $("#search-form").addEventListener("submit", (event) => {
      event.preventDefault();
      searchMemory();
    });

    window.addEventListener("resize", () => {
      if (window.innerWidth > 960) closeSidebar();
    });
  }

  async function init() {
    bindEvents();
    loadHealth();
    const savedUser = localStorage.getItem(STORAGE_USER) || "alice";
    $("#user-id-input").value = savedUser;
    const savedSession = localStorage.getItem(STORAGE_SESSION);
    if (savedSession) await restoreSession(savedSession);
    else showWelcome();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
