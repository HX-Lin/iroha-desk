from __future__ import annotations

MOBILE_CONSOLE_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, viewport-fit=cover" />
<meta name="apple-mobile-web-app-capable" content="yes" />
<meta name="theme-color" content="#0d131f" />
<title>彩叶远程控制台 · Iroha Desk</title>
<style>
  :root {
    --bg: #0b101b;
    --panel: rgba(20, 28, 44, 0.92);
    --border: rgba(115, 199, 255, 0.22);
    --text: #eef5ff;
    --muted: #93a7c6;
    --accent: #4aa8ff;
    --danger: #e24b5a;
    --ok: #3cd08b;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Noto Sans SC", sans-serif;
    display: flex;
    flex-direction: column;
    height: 100dvh;
    overflow: hidden;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 10px 12px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
  }
  .title-wrap { display: flex; align-items: center; gap: 8px; font-weight: 600; font-size: 15px; }
  .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--muted); }
  .dot.ok { background: var(--ok); }
  .dot.err { background: var(--danger); }
  .hdr-actions { display: flex; gap: 6px; }
  button {
    border: 1px solid var(--border);
    background: #1a253a;
    color: var(--text);
    border-radius: 8px;
    padding: 6px 10px;
    font-size: 13px;
    cursor: pointer;
  }
  button.danger {
    background: var(--danger);
    border-color: transparent;
    color: #fff;
    font-weight: 600;
  }
  button.primary {
    background: #2568c7;
    border-color: transparent;
    color: #fff;
    font-weight: 600;
  }
  button:disabled { opacity: 0.55; cursor: not-allowed; }
  #token-bar {
    display: none;
    padding: 8px 12px;
    background: #141d2e;
    border-bottom: 1px solid var(--border);
    gap: 8px;
    align-items: center;
  }
  #token-bar.open { display: flex; }
  #token-input {
    flex: 1;
    background: #0d1421;
    border: 1px solid var(--border);
    color: var(--text);
    border-radius: 8px;
    padding: 6px 10px;
    font-size: 13px;
  }
  #screen-panel {
    display: none;
    padding: 8px 12px;
    background: #0e1624;
    border-bottom: 1px solid var(--border);
  }
  #screen-panel.open { display: block; }
  #screen-meta { font-size: 12px; color: var(--muted); margin-bottom: 6px; display: flex; justify-content: space-between; }
  #screen-img {
    width: 100%;
    max-height: 36dvh;
    object-fit: contain;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: #05080f;
  }
  #timeline {
    flex: 1;
    overflow-y: auto;
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .msg {
    max-width: 92%;
    padding: 10px 12px;
    border-radius: 12px;
    line-height: 1.5;
    font-size: 14px;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .msg.user {
    align-self: flex-end;
    background: #1f4c8f;
    color: #fff;
  }
  .msg.bot {
    align-self: flex-start;
    background: var(--panel);
    border: 1px solid var(--border);
  }
  .msg code {
    background: rgba(0, 0, 0, 0.35);
    padding: 1px 5px;
    border-radius: 4px;
    font-family: ui-monospace, monospace;
    font-size: 12.5px;
  }
  details.think {
    margin-top: 8px;
    font-size: 12px;
    color: var(--muted);
    border-top: 1px dashed var(--border);
    padding-top: 6px;
  }
  .tags { margin-top: 6px; display: flex; flex-wrap: wrap; gap: 4px; }
  .tag {
    font-size: 11px;
    padding: 2px 6px;
    border-radius: 6px;
    background: rgba(74, 168, 255, 0.16);
    color: #9ad0ff;
  }
  footer {
    padding: 8px 10px calc(10px + env(safe-area-inset-bottom));
    background: var(--panel);
    border-top: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .opt-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12px;
    color: var(--muted);
  }
  .input-row { display: flex; gap: 8px; }
  #chat-input {
    flex: 1;
    background: #0d1421;
    border: 1px solid var(--border);
    color: var(--text);
    border-radius: 10px;
    padding: 9px 12px;
    font-size: 15px;
  }
</style>
</head>
<body>
  <header>
    <div class="title-wrap">
      <span id="status-dot" class="dot"></span>
      <span>彩叶远程台</span>
    </div>
    <div class="hdr-actions">
      <a href="/studio" style="padding:7px 11px;border-radius:10px;border:1px solid var(--border);background:var(--panel);color:var(--text);text-decoration:none;font-size:13px;">训练面板</a>
      <button id="btn-screen" type="button">看屏幕</button>
      <button id="btn-token" type="button">口令</button>
      <button id="btn-abort" class="danger" type="button">紧急停止</button>
    </div>
  </header>

  <div id="token-bar">
    <input id="token-input" type="password" placeholder="输入远程访问口令 (IROHA_REMOTE_TOKEN)" />
    <button id="btn-save-token" class="primary" type="button">保存</button>
  </div>

  <div id="screen-panel">
    <div id="screen-meta">
      <span id="screen-status">未刷新</span>
      <button id="btn-screen-close" type="button" style="padding:2px 8px;font-size:12px;">收起</button>
    </div>
    <img id="screen-img" alt="Desktop screen preview" />
  </div>

  <main id="timeline">
    <div class="msg bot">已连接到 Iroha Daemon。你可以直接发文字消息，或点击顶部「看屏幕」查看电脑实时画面。</div>
  </main>

  <footer>
    <div class="opt-row">
      <label><input id="opt-speak" type="checkbox" /> 远程电脑端语音朗读</label>
      <span id="busy-hint"></span>
    </div>
    <div class="input-row">
      <input id="chat-input" type="text" placeholder="给彩叶发指令，如：列一下当前打开的窗口" />
      <button id="btn-send" class="primary" type="button">发送</button>
    </div>
  </footer>

<script>
(() => {
  const KEY = "iroha_remote_token";
  const timeline = document.getElementById("timeline");
  const input = document.getElementById("chat-input");
  const btnSend = document.getElementById("btn-send");
  const btnAbort = document.getElementById("btn-abort");
  const btnScreen = document.getElementById("btn-screen");
  const btnScreenClose = document.getElementById("btn-screen-close");
  const screenPanel = document.getElementById("screen-panel");
  const screenImg = document.getElementById("screen-img");
  const screenStatus = document.getElementById("screen-status");
  const btnToken = document.getElementById("btn-token");
  const tokenBar = document.getElementById("token-bar");
  const tokenInput = document.getElementById("token-input");
  const btnSaveToken = document.getElementById("btn-save-token");
  const statusDot = document.getElementById("status-dot");
  const busyHint = document.getElementById("busy-hint");
  const optSpeak = document.getElementById("opt-speak");

  tokenInput.value = localStorage.getItem(KEY) || "";

  function headers(extra = {}) {
    const h = { ...extra };
    const tok = (localStorage.getItem(KEY) || "").trim();
    if (tok) h["X-Iroha-Token"] = tok;
    return h;
  }

  function escHtml(s) {
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function formatSafe(s) {
    let out = escHtml(s);
    out = out.replace(/\\*\\*([^*\\n]+)\\*\\*/g, "<strong>$1</strong>");
    out = out.replace(/`([^`\\n]+)`/g, "<code>$1</code>");
    return out;
  }

  function appendMsg(role, text, meta = {}) {
    const div = document.createElement("div");
    div.className = "msg " + role;
    div.innerHTML = formatSafe(text);
    if (role === "bot" && Array.isArray(meta.tools_used) && meta.tools_used.length) {
      const tags = document.createElement("div");
      tags.className = "tags";
      meta.tools_used.forEach(t => {
        const sp = document.createElement("span");
        sp.className = "tag";
        sp.textContent = t;
        tags.appendChild(sp);
      });
      div.appendChild(tags);
    }
    if (role === "bot" && meta.reasoning) {
      const det = document.createElement("details");
      det.className = "think";
      const sum = document.createElement("summary");
      sum.textContent = "查看思考过程";
      const body = document.createElement("div");
      body.textContent = meta.reasoning;
      det.appendChild(sum);
      det.appendChild(body);
      div.appendChild(det);
    }
    timeline.appendChild(div);
    timeline.scrollTop = timeline.scrollHeight;
  }

  async function refreshHealth() {
    try {
      const r = await fetch("/health");
      statusDot.className = r.ok ? "dot ok" : "dot err";
    } catch {
      statusDot.className = "dot err";
    }
  }

  async function refreshScreen() {
    screenPanel.classList.add("open");
    screenStatus.textContent = "正在截取屏幕...";
    try {
      const r = await fetch("/screen?grid=true", { headers: headers() });
      if (r.status === 401) {
        tokenBar.classList.add("open");
        screenStatus.textContent = "需要远程访问口令 (401)";
        return;
      }
      const data = await r.json();
      if (data.ok && data.image_data_url) {
        screenImg.src = data.image_data_url;
        screenStatus.textContent = "已更新: " + new Date().toLocaleTimeString();
      } else {
        screenStatus.textContent = "截屏失败: " + (data.meta?.error || "unknown");
      }
    } catch (e) {
      screenStatus.textContent = "请求失败: " + e;
    }
  }

  async function sendChat() {
    const text = input.value.trim();
    if (!text) return;
    input.value = "";
    appendMsg("user", text);
    btnSend.disabled = true;
    busyHint.textContent = "彩叶思考中...";
    try {
      const r = await fetch("/chat", {
        method: "POST",
        headers: headers({ "Content-Type": "application/json" }),
        body: JSON.stringify({ message: text, speak: optSpeak.checked }),
      });
      if (r.status === 401) {
        tokenBar.classList.add("open");
        appendMsg("bot", "未授权 (401)：请点击上方「口令」输入 IROHA_REMOTE_TOKEN。");
        return;
      }
      const data = await r.json();
      if (!r.ok) {
        appendMsg("bot", "请求出错: " + (data.detail || r.status));
        return;
      }
      appendMsg("bot", data.reply || "(空回复)", {
        reasoning: data.reasoning || "",
        tools_used: data.tools_used || [],
      });
    } catch (e) {
      appendMsg("bot", "网络异常: " + e);
    } finally {
      btnSend.disabled = false;
      busyHint.textContent = "";
    }
  }

  btnSend.addEventListener("click", sendChat);
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter") sendChat();
  });
  btnScreen.addEventListener("click", refreshScreen);
  btnScreenClose.addEventListener("click", () => screenPanel.classList.remove("open"));
  btnToken.addEventListener("click", () => tokenBar.classList.toggle("open"));
  btnSaveToken.addEventListener("click", () => {
    localStorage.setItem(KEY, tokenInput.value.trim());
    tokenBar.classList.remove("open");
  });
  btnAbort.addEventListener("click", async () => {
    try {
      const r = await fetch("/computer-use/abort", { method: "POST", headers: headers() });
      appendMsg("bot", r.ok ? "已触发紧急停止开关。" : "急停失败: " + r.status);
    } catch (e) {
      appendMsg("bot", "急停请求异常: " + e);
    }
  });

  refreshHealth();
  setInterval(refreshHealth, 15000);
})();
</script>
</body>
</html>
"""
