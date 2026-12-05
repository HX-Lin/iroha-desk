from __future__ import annotations

import asyncio
import base64
import datetime as dt
import html
import ipaddress
import json
import os
import re
import shlex
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote_plus, urlparse

import httpx

from .memory import MemoryStore, tokenize_text
from .wayland_toplevel import list_toplevel_windows

_WEEKDAYS_ZH = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")

_TOOL_CATEGORIES = (
    "screen",
    "window_clipboard",
    "gui",
    "app_shell",
    "code_file",
    "memory",
)

_SHELL_META_RE = re.compile(r"[;&|`$><\n\r]")
_ALLOWED_SHELL_CMDS = frozenset(
    {"ls", "pwd", "whoami", "date", "uname", "df", "free", "ps", "rg", "find", "head", "tail", "wc", "cat"}
)
_ALLOWED_GIT_SUBCMDS = frozenset({"status", "log", "diff", "branch", "rev-parse"})

_PYTHON_SANDBOX_RUNNER = r"""
import ast, json, math, decimal, fractions, statistics, datetime, re, sys

FORBIDDEN = {"os", "sys", "subprocess", "shutil", "socket", "pathlib", "importlib", "builtins", "ctypes", "multiprocessing"}
code = sys.stdin.read()
tree = ast.parse(code, mode="exec")
for node in ast.walk(tree):
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name.split(".")[0] in FORBIDDEN:
                raise ValueError(f"Forbidden import: {alias.name}")
    elif isinstance(node, ast.ImportFrom):
        if node.module and node.module.split(".")[0] in FORBIDDEN:
            raise ValueError(f"Forbidden import: {node.module}")
    elif isinstance(node, ast.Name) and node.id in {"open", "eval", "exec", "compile", "__import__", "input"}:
        raise ValueError(f"Forbidden builtin: {node.id}")

safe_builtins = {
    "abs": abs, "all": all, "any": any, "bin": bin, "bool": bool, "complex": complex,
    "dict": dict, "divmod": divmod, "enumerate": enumerate, "filter": filter, "float": float,
    "format": format, "frozenset": frozenset, "hex": hex, "int": int, "len": len,
    "list": list, "map": map, "max": max, "min": min, "oct": oct, "ord": ord, "pow": pow,
    "print": print, "range": range, "repr": repr, "reversed": reversed, "round": round,
    "set": set, "slice": slice, "sorted": sorted, "str": str, "sum": sum, "tuple": tuple, "zip": zip,
}
env = {
    "__builtins__": safe_builtins,
    "math": math, "decimal": decimal, "fractions": fractions,
    "statistics": statistics, "datetime": datetime, "re": re, "json": json,
}
import io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    if len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr):
        val = eval(compile(ast.Expression(tree.body[0].value), "<expr>", "eval"), env)
        out = repr(val)
    else:
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last_expr = tree.body.pop()
            exec(compile(tree, "<exec>", "exec"), env)
            val = eval(compile(ast.Expression(last_expr.value), "<expr>", "eval"), env)
            out = (buf.getvalue().strip() + "\n" + repr(val)).strip()
        else:
            exec(compile(tree, "<exec>", "exec"), env)
            out = buf.getvalue().strip() or "OK"
print(out[:2000])
"""


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Metadata and OpenAI schema for a lazily-loaded tool."""

    name: str
    category: str
    risk_level: str
    keywords: tuple[str, ...]
    short_desc: str
    schema: dict


@dataclass(slots=True)
class ToolExecutionResult:
    """Structured outcome of a single tool invocation."""

    content: str
    ok: bool
    image_data_url: str | None = None
    activated_tools: tuple[str, ...] = ()
    is_gui_action: bool = False
    aborted: bool = False


def _fn_schema(name: str, description: str, properties: dict | None = None, required: list[str] | None = None) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties or {},
                "required": required or [],
            },
        },
    }


SEARCH_TOOLS_SCHEMA: dict = _fn_schema(
    "search_tools",
    "按关键词或分类搜索并激活可用工具。每次先搜索再调用具体工具。",
    properties={
        "query": {"type": "string", "description": "需要完成的操作关键词，例如 '截图 点击'、'计算'、'窗口 剪贴板'"},
        "category": {
            "type": "string",
            "enum": list(_TOOL_CATEGORIES),
            "description": "可选工具分组过滤",
        },
        "limit": {"type": "integer", "description": "返回工具数量 (1~6)", "default": 5},
    },
    required=["query"],
)


TOOL_CATALOG: tuple[ToolSpec, ...] = (
    # --- screen ---
    ToolSpec(
        name="look_at_screen",
        category="screen",
        risk_level="L0",
        keywords=("screen", "screenshot", "截屏", "截图", "看屏幕", "画面", "报错", "放大", "crop", "grid"),
        short_desc="截取当前 Wayland 屏幕，支持 0~1000 坐标网格与 crop_box 局部放大。",
        schema=_fn_schema(
            "look_at_screen",
            "截取当前 Wayland 桌面屏幕画面。默认叠加 0~1000 坐标网格辅助定位，可用 crop_box 局部放大。",
            properties={
                "grid": {"type": "boolean", "description": "是否绘制 0~1000 坐标网格", "default": True},
                "crop_box": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "可选局部放大区域 [x1, y1, x2, y2]，范围 0~1000",
                },
            },
        ),
    ),
    # --- window_clipboard ---
    ToolSpec(
        name="list_windows",
        category="window_clipboard",
        risk_level="L0",
        keywords=("window", "windows", "app", "窗口", "列表", "程序", "桌面"),
        short_desc="列出当前桌面打开的所有窗口标题与 app_id。",
        schema=_fn_schema("list_windows", "列出当前 Wayland 桌面所有打开的窗口标题与 app_id。"),
    ),
    ToolSpec(
        name="clipboard_read",
        category="window_clipboard",
        risk_level="L0",
        keywords=("clipboard", "paste", "read", "剪贴板", "复制内容", "读取"),
        short_desc="读取系统剪贴板文本内容。",
        schema=_fn_schema("clipboard_read", "读取当前 Wayland 系统剪贴板中的文本内容。"),
    ),
    ToolSpec(
        name="clipboard_write",
        category="window_clipboard",
        risk_level="L1",
        keywords=("clipboard", "copy", "write", "剪贴板", "写入", "复制"),
        short_desc="将指定文本写入系统剪贴板。",
        schema=_fn_schema(
            "clipboard_write",
            "将文本写入 Wayland 系统剪贴板。",
            properties={"text": {"type": "string", "description": "要写入剪贴板的文本"}},
            required=["text"],
        ),
    ),
    # --- gui ---
    ToolSpec(
        name="mouse_click",
        category="gui",
        risk_level="L1",
        keywords=("mouse", "click", "double", "点击", "鼠标", "左键", "右键", "按钮"),
        short_desc="在归一化坐标 (0~1000) 处单击/双击/右键。",
        schema=_fn_schema(
            "mouse_click",
            "在屏幕归一化坐标 (0~1000) 处点击鼠标。",
            properties={
                "x": {"type": "integer", "description": "横坐标 0~1000"},
                "y": {"type": "integer", "description": "纵坐标 0~1000"},
                "button": {"type": "string", "enum": ["left", "right", "middle"], "default": "left"},
                "clicks": {"type": "integer", "description": "点击次数 1~3", "default": 1},
            },
            required=["x", "y"],
        ),
    ),
    ToolSpec(
        name="mouse_drag",
        category="gui",
        risk_level="L1",
        keywords=("mouse", "drag", "move", "拖拽", "拖动", "框选", "滚动条"),
        short_desc="从 (x1, y1) 拖拽鼠标到 (x2, y2)（0~1000 归一化坐标）。",
        schema=_fn_schema(
            "mouse_drag",
            "按住鼠标左键从 (x1, y1) 拖拽到 (x2, y2)，坐标范围 0~1000。",
            properties={
                "x1": {"type": "integer", "description": "起点横坐标 0~1000"},
                "y1": {"type": "integer", "description": "起点纵坐标 0~1000"},
                "x2": {"type": "integer", "description": "终点横坐标 0~1000"},
                "y2": {"type": "integer", "description": "终点纵坐标 0~1000"},
            },
            required=["x1", "y1", "x2", "y2"],
        ),
    ),
    ToolSpec(
        name="mouse_scroll",
        category="gui",
        risk_level="L1",
        keywords=("mouse", "scroll", "wheel", "滚轮", "滚动", "翻页", "向下", "向上"),
        short_desc="在指定坐标 (x, y) 处滚动鼠标滚轮（正数向下，负数向上）。",
        schema=_fn_schema(
            "mouse_scroll",
            "在 (x, y) 位置滚动鼠标滚轮。",
            properties={
                "x": {"type": "integer", "description": "横坐标 0~1000"},
                "y": {"type": "integer", "description": "纵坐标 0~1000"},
                "dy": {"type": "integer", "description": "垂直滚动步数，正数向下、负数向上"},
            },
            required=["x", "y", "dy"],
        ),
    ),
    ToolSpec(
        name="type_text",
        category="gui",
        risk_level="L1",
        keywords=("type", "input", "text", "paste", "输入", "打字", "中文", "粘贴", "键盘"),
        short_desc="通过剪贴板粘贴可靠输入中英文文本，可选发送回车或终端快捷键。",
        schema=_fn_schema(
            "type_text",
            "向当前焦点窗口可靠输入文本（内部使用剪贴板+粘贴，支持中文）。",
            properties={
                "text": {"type": "string", "description": "要输入的文本内容"},
                "press_enter": {"type": "boolean", "description": "输入后是否按 Return", "default": False},
                "terminal_mode": {"type": "boolean", "description": "终端窗口设为 true（使用 Ctrl+Shift+V）", "default": False},
            },
            required=["text"],
        ),
    ),
    ToolSpec(
        name="press_keys",
        category="gui",
        risk_level="L1",
        keywords=("key", "keys", "hotkey", "shortcut", "按键", "快捷键", "回车", "Ctrl", "Alt", "Escape"),
        short_desc="发送组合快捷键或功能键，例如 'Ctrl+l'、'Alt+Tab'、'Return'。",
        schema=_fn_schema(
            "press_keys",
            "发送键盘快捷键或功能键组合。",
            properties={
                "keys": {"type": "string", "description": "按键组合，如 'Ctrl+l'、'Ctrl+Shift+v'、'Alt+Tab'、'Return'、'Escape'"}
            },
            required=["keys"],
        ),
    ),
    ToolSpec(
        name="wait_and_observe",
        category="gui",
        risk_level="L0",
        keywords=("wait", "sleep", "observe", "等待", "观察", "加载", "刷新"),
        short_desc="等待指定毫秒后重新截屏观察界面变化。",
        schema=_fn_schema(
            "wait_and_observe",
            "等待界面响应后重新截取屏幕画面。",
            properties={
                "ms": {"type": "integer", "description": "等待毫秒数 (100~3000)", "default": 500},
                "grid": {"type": "boolean", "description": "是否叠加坐标网格", "default": True},
            },
        ),
    ),
    # --- app_shell ---
    ToolSpec(
        name="open_app_or_url",
        category="app_shell",
        risk_level="L1",
        keywords=("open", "url", "browser", "app", "打开", "网页", "链接", "启动", "文件"),
        short_desc="使用 xdg-open 打开网页 URL 或工作区/用户目录下的安全文件。",
        schema=_fn_schema(
            "open_app_or_url",
            "打开 http(s) 网页链接或安全本地路径。",
            properties={"target": {"type": "string", "description": "网页 URL 或本地文件/目录路径"}},
            required=["target"],
        ),
    ),
    ToolSpec(
        name="run_shell",
        category="app_shell",
        risk_level="L2",
        keywords=("shell", "cmd", "terminal", "command", "git", "命令", "终端", "状态", "查询"),
        short_desc="受控命令行：仅自动执行只读白名单命令，危险或修改操作会拦截并请求确认。",
        schema=_fn_schema(
            "run_shell",
            "执行受控只读命令行（ls/pwd/git status/rg/df/ps 等）；修改或危险命令会被拦截确认。",
            properties={"cmd": {"type": "string", "description": "单条命令（禁止管道与拼接符号）"}},
            required=["cmd"],
        ),
    ),
    # --- code_file ---
    ToolSpec(
        name="get_current_time",
        category="code_file",
        risk_level="L0",
        keywords=("time", "date", "today", "时间", "日期", "星期", "几点"),
        short_desc="获取当前精确本地日期、星期、时间与时区。",
        schema=_fn_schema("get_current_time", "获取当前精确本地日期、星期、时间与时区。"),
    ),
    ToolSpec(
        name="python_eval",
        category="code_file",
        risk_level="L0",
        keywords=("python", "math", "calc", "calculate", "计算", "乘法", "数学", "表达式", "公式"),
        short_desc="在安全沙盒中执行精确数学计算、日期计算或 Python 表达式。",
        schema=_fn_schema(
            "python_eval",
            "在安全沙盒中执行精确数学计算、日期计算或 Python 表达式。",
            properties={
                "expression": {
                    "type": "string",
                    "description": "要执行的 Python 表达式或简短计算代码，例如 '123456 * 789123' 或 'math.sqrt(2)'",
                }
            },
            required=["expression"],
        ),
    ),
    ToolSpec(
        name="get_system_status",
        category="code_file",
        risk_level="L0",
        keywords=("system", "cpu", "gpu", "ram", "memory", "vram", "系统", "显卡", "显存", "内存", "负载"),
        short_desc="查询本机 CPU 负载、系统内存和 NVIDIA GPU 显存/利用率状态。",
        schema=_fn_schema("get_system_status", "查询本机 CPU 负载、系统内存和 NVIDIA GPU 显存/利用率状态。"),
    ),
    ToolSpec(
        name="read_workspace_file",
        category="code_file",
        risk_level="L0",
        keywords=("file", "read", "code", "workspace", "读取", "文件", "代码", "源码"),
        short_desc="只读查看当前工作区内的指定代码或文本文件片段。",
        schema=_fn_schema(
            "read_workspace_file",
            "只读查看当前工作区内的指定代码或文本文件片段。",
            properties={
                "path": {"type": "string", "description": "相对于工作区根目录的文件路径"},
                "start_line": {"type": "integer", "description": "起始行号（从1开始）", "default": 1},
                "max_lines": {"type": "integer", "description": "最多读取行数（上限120）", "default": 60},
            },
            required=["path"],
        ),
    ),
    ToolSpec(
        name="web_search",
        category="code_file",
        risk_level="L0",
        keywords=("web", "search", "news", "internet", "搜索", "联网", "新闻", "文档"),
        short_desc="联网搜索实时新闻、技术文档或最新事实信息。",
        schema=_fn_schema(
            "web_search",
            "联网搜索实时新闻、技术文档或最新事实信息。",
            properties={"query": {"type": "string", "description": "搜索关键词"}},
            required=["query"],
        ),
    ),
    ToolSpec(
        name="fetch_webpage",
        category="code_file",
        risk_level="L0",
        keywords=("fetch", "webpage", "url", "read", "article", "网页", "正文", "抓取", "链接", "阅读"),
        short_desc="抓取并清洗指定 http(s) 网页正文文本，适合精读搜索结果链接。",
        schema=_fn_schema(
            "fetch_webpage",
            "抓取并提取指定 http(s) 网页的干净正文文本。",
            properties={
                "url": {"type": "string", "description": "要读取的网页 URL（仅支持公开 http/https）"},
                "max_chars": {"type": "integer", "description": "最多返回字符数 (400~4000)", "default": 3000},
            },
            required=["url"],
        ),
    ),
    # --- memory ---
    ToolSpec(
        name="remember_rule",
        category="memory",
        risk_level="L0",
        keywords=("remember", "rule", "preference", "memory", "记住", "偏好", "习惯", "规则"),
        short_desc="将用户的长期偏好、固定习惯或重要约定保存到持久化记忆规则库。",
        schema=_fn_schema(
            "remember_rule",
            "将用户的长期偏好、固定习惯或重要约定保存到持久化记忆规则库。",
            properties={
                "rule": {"type": "string", "description": "要长期记住的规则或偏好"},
                "category": {"type": "string", "description": "分类，如 preference / workflow / persona", "default": "preference"},
            },
            required=["rule"],
        ),
    ),
)

TOOL_BY_NAME: dict[str, ToolSpec] = {spec.name: spec for spec in TOOL_CATALOG}
TOOL_SCHEMAS: list[dict] = [spec.schema for spec in TOOL_CATALOG]
_GUI_ACTION_TOOLS = frozenset({"mouse_click", "mouse_drag", "mouse_scroll", "type_text", "press_keys", "open_app_or_url"})


def build_dynamic_system_prompt(
    base_prompt: str,
    memory: MemoryStore,
    user_msg: str,
    workspace_busy: bool = False,
    enable_tools: bool = True,
) -> str:
    now = dt.datetime.now().astimezone()
    weekday = _WEEKDAYS_ZH[now.weekday()]
    tz_name = now.tzname() or "Local"
    parts = [
        f"Current Date and Time: {now.strftime('%Y-%m-%d %H:%M:%S')} {weekday} ({tz_name})",
        f"Workspace Status: {'busy (other apps open)' if workspace_busy else 'idle'}",
        base_prompt.strip(),
    ]

    if enable_tools:
        parts.append(
            "【工具按需加载准则】初始仅挂载了 search_tools。"
            "可用工具分组: screen(截屏/局部放大), window_clipboard(窗口/剪贴板), "
            "gui(鼠标/键盘), app_shell(打开网页应用/受控只读命令), "
            "code_file(时间/计算/系统状态/读文件/联网), memory(长期记忆)。"
            "需要调用专业工具时，先调用 search_tools(query=..., category=...) 激活对应工具后再调用；普通闲聊直接回复。"
        )

    rules = memory.list_rules(limit=8)
    if rules:
        rule_lines = "\n".join(f"- [{r['category']}] {r['rule']}" for r in rules)
        parts.append(f"【用户长期偏好规则】\n{rule_lines}")

    lessons = memory.retrieve_lessons(user_msg, limit=3, min_score=0.22)
    if lessons:
        lesson_lines = "\n".join(
            f"- 过往提问「{l['user_msg'][:40]}」的纠错经验：{l['lesson']}" for l in lessons
        )
        parts.append(f"【历史错题与反思提醒（请先在思考中对照避坑）】\n{lesson_lines}")

    episodes = memory.retrieve_episodes(user_msg, limit=2, min_score=0.30)
    if episodes:
        ep_lines = "\n".join(
            f"- 曾聊过「{e['user_msg'][:36]}」-> 「{e['assistant_reply'][:60]}」" for e in episodes
        )
        parts.append(f"【相关情景记忆】\n{ep_lines}")

    return "\n\n".join(parts)


class ToolExecutor:
    """Executes local sandboxed tools, dynamic tool discovery, and Wayland Computer Use."""

    def __init__(
        self,
        workspace_root: Path,
        memory: MemoryStore,
        cu_helper_bin: Path | None = None,
        computer_use_enabled: bool = True,
        max_gui_actions: int = 6,
        keenable_api_key: str = "",
        tavily_api_key: str = "",
        exa_api_key: str = "",
        crawl4ai_api_key: str = "",
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.memory = memory
        default_bin = self.workspace_root / "avatar-rust" / "target" / "release" / "iroha-cu"
        self.cu_helper_bin = Path(cu_helper_bin) if cu_helper_bin is not None else default_bin
        self.computer_use_enabled = computer_use_enabled
        self.max_gui_actions = max(1, max_gui_actions)
        self.keenable_api_key = (keenable_api_key or os.getenv("KEENABLE_API_KEY", "")).strip()
        self.tavily_api_key = (tavily_api_key or os.getenv("TAVILY_API_KEY", "")).strip()
        self.exa_api_key = (exa_api_key or os.getenv("EXA_API_KEY", "")).strip()
        self.crawl4ai_api_key = (crawl4ai_api_key or os.getenv("CRAWL4AI_API_KEY", "")).strip()
        self._abort_requested = False
        self.schemas = TOOL_SCHEMAS

    def configured_search_providers(self) -> list[str]:
        providers: list[str] = []
        if self.keenable_api_key:
            providers.append("keenable")
        if self.tavily_api_key:
            providers.append("tavily")
        if self.exa_api_key:
            providers.append("exa")
        providers.extend(["keenable_public", "duckduckgo"])
        return providers

    @property
    def cu_helper_available(self) -> bool:
        return self.cu_helper_bin.is_file() and os.access(self.cu_helper_bin, os.X_OK)

    def request_abort(self) -> None:
        self._abort_requested = True

    def clear_abort(self) -> None:
        self._abort_requested = False

    @staticmethod
    def initial_schemas() -> list[dict]:
        return [SEARCH_TOOLS_SCHEMA]

    @staticmethod
    def schemas_for_names(names: list[str]) -> list[dict]:
        out: list[dict] = [SEARCH_TOOLS_SCHEMA]
        seen = {"search_tools"}
        for name in names:
            if name in seen:
                continue
            spec = TOOL_BY_NAME.get(name)
            if spec is not None:
                out.append(spec.schema)
                seen.add(name)
            if len(out) >= 7:
                break
        return out

    @staticmethod
    def catalog_summary() -> list[dict]:
        return [
            {
                "name": spec.name,
                "category": spec.category,
                "risk_level": spec.risk_level,
                "description": spec.short_desc,
            }
            for spec in TOOL_CATALOG
        ]

    @staticmethod
    def search_tools(query: str, category: str | None = None, limit: int = 5) -> tuple[list[ToolSpec], dict]:
        cat = (category or "").strip()
        if cat and cat not in _TOOL_CATEGORIES:
            cat = ""
        cap = max(1, min(int(limit or 5), 6))
        q_tokens = tokenize_text(query.strip())

        scored: list[tuple[float, ToolSpec]] = []
        for spec in TOOL_CATALOG:
            if cat and spec.category != cat:
                continue
            if not q_tokens:
                scored.append((1.0, spec))
                continue
            doc_text = " ".join((spec.name, spec.category, spec.short_desc, *spec.keywords))
            doc_tokens = tokenize_text(doc_text)
            hits = len(q_tokens & doc_tokens)
            if spec.name.lower() in query.lower():
                hits += 4
            score = hits / max(len(q_tokens), 1)
            if score > 0:
                scored.append((score, spec))

        scored.sort(key=lambda item: item[0], reverse=True)
        matched = [spec for _, spec in scored[:cap]]
        if not matched and cat:
            matched = [s for s in TOOL_CATALOG if s.category == cat][:cap]

        payload = {
            "ok": True,
            "activated": [s.name for s in matched],
            "tools": [
                {
                    "name": s.name,
                    "category": s.category,
                    "risk": s.risk_level,
                    "description": s.short_desc,
                }
                for s in matched
            ],
        }
        return matched, payload

    async def execute(self, name: str, raw_args: str) -> tuple[str, bool, str | None]:
        res = await self.execute_step(name, raw_args, gui_actions_used=0)
        return res.content, res.ok, res.image_data_url

    async def execute_step(
        self, name: str, raw_args: str, *, gui_actions_used: int = 0
    ) -> ToolExecutionResult:
        try:
            args = json.loads(raw_args) if raw_args.strip() else {}
            if not isinstance(args, dict):
                args = {}
        except Exception as exc:
            return ToolExecutionResult(
                content=json.dumps({"ok": False, "error": f"Invalid JSON arguments: {exc}"}, ensure_ascii=False),
                ok=False,
            )

        is_gui = name in _GUI_ACTION_TOOLS
        if is_gui:
            if not self.computer_use_enabled:
                return ToolExecutionResult(
                    content=json.dumps({"ok": False, "error": "Computer Use is disabled"}, ensure_ascii=False),
                    ok=False,
                    is_gui_action=True,
                )
            if self._abort_requested:
                return ToolExecutionResult(
                    content=json.dumps({"ok": False, "aborted": True, "error": "Aborted by kill switch"}, ensure_ascii=False),
                    ok=False,
                    is_gui_action=True,
                    aborted=True,
                )
            if gui_actions_used >= self.max_gui_actions:
                return ToolExecutionResult(
                    content=json.dumps(
                        {"ok": False, "aborted": True, "error": f"GUI action limit reached ({self.max_gui_actions})"},
                        ensure_ascii=False,
                    ),
                    ok=False,
                    is_gui_action=True,
                    aborted=True,
                )

        try:
            if name == "search_tools":
                matched, payload = self.search_tools(
                    query=str(args.get("query") or ""),
                    category=args.get("category"),
                    limit=int(args.get("limit") or 5),
                )
                return ToolExecutionResult(
                    content=json.dumps(payload, ensure_ascii=False),
                    ok=True,
                    activated_tools=tuple(s.name for s in matched),
                )
            if name == "get_current_time":
                return ToolExecutionResult(content=self._get_current_time(), ok=True)
            if name == "python_eval":
                expr = str(args.get("expression") or args.get("code") or "")
                res, ok = await self._python_eval(expr)
                return ToolExecutionResult(content=res, ok=ok)
            if name == "get_system_status":
                res = await self._get_system_status()
                return ToolExecutionResult(content=res, ok=True)
            if name == "read_workspace_file":
                res, ok = self._read_workspace_file(
                    str(args.get("path") or ""),
                    int(args.get("start_line") or 1),
                    int(args.get("max_lines") or 60),
                )
                return ToolExecutionResult(content=res, ok=ok)
            if name == "web_search":
                res, ok = await self._web_search(str(args.get("query") or ""))
                return ToolExecutionResult(content=res, ok=ok)
            if name == "fetch_webpage":
                res, ok = await self._fetch_webpage(
                    str(args.get("url") or ""),
                    max_chars=int(args.get("max_chars") or 3000),
                )
                return ToolExecutionResult(content=res, ok=ok)
            if name == "remember_rule":
                rule = str(args.get("rule") or "")
                cat = str(args.get("category") or "preference")
                rid = self.memory.add_rule(rule, cat)
                return ToolExecutionResult(
                    content=json.dumps({"ok": rid > 0, "rule_id": rid, "rule": rule}, ensure_ascii=False),
                    ok=rid > 0,
                )
            if name == "look_at_screen":
                grid = bool(args.get("grid", True))
                crop_box = args.get("crop_box")
                res, ok, img_url = await self._look_at_screen(grid=grid, crop_box=crop_box)
                return ToolExecutionResult(content=res, ok=ok, image_data_url=img_url)
            if name == "wait_and_observe":
                ms = max(100, min(int(args.get("ms") or 500), 3000))
                await asyncio.sleep(ms / 1000.0)
                if self._abort_requested:
                    return ToolExecutionResult(
                        content=json.dumps({"ok": False, "aborted": True, "error": "Aborted by kill switch"}, ensure_ascii=False),
                        ok=False,
                        aborted=True,
                    )
                res, ok, img_url = await self._look_at_screen(grid=bool(args.get("grid", True)))
                return ToolExecutionResult(content=res, ok=ok, image_data_url=img_url)
            if name == "list_windows":
                wins = list_toplevel_windows()
                if wins is None:
                    return ToolExecutionResult(
                        content=json.dumps({"ok": False, "error": "Wayland toplevel list unavailable"}, ensure_ascii=False),
                        ok=False,
                    )
                return ToolExecutionResult(
                    content=json.dumps({"ok": True, "count": len(wins), "windows": wins[:30]}, ensure_ascii=False),
                    ok=True,
                )
            if name == "clipboard_read":
                res, ok = await self._clipboard_read()
                return ToolExecutionResult(content=res, ok=ok)
            if name == "clipboard_write":
                res, ok = await self._clipboard_write(str(args.get("text") or ""))
                return ToolExecutionResult(content=res, ok=ok)
            if name == "mouse_click":
                res, ok = await self._run_cu(
                    "click",
                    "--x", str(self._clamp_coord(args.get("x", 0))),
                    "--y", str(self._clamp_coord(args.get("y", 0))),
                    "--button", str(args.get("button") or "left"),
                    "--clicks", str(max(1, min(int(args.get("clicks") or 1), 3))),
                )
                return ToolExecutionResult(content=res, ok=ok, is_gui_action=True)
            if name == "mouse_drag":
                res, ok = await self._run_cu(
                    "drag",
                    "--x1", str(self._clamp_coord(args.get("x1", 0))),
                    "--y1", str(self._clamp_coord(args.get("y1", 0))),
                    "--x2", str(self._clamp_coord(args.get("x2", 0))),
                    "--y2", str(self._clamp_coord(args.get("y2", 0))),
                )
                return ToolExecutionResult(content=res, ok=ok, is_gui_action=True)
            if name == "mouse_scroll":
                dy = max(-20, min(int(args.get("dy") or 0), 20))
                res, ok = await self._run_cu(
                    "scroll",
                    "--x", str(self._clamp_coord(args.get("x", 500))),
                    "--y", str(self._clamp_coord(args.get("y", 500))),
                    "--dy", str(dy),
                )
                return ToolExecutionResult(content=res, ok=ok, is_gui_action=True)
            if name == "press_keys":
                combo = str(args.get("keys") or "").strip()
                if not combo:
                    return ToolExecutionResult(
                        content=json.dumps({"ok": False, "error": "Empty keys"}, ensure_ascii=False),
                        ok=False,
                        is_gui_action=True,
                    )
                res, ok = await self._run_cu("keys", "--combo", combo)
                return ToolExecutionResult(content=res, ok=ok, is_gui_action=True)
            if name == "type_text":
                res, ok = await self._type_text(
                    str(args.get("text") or ""),
                    press_enter=bool(args.get("press_enter", False)),
                    terminal_mode=bool(args.get("terminal_mode", False)),
                )
                return ToolExecutionResult(content=res, ok=ok, is_gui_action=True)
            if name == "open_app_or_url":
                res, ok = await self._open_app_or_url(str(args.get("target") or ""))
                return ToolExecutionResult(content=res, ok=ok, is_gui_action=True)
            if name == "run_shell":
                res, ok = await self._run_shell(str(args.get("cmd") or ""))
                return ToolExecutionResult(content=res, ok=ok)

            return ToolExecutionResult(
                content=json.dumps({"ok": False, "error": f"Unknown tool: {name}"}, ensure_ascii=False),
                ok=False,
            )
        except Exception as exc:
            return ToolExecutionResult(
                content=json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False),
                ok=False,
                is_gui_action=is_gui,
            )

    @staticmethod
    def _clamp_coord(val: object) -> int:
        return max(0, min(int(val), 1000))

    async def _run_cu(self, *cli_args: str, timeout_sec: float = 5.0) -> tuple[str, bool]:
        if not self.cu_helper_available:
            return json.dumps({"ok": False, "error": f"iroha-cu binary not found at {self.cu_helper_bin}"}, ensure_ascii=False), False
        if not os.environ.get("WAYLAND_DISPLAY"):
            return json.dumps({"ok": False, "error": "WAYLAND_DISPLAY unavailable"}, ensure_ascii=False), False
        proc = await asyncio.create_subprocess_exec(
            str(self.cu_helper_bin),
            *cli_args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
        except asyncio.TimeoutError:
            proc.kill()
            return json.dumps({"ok": False, "error": "iroha-cu timed out"}, ensure_ascii=False), False
        out = stdout.decode("utf-8", errors="replace").strip()
        if proc.returncode != 0:
            err = out or stderr.decode("utf-8", errors="replace").strip()
            return (err if err.startswith("{") else json.dumps({"ok": False, "error": err}, ensure_ascii=False)), False
        return out or json.dumps({"ok": True}, ensure_ascii=False), True

    @staticmethod
    async def _clipboard_read() -> tuple[str, bool]:
        wl_paste = shutil.which("wl-paste")
        if not wl_paste or not os.environ.get("WAYLAND_DISPLAY"):
            return json.dumps({"ok": False, "error": "wl-paste or WAYLAND_DISPLAY unavailable"}, ensure_ascii=False), False
        proc = await asyncio.create_subprocess_exec(
            wl_paste, "--no-newline",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=2.0)
        if proc.returncode != 0:
            err = stderr.decode("utf-8", errors="replace").strip()
            return json.dumps({"ok": False, "error": err or "clipboard empty or unavailable"}, ensure_ascii=False), False
        text = stdout.decode("utf-8", errors="replace")[:4000]
        return json.dumps({"ok": True, "text": text}, ensure_ascii=False), True

    @staticmethod
    async def _clipboard_write(text: str) -> tuple[str, bool]:
        wl_copy = shutil.which("wl-copy")
        if not wl_copy or not os.environ.get("WAYLAND_DISPLAY"):
            return json.dumps({"ok": False, "error": "wl-copy or WAYLAND_DISPLAY unavailable"}, ensure_ascii=False), False
        proc = await asyncio.create_subprocess_exec(
            wl_copy,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await asyncio.wait_for(proc.communicate(text.encode("utf-8")), timeout=2.0)
        if proc.returncode != 0:
            err = stderr.decode("utf-8", errors="replace").strip()
            return json.dumps({"ok": False, "error": err or "wl-copy failed"}, ensure_ascii=False), False
        return json.dumps({"ok": True, "length": len(text)}, ensure_ascii=False), True

    async def _type_text(self, text: str, press_enter: bool = False, terminal_mode: bool = False) -> tuple[str, bool]:
        if not text:
            return json.dumps({"ok": False, "error": "Empty text"}, ensure_ascii=False), False
        res, ok = await self._clipboard_write(text)
        if not ok:
            return res, False
        await asyncio.sleep(0.04)
        combo = "Ctrl+Shift+v" if terminal_mode else "Ctrl+v"
        res_k, ok_k = await self._run_cu("keys", "--combo", combo)
        if not ok_k:
            return res_k, False
        if press_enter:
            await asyncio.sleep(0.03)
            res_e, ok_e = await self._run_cu("keys", "--combo", "Return")
            if not ok_e:
                return res_e, False
        return json.dumps({"ok": True, "typed_chars": len(text), "press_enter": press_enter}, ensure_ascii=False), True

    async def _open_app_or_url(self, target: str) -> tuple[str, bool]:
        t = target.strip()
        if not t or _SHELL_META_RE.search(t):
            return json.dumps({"ok": False, "error": "Invalid or unsafe target"}, ensure_ascii=False), False

        parsed = urlparse(t)
        if parsed.scheme in ("http", "https"):
            if not parsed.netloc:
                return json.dumps({"ok": False, "error": "Invalid URL"}, ensure_ascii=False), False
        elif parsed.scheme:
            return json.dumps({"ok": False, "error": f"Unsupported URL scheme: {parsed.scheme}"}, ensure_ascii=False), False
        else:
            p = Path(t).expanduser().resolve()
            home_dir = Path.home().resolve()
            if not (p.is_relative_to(self.workspace_root) or p.is_relative_to(home_dir)):
                return json.dumps({"ok": False, "error": "Local path must be inside home or workspace"}, ensure_ascii=False), False
            if not p.exists():
                return json.dumps({"ok": False, "error": f"Path not found: {t}"}, ensure_ascii=False), False
            t = str(p)

        xdg_open = shutil.which("xdg-open")
        if not xdg_open:
            return json.dumps({"ok": False, "error": "xdg-open unavailable"}, ensure_ascii=False), False
        await asyncio.create_subprocess_exec(
            xdg_open, t,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )
        return json.dumps({"ok": True, "opened": t}, ensure_ascii=False), True

    async def _run_shell(self, cmd: str) -> tuple[str, bool]:
        raw = cmd.strip()
        if not raw:
            return json.dumps({"ok": False, "error": "Empty command"}, ensure_ascii=False), False
        if _SHELL_META_RE.search(raw):
            return json.dumps(
                {"ok": False, "requires_confirmation": True, "error": "Shell metacharacters require explicit confirmation"},
                ensure_ascii=False,
            ), False
        try:
            tokens = shlex.split(raw)
        except ValueError as exc:
            return json.dumps({"ok": False, "error": f"Parse error: {exc}"}, ensure_ascii=False), False
        if not tokens:
            return json.dumps({"ok": False, "error": "Empty command"}, ensure_ascii=False), False

        exe = Path(tokens[0]).name
        allowed = exe in _ALLOWED_SHELL_CMDS or (
            exe == "git" and len(tokens) >= 2 and tokens[1] in _ALLOWED_GIT_SUBCMDS
        )
        if not allowed:
            return json.dumps(
                {
                    "ok": False,
                    "requires_confirmation": True,
                    "error": f"Command '{exe}' is not in the read-only allowlist and requires user confirmation",
                },
                ensure_ascii=False,
            ), False

        if exe == "cat":
            for arg in tokens[1:]:
                if arg.startswith("-"):
                    continue
                cand = (self.workspace_root / arg).resolve() if not Path(arg).is_absolute() else Path(arg).resolve()
                if not cand.is_relative_to(self.workspace_root):
                    return json.dumps(
                        {"ok": False, "requires_confirmation": True, "error": "cat outside workspace requires confirmation"},
                        ensure_ascii=False,
                    ), False

        proc = await asyncio.create_subprocess_exec(
            *tokens,
            cwd=str(self.workspace_root),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=5.0)
        except asyncio.TimeoutError:
            proc.kill()
            return json.dumps({"ok": False, "error": "Command timed out (5s)"}, ensure_ascii=False), False
        out = stdout.decode("utf-8", errors="replace").strip()[:3000]
        err = stderr.decode("utf-8", errors="replace").strip()[:1000]
        return json.dumps({"ok": proc.returncode == 0, "returncode": proc.returncode, "stdout": out, "stderr": err}, ensure_ascii=False), proc.returncode == 0

    @staticmethod
    def _get_current_time() -> str:
        now = dt.datetime.now().astimezone()
        return json.dumps(
            {
                "ok": True,
                "datetime": now.strftime("%Y-%m-%d %H:%M:%S"),
                "weekday": _WEEKDAYS_ZH[now.weekday()],
                "timezone": now.tzname() or "Local",
                "unix_ts": int(time.time()),
            },
            ensure_ascii=False,
        )

    @staticmethod
    async def _python_eval(code: str) -> tuple[str, bool]:
        if not code.strip():
            return json.dumps({"ok": False, "error": "Empty expression"}, ensure_ascii=False), False
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            "-c",
            _PYTHON_SANDBOX_RUNNER,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(code.encode("utf-8")), timeout=5.0)
        except asyncio.TimeoutError:
            proc.kill()
            return json.dumps({"ok": False, "error": "Execution timed out (5s)"}, ensure_ascii=False), False
        if proc.returncode != 0:
            err = stderr.decode("utf-8", errors="replace").strip()[-500:]
            return json.dumps({"ok": False, "error": err or f"exit {proc.returncode}"}, ensure_ascii=False), False
        out = stdout.decode("utf-8", errors="replace").strip()
        return json.dumps({"ok": True, "result": out}, ensure_ascii=False), True

    @staticmethod
    async def _get_system_status() -> str:
        load1, load5, load15 = os.getloadavg()
        mem_total_mb = 0.0
        mem_avail_mb = 0.0
        try:
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        mem_total_mb = round(int(line.split()[1]) / 1024.0, 1)
                    elif line.startswith("MemAvailable:"):
                        mem_avail_mb = round(int(line.split()[1]) / 1024.0, 1)
        except OSError:
            pass

        gpu_info = ""
        if shutil.which("nvidia-smi"):
            try:
                proc = await asyncio.create_subprocess_exec(
                    "nvidia-smi",
                    "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                    "--format=csv,noheader",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                out, _ = await asyncio.wait_for(proc.communicate(), timeout=2.0)
                if proc.returncode == 0:
                    gpu_info = out.decode("utf-8", errors="replace").strip()
            except Exception:
                pass
        return json.dumps(
            {
                "ok": True,
                "cpu_loadavg": [round(load1, 2), round(load5, 2), round(load15, 2)],
                "ram_available_mb": mem_avail_mb,
                "ram_total_mb": mem_total_mb,
                "gpu": gpu_info,
            },
            ensure_ascii=False,
        )

    def _read_workspace_file(self, rel_path: str, start_line: int = 1, max_lines: int = 60) -> tuple[str, bool]:
        if not rel_path.strip():
            return json.dumps({"ok": False, "error": "Empty path"}, ensure_ascii=False), False
        candidate = (self.workspace_root / rel_path.lstrip("/")).resolve()
        try:
            candidate.relative_to(self.workspace_root)
        except ValueError:
            return json.dumps({"ok": False, "error": "Path escapes workspace_root"}, ensure_ascii=False), False
        if not candidate.is_file():
            return json.dumps({"ok": False, "error": f"File not found: {rel_path}"}, ensure_ascii=False), False
        s_line = max(1, start_line)
        n_lines = max(1, min(max_lines, 120))
        lines: list[str] = []
        try:
            with open(candidate, encoding="utf-8", errors="replace") as f:
                for idx, line in enumerate(f, start=1):
                    if idx < s_line:
                        continue
                    if len(lines) >= n_lines:
                        break
                    lines.append(f"{idx}: {line.rstrip()}")
        except OSError as exc:
            return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), False
        text = "\n".join(lines)[:4000]
        return json.dumps({"ok": True, "path": rel_path, "content": text}, ensure_ascii=False), True

    @staticmethod
    def _normalize_search_items(raw_items: list[dict], limit: int = 5) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        for item in raw_items[:limit]:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or item.get("name") or "").strip()
            url = str(item.get("url") or item.get("link") or "").strip()
            snippet = item.get("snippet") or item.get("content") or item.get("description") or ""
            if not snippet and isinstance(item.get("highlights"), list):
                snippet = " ... ".join(str(h) for h in item["highlights"] if h)
            clean_s = re.sub(r"\s+", " ", str(snippet)).strip()[:380]
            if title or clean_s or url:
                out.append({"title": title[:160], "url": url[:300], "snippet": clean_s})
        return out

    async def _web_search(self, query: str, max_results: int = 5) -> tuple[str, bool]:
        q = query.strip()
        if not q:
            return json.dumps({"ok": False, "error": "Empty query"}, ensure_ascii=False), False

        n = max(1, min(max_results, 8))
        errors: list[str] = []
        async with httpx.AsyncClient(timeout=9.0, follow_redirects=True) as client:
            for provider in self.configured_search_providers():
                try:
                    if provider in ("keenable", "keenable_public"):
                        ep = (
                            "https://api.keenable.ai/v1/search"
                            if provider == "keenable"
                            else "https://api.keenable.ai/v1/search/public"
                        )
                        hdrs = (
                            {"X-API-Key": self.keenable_api_key}
                            if provider == "keenable"
                            else {"X-Keenable-Title": "IrohaDesk"}
                        )
                        resp = await client.post(ep, json={"query": q, "max_results": n}, headers=hdrs)
                        resp.raise_for_status()
                        data = resp.json()
                        raw_list = data.get("results") or data.get("options") or data.get("data") or []
                        results = self._normalize_search_items(raw_list, n)
                        if results:
                            return json.dumps({"ok": True, "provider": provider, "results": results}, ensure_ascii=False), True
                    elif provider == "tavily":
                        resp = await client.post(
                            "https://api.tavily.com/search",
                            json={
                                "query": q,
                                "search_depth": "basic",
                                "include_answer": True,
                                "include_images": False,
                                "include_raw_content": False,
                                "max_results": n,
                            },
                            headers={"Authorization": f"Bearer {self.tavily_api_key}"},
                        )
                        resp.raise_for_status()
                        data = resp.json()
                        results = self._normalize_search_items(data.get("results") or [], n)
                        answer = str(data.get("answer") or "").strip()[:800]
                        if results or answer:
                            payload: dict = {"ok": True, "provider": "tavily", "results": results}
                            if answer:
                                payload["answer"] = answer
                            return json.dumps(payload, ensure_ascii=False), True
                    elif provider == "exa":
                        resp = await client.post(
                            "https://api.exa.ai/search",
                            json={"query": q, "type": "auto", "numResults": n, "contents": {"highlights": True}},
                            headers={"x-api-key": self.exa_api_key},
                        )
                        resp.raise_for_status()
                        data = resp.json()
                        results = self._normalize_search_items(data.get("results") or [], n)
                        if results:
                            return json.dumps({"ok": True, "provider": "exa", "results": results}, ensure_ascii=False), True
                    elif provider == "duckduckgo":
                        ddg_url = f"https://html.duckduckgo.com/html/?q={quote_plus(q)}"
                        resp = await client.get(ddg_url, headers={"User-Agent": "Mozilla/5.0"})
                        resp.raise_for_status()
                        body = resp.text
                        titles = re.findall(r'class="result__a"[^>]*>(.*?)</a>', body, flags=re.DOTALL)
                        snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', body, flags=re.DOTALL)
                        results = []
                        for t, s in zip(titles[:n], snippets[:n]):
                            clean_t = html.unescape(re.sub(r"<[^>]+>", "", t)).strip()
                            clean_s = html.unescape(re.sub(r"<[^>]+>", "", s)).strip()
                            results.append({"title": clean_t, "url": "", "snippet": clean_s})
                        if results:
                            return json.dumps({"ok": True, "provider": "duckduckgo", "results": results}, ensure_ascii=False), True
                        errors.append("duckduckgo: empty results")
                except Exception as exc:
                    errors.append(f"{provider}: {exc}")
                    continue

        return json.dumps({"ok": False, "error": f"All search providers failed: {'; '.join(errors)}"}, ensure_ascii=False), False

    @staticmethod
    def _is_public_http_url(url: str) -> tuple[bool, str]:
        parsed = urlparse(url.strip())
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return False, "Only public http(s) URLs are allowed"
        host = parsed.hostname.strip().lower()
        if host in ("localhost", "0.0.0.0") or host.endswith(".local"):
            return False, "Loopback or local hostnames are blocked"
        try:
            ip = ipaddress.ip_address(host)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                return False, "Private or loopback IP addresses are blocked"
        except ValueError:
            pass
        return True, ""

    async def _fetch_webpage(self, url: str, max_chars: int = 3000) -> tuple[str, bool]:
        u = url.strip()
        ok_url, err_msg = self._is_public_http_url(u)
        if not ok_url:
            return json.dumps({"ok": False, "error": err_msg}, ensure_ascii=False), False
        cap = max(400, min(int(max_chars or 3000), 4000))

        try:
            async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
                if self.crawl4ai_api_key:
                    try:
                        c_resp = await client.post(
                            "https://api.crawl4ai.com/scrape",
                            json={"url": u},
                            headers={"Authorization": f"Bearer {self.crawl4ai_api_key}"},
                        )
                        c_resp.raise_for_status()
                        c_data = c_resp.json()
                        md = str(c_data.get("markdown") or c_data.get("text") or c_data.get("content") or "").strip()
                        if md:
                            return json.dumps({"ok": True, "provider": "crawl4ai", "url": u, "content": md[:cap]}, ensure_ascii=False), True
                    except Exception:
                        pass

                resp = await client.get(u, headers={"User-Agent": "Mozilla/5.0"})
                resp.raise_for_status()
                raw = resp.text
                cleaned = re.sub(r"<(script|style|noscript)[^>]*>.*?</\1>", " ", raw, flags=re.DOTALL | re.IGNORECASE)
                cleaned = html.unescape(re.sub(r"<[^>]+>", " ", cleaned))
                cleaned = re.sub(r"\s+", " ", cleaned).strip()
                return json.dumps({"ok": True, "provider": "direct_http", "url": u, "content": cleaned[:cap]}, ensure_ascii=False), True
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"Fetch failed: {exc}"}, ensure_ascii=False), False

    async def _look_at_screen(
        self, grid: bool = True, crop_box: list[int] | None = None
    ) -> tuple[str, bool, str | None]:
        grim_bin = shutil.which("grim")
        if not grim_bin or not os.environ.get("WAYLAND_DISPLAY"):
            return (
                json.dumps({"ok": False, "error": "grim or WAYLAND_DISPLAY unavailable"}, ensure_ascii=False),
                False,
                None,
            )
        fd_png, tmp_png = tempfile.mkstemp(prefix="iroha_screen_", suffix=".png")
        os.close(fd_png)
        fd_jpg, tmp_jpg = tempfile.mkstemp(prefix="iroha_screen_", suffix=".jpg")
        os.close(fd_jpg)
        try:
            proc = await asyncio.create_subprocess_exec(
                grim_bin,
                tmp_png,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            _, stderr = await asyncio.wait_for(proc.communicate(), timeout=4.0)
            if proc.returncode != 0 or not Path(tmp_png).exists():
                err = stderr.decode("utf-8", errors="replace").strip()
                return json.dumps({"ok": False, "error": err or "grim failed"}, ensure_ascii=False), False, None

            meta: dict = {"ok": True, "summary": "Captured current Wayland screen", "grid": grid}
            if self.cu_helper_available:
                cu_args = ["annotate-screen", "--input", tmp_png, "--output", tmp_jpg]
                if grid:
                    cu_args.append("--grid")
                if isinstance(crop_box, list) and len(crop_box) == 4:
                    cu_args.extend(["--crop", ",".join(str(self._clamp_coord(v)) for v in crop_box)])
                cu_out, cu_ok = await self._run_cu(*cu_args, timeout_sec=5.0)
                if cu_ok and Path(tmp_jpg).exists() and Path(tmp_jpg).stat().st_size > 0:
                    b64 = base64.b64encode(Path(tmp_jpg).read_bytes()).decode("ascii")
                    try:
                        meta.update(json.loads(cu_out))
                    except Exception:
                        pass
                    return json.dumps(meta, ensure_ascii=False), True, f"data:image/jpeg;base64,{b64}"

            raw = Path(tmp_png).read_bytes()
            b64 = base64.b64encode(raw).decode("ascii")
            return json.dumps(meta, ensure_ascii=False), True, f"data:image/png;base64,{b64}"
        finally:
            Path(tmp_png).unlink(missing_ok=True)
            Path(tmp_jpg).unlink(missing_ok=True)
