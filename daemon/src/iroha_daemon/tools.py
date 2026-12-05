from __future__ import annotations

import asyncio
import base64
import datetime as dt
import html
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import quote_plus

import httpx

from .memory import MemoryStore

_WEEKDAYS_ZH = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")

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

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取当前精确本地日期、星期、时间与时区。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "python_eval",
            "description": "在安全沙盒中执行精确数学计算、日期计算或 Python 表达式。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "要执行的 Python 表达式或简短计算代码，例如 '123456 * 789123' 或 'math.sqrt(2)'",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_system_status",
            "description": "查询本机 CPU 负载、系统内存和 NVIDIA GPU 显存/利用率状态。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_workspace_file",
            "description": "只读查看当前工作区内的指定代码或文本文件片段。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "相对于工作区根目录的文件路径"},
                    "start_line": {"type": "integer", "description": "起始行号（从1开始）", "default": 1},
                    "max_lines": {"type": "integer", "description": "最多读取行数（上限120）", "default": 60},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "联网搜索实时新闻、技术文档或最新事实信息。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索关键词"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "look_at_screen",
            "description": "截取当前 Wayland 桌面屏幕画面并观察屏幕上的报错、代码或界面内容。仅在用户明确询问屏幕内容时调用。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "remember_rule",
            "description": "将用户的长期偏好、固定习惯或重要约定保存到持久化记忆规则库。",
            "parameters": {
                "type": "object",
                "properties": {
                    "rule": {"type": "string", "description": "要长期记住的规则或偏好"},
                    "category": {"type": "string", "description": "分类，如 preference / workflow / persona", "default": "preference"},
                },
                "required": ["rule"],
            },
        },
    },
]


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
            "【工具使用准则】遇到精确数学计算优先调用 python_eval，查询时间调用 get_current_time，"
            "查询系统/显卡状态调用 get_system_status，只有用户问及当前屏幕画面/报错时才调用 look_at_screen，"
            "用户要求“记住”某习惯时调用 remember_rule。"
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
    """Executes local sandboxed tools and multimodal screen inspection for LFM3-VL-2B."""

    def __init__(self, workspace_root: Path, memory: MemoryStore) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.memory = memory
        self.schemas = TOOL_SCHEMAS

    async def execute(self, name: str, raw_args: str) -> tuple[str, bool, str | None]:
        try:
            args = json.loads(raw_args) if raw_args.strip() else {}
            if not isinstance(args, dict):
                args = {}
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"Invalid JSON arguments: {exc}"}, ensure_ascii=False), False, None

        try:
            if name == "get_current_time":
                return self._get_current_time(), True, None
            if name == "python_eval":
                expr = str(args.get("expression") or args.get("code") or "")
                res, ok = await self._python_eval(expr)
                return res, ok, None
            if name == "get_system_status":
                res = await self._get_system_status()
                return res, True, None
            if name == "read_workspace_file":
                res, ok = self._read_workspace_file(
                    str(args.get("path") or ""),
                    int(args.get("start_line") or 1),
                    int(args.get("max_lines") or 60),
                )
                return res, ok, None
            if name == "web_search":
                res, ok = await self._web_search(str(args.get("query") or ""))
                return res, ok, None
            if name == "look_at_screen":
                return await self._look_at_screen()
            if name == "remember_rule":
                rule = str(args.get("rule") or "")
                cat = str(args.get("category") or "preference")
                rid = self.memory.add_rule(rule, cat)
                return json.dumps({"ok": rid > 0, "rule_id": rid, "rule": rule}, ensure_ascii=False), rid > 0, None
            return json.dumps({"ok": False, "error": f"Unknown tool: {name}"}, ensure_ascii=False), False, None
        except Exception as exc:
            return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), False, None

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
    async def _web_search(query: str) -> tuple[str, bool]:
        if not query.strip():
            return json.dumps({"ok": False, "error": "Empty query"}, ensure_ascii=False), False
        url = f"https://html.duckduckgo.com/html/?q={quote_plus(query.strip())}"
        try:
            async with httpx.AsyncClient(timeout=8.0, follow_redirects=True) as client:
                resp = await client.get(url, headers={"User-Agent": "Mozilla/5.0"})
                resp.raise_for_status()
                body = resp.text
            titles = re.findall(r'class="result__a"[^>]*>(.*?)</a>', body, flags=re.DOTALL)
            snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', body, flags=re.DOTALL)
            results = []
            for t, s in zip(titles[:4], snippets[:4]):
                clean_t = html.unescape(re.sub(r"<[^>]+>", "", t)).strip()
                clean_s = html.unescape(re.sub(r"<[^>]+>", "", s)).strip()
                results.append({"title": clean_t, "snippet": clean_s})
            return json.dumps({"ok": True, "results": results}, ensure_ascii=False), True
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"Search failed: {exc}"}, ensure_ascii=False), False

    @staticmethod
    async def _look_at_screen() -> tuple[str, bool, str | None]:
        grim_bin = shutil.which("grim")
        if not grim_bin or not os.environ.get("WAYLAND_DISPLAY"):
            return (
                json.dumps({"ok": False, "error": "grim or WAYLAND_DISPLAY unavailable"}, ensure_ascii=False),
                False,
                None,
            )
        fd, tmp_path = tempfile.mkstemp(prefix="iroha_screen_", suffix=".png")
        os.close(fd)
        try:
            proc = await asyncio.create_subprocess_exec(
                grim_bin,
                tmp_path,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            _, stderr = await asyncio.wait_for(proc.communicate(), timeout=4.0)
            if proc.returncode != 0 or not Path(tmp_path).exists():
                err = stderr.decode("utf-8", errors="replace").strip()
                return json.dumps({"ok": False, "error": err or "grim failed"}, ensure_ascii=False), False, None
            raw = Path(tmp_path).read_bytes()
            # Optional downscale if Pillow is present in the environment
            try:
                import io
                from PIL import Image  # type: ignore

                img = Image.open(io.BytesIO(raw))
                img.thumbnail((1280, 720))
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=82)
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                data_url = f"data:image/jpeg;base64,{b64}"
            except Exception:
                b64 = base64.b64encode(raw).decode("ascii")
                data_url = f"data:image/png;base64,{b64}"
            return json.dumps({"ok": True, "summary": "Captured current Wayland screen"}, ensure_ascii=False), True, data_url
        finally:
            Path(tmp_path).unlink(missing_ok=True)
