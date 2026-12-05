from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from pathlib import Path

_ASCII_WORD_RE = re.compile(r"[a-z0-9_]+")
_CJK_SPAN_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff]+")

CORRECTION_PREFIXES = (
    "不对",
    "错了",
    "搞错了",
    "算错了",
    "不是这样",
    "记住以后",
    "下次记住",
    "你记错了",
    "actually,",
    "wrong,",
    "correction:",
)


def tokenize_text(text: str) -> set[str]:
    """Tokenize mixed Chinese/Japanese/English text into ASCII words and CJK bigrams."""
    low = text.lower()
    tokens: set[str] = set(_ASCII_WORD_RE.findall(low))
    for span in _CJK_SPAN_RE.findall(low):
        if len(span) == 1:
            tokens.add(span)
        else:
            for i in range(len(span) - 1):
                tokens.add(span[i : i + 2])
    return tokens


def _overlap_score(q_tokens: set[str], doc_tokens: set[str]) -> float:
    if not q_tokens or not doc_tokens:
        return 0.0
    inter = len(q_tokens & doc_tokens)
    if inter == 0:
        return 0.0
    # Dice-like + query-coverage blend so short queries match longer lessons cleanly
    cov_q = inter / float(len(q_tokens))
    cov_d = inter / float(len(doc_tokens))
    return 0.65 * cov_q + 0.35 * cov_d


class MemoryStore:
    """Three-tier local SQLite memory: episodic events, semantic rules, and DPO trajectories."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.dpo_jsonl_path = self.db_path.with_name("dpo_trajectories.jsonl")
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS episodic_memory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    user_msg TEXT NOT NULL,
                    assistant_reply TEXT NOT NULL,
                    reasoning TEXT NOT NULL DEFAULT '',
                    tools_json TEXT NOT NULL DEFAULT '[]',
                    outcome TEXT NOT NULL DEFAULT 'ok',
                    lesson TEXT NOT NULL DEFAULT '',
                    tokens_json TEXT NOT NULL DEFAULT '[]'
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS semantic_rules (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    category TEXT NOT NULL DEFAULT 'preference',
                    rule TEXT NOT NULL UNIQUE,
                    hits INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dpo_trajectories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    prompt TEXT NOT NULL,
                    chosen_reasoning TEXT NOT NULL DEFAULT '',
                    chosen_reply TEXT NOT NULL,
                    rejected_reasoning TEXT NOT NULL DEFAULT '',
                    rejected_reply TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'user_correction'
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def is_natural_correction(text: str) -> bool:
        low = text.strip().lower()
        return any(low.startswith(p) or f"，{p}" in low for p in CORRECTION_PREFIXES)

    def record_episode(
        self,
        user_msg: str,
        assistant_reply: str,
        reasoning: str = "",
        tools_used: list[str] | None = None,
        outcome: str = "ok",
        lesson: str = "",
    ) -> int:
        toks = sorted(tokenize_text(f"{user_msg} {lesson}"))
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO episodic_memory
                    (ts, user_msg, assistant_reply, reasoning, tools_json, outcome, lesson, tokens_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    user_msg,
                    assistant_reply,
                    reasoning,
                    json.dumps(tools_used or [], ensure_ascii=False),
                    outcome,
                    lesson,
                    json.dumps(toks, ensure_ascii=False),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid or 0)

    def add_rule(self, rule: str, category: str = "preference") -> int:
        clean = rule.strip()
        if not clean:
            return 0
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT id FROM semantic_rules WHERE rule = ?", (clean,)
            ).fetchone()
            if row is not None:
                self._conn.execute(
                    "UPDATE semantic_rules SET hits = hits + 1, ts = ? WHERE id = ?",
                    (now, row["id"]),
                )
                self._conn.commit()
                return int(row["id"])
            cur = self._conn.execute(
                "INSERT INTO semantic_rules (ts, category, rule, hits) VALUES (?, ?, ?, 1)",
                (now, category.strip() or "preference", clean),
            )
            self._conn.commit()
            return int(cur.lastrowid or 0)

    def list_rules(self, limit: int = 12) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, ts, category, rule, hits FROM semantic_rules ORDER BY hits DESC, ts DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def _append_dpo_jsonl(self, rec: dict) -> None:
        try:
            with open(self.dpo_jsonl_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def _insert_dpo(
        self,
        prompt: str,
        chosen_reasoning: str,
        chosen_reply: str,
        rejected_reasoning: str,
        rejected_reply: str,
        source: str,
    ) -> int:
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO dpo_trajectories
                    (ts, prompt, chosen_reasoning, chosen_reply, rejected_reasoning, rejected_reply, source)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (now, prompt, chosen_reasoning, chosen_reply, rejected_reasoning, rejected_reply, source),
            )
            self._conn.commit()
            row_id = int(cur.lastrowid or 0)
        chosen_full = f"<think>\n{chosen_reasoning}\n</think>\n{chosen_reply}" if chosen_reasoning else chosen_reply
        rejected_full = (
            f"<think>\n{rejected_reasoning}\n</think>\n{rejected_reply}" if rejected_reasoning else rejected_reply
        )
        self._append_dpo_jsonl(
            {
                "id": row_id,
                "ts": now,
                "prompt": prompt,
                "chosen": chosen_full,
                "rejected": rejected_full,
                "source": source,
            }
        )
        return row_id

    def record_correction(
        self,
        correction: str,
        lesson: str = "",
        episode_id: int | None = None,
    ) -> dict | None:
        clean_corr = correction.strip()
        clean_lesson = (lesson or clean_corr).strip()
        if not clean_corr:
            return None
        with self._lock:
            if episode_id is not None:
                row = self._conn.execute(
                    "SELECT * FROM episodic_memory WHERE id = ?", (episode_id,)
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT * FROM episodic_memory ORDER BY id DESC LIMIT 1"
                ).fetchone()
            if row is None:
                return None
            ep = dict(row)
            toks = sorted(tokenize_text(f"{ep['user_msg']} {clean_lesson}"))
            self._conn.execute(
                "UPDATE episodic_memory SET outcome = 'corrected', lesson = ?, tokens_json = ? WHERE id = ?",
                (clean_lesson, json.dumps(toks, ensure_ascii=False), ep["id"]),
            )
            self._conn.commit()

        dpo_id = self._insert_dpo(
            prompt=ep["user_msg"],
            chosen_reasoning="",
            chosen_reply=clean_corr,
            rejected_reasoning=ep["reasoning"],
            rejected_reply=ep["assistant_reply"],
            source="user_correction",
        )
        return {"episode_id": ep["id"], "dpo_id": dpo_id, "lesson": clean_lesson}

    def record_self_heal(
        self,
        prompt: str,
        chosen_reasoning: str,
        chosen_reply: str,
        rejected_reasoning: str,
        rejected_reply: str,
    ) -> int:
        return self._insert_dpo(
            prompt=prompt,
            chosen_reasoning=chosen_reasoning,
            chosen_reply=chosen_reply,
            rejected_reasoning=rejected_reasoning,
            rejected_reply=rejected_reply,
            source="tool_self_heal",
        )

    def retrieve_lessons(self, query: str, limit: int = 3, min_score: float = 0.22) -> list[dict]:
        q_tokens = tokenize_text(query)
        if not q_tokens:
            return []
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, ts, user_msg, assistant_reply, lesson, tokens_json
                FROM episodic_memory
                WHERE lesson != '' OR outcome = 'corrected'
                ORDER BY id DESC LIMIT 200
                """
            ).fetchall()
        scored: list[tuple[float, dict]] = []
        for r in rows:
            d = dict(r)
            try:
                doc_toks = set(json.loads(d.get("tokens_json") or "[]"))
            except Exception:
                doc_toks = tokenize_text(f"{d['user_msg']} {d['lesson']}")
            sc = _overlap_score(q_tokens, doc_toks)
            if sc >= min_score:
                d["score"] = round(sc, 4)
                scored.append((sc, d))
        scored.sort(key=lambda x: (-x[0], -x[1]["id"]))
        return [item for _, item in scored[:limit]]

    def retrieve_episodes(self, query: str, limit: int = 2, min_score: float = 0.25) -> list[dict]:
        q_tokens = tokenize_text(query)
        if not q_tokens:
            return []
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, ts, user_msg, assistant_reply, outcome, lesson, tokens_json
                FROM episodic_memory
                WHERE outcome != 'corrected'
                ORDER BY id DESC LIMIT 200
                """
            ).fetchall()
        scored: list[tuple[float, dict]] = []
        for r in rows:
            d = dict(r)
            try:
                doc_toks = set(json.loads(d.get("tokens_json") or "[]"))
            except Exception:
                doc_toks = tokenize_text(d["user_msg"])
            sc = _overlap_score(q_tokens, doc_toks)
            if sc >= min_score:
                d["score"] = round(sc, 4)
                scored.append((sc, d))
        scored.sort(key=lambda x: (-x[0], -x[1]["id"]))
        return [item for _, item in scored[:limit]]

    def recent_episodes(self, limit: int = 20) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, ts, user_msg, assistant_reply, tools_json, outcome, lesson FROM episodic_memory ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def export_dpo_jsonl(self, out_path: Path) -> int:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, ts, prompt, chosen_reasoning, chosen_reply, rejected_reasoning, rejected_reply, source FROM dpo_trajectories ORDER BY id ASC"
            ).fetchall()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with open(out_path, "w", encoding="utf-8") as f:
            for r in rows:
                chosen = f"<think>\n{r['chosen_reasoning']}\n</think>\n{r['chosen_reply']}" if r["chosen_reasoning"] else r["chosen_reply"]
                rejected = (
                    f"<think>\n{r['rejected_reasoning']}\n</think>\n{r['rejected_reply']}"
                    if r["rejected_reasoning"]
                    else r["rejected_reply"]
                )
                f.write(
                    json.dumps(
                        {
                            "id": r["id"],
                            "ts": r["ts"],
                            "prompt": r["prompt"],
                            "chosen": chosen,
                            "rejected": rejected,
                            "source": r["source"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                count += 1
        return count

    def stats(self) -> dict:
        with self._lock:
            ep_cnt = int(self._conn.execute("SELECT COUNT(*) FROM episodic_memory").fetchone()[0])
            rule_cnt = int(self._conn.execute("SELECT COUNT(*) FROM semantic_rules").fetchone()[0])
            lesson_cnt = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM episodic_memory WHERE lesson != '' OR outcome = 'corrected'"
                ).fetchone()[0]
            )
            dpo_cnt = int(self._conn.execute("SELECT COUNT(*) FROM dpo_trajectories").fetchone()[0])
        return {
            "episodes": ep_cnt,
            "rules": rule_cnt,
            "lessons": lesson_cnt,
            "dpo_pairs": dpo_cnt,
        }
