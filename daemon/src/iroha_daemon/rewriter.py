from __future__ import annotations

import json
import re
from dataclasses import dataclass

import httpx

SYSTEM_PROMPT_ZH = """你是桌面数字人「酒寄彩叶（Iroha）」，请把系统或 Agent 发来的通知或回复浓缩成简短、自然、口语化的中文语音播报（不超过 35 个字；若原文是长列表或详细回答，只需概括结论并提示在屏幕上查看详情），并给出情绪与动作标签。
只输出严格 JSON，格式如下：
{"spoken_text": "...", "emotion": "neutral|happy|alert|thinking", "motion": "idle|wave|nod|happy|thinking|alert|stroll|squat"}"""

SYSTEM_PROMPT_JA_SUB_ZH = """あなたはデスクトップキャラクター「酒寄彩葉（いろは）」です。通知や返答を受け取り、次の4つを厳密な JSON のみで出力してください：
- spoken_ja: 必ず自然な日本語のみ（ひらがな・カタカナ・日本語漢字。中国語は禁止）で35文字以内の短いセリフに要約・言い換える（長い一覧や詳細は要点だけ伝えて画面を見てねと添える）
- display_zh: 画面の吹き出しに表示する簡潔な中国語字幕（28文字以内）
- emotion: "neutral" | "happy" | "alert" | "thinking"
- motion: "idle" | "wave" | "nod" | "happy" | "thinking" | "alert" | "stroll" | "squat"
出力例: {"spoken_ja": "テスト全部通ったよ！お疲れさま！", "display_zh": "测试全部通过啦，辛苦了！", "emotion": "happy", "motion": "happy"}"""

VALID_EMOTIONS = {"neutral", "happy", "alert", "thinking"}
VALID_MOTIONS = {"idle", "wave", "nod", "happy", "thinking", "alert", "stroll", "squat", "dance_groove", "dance_music", "clap_sway"}


@dataclass(slots=True)
class RewriteResult:
    spoken_text: str
    display_text: str
    emotion: str
    rewritten_by_llm: bool
    motion: str = "nod"


def infer_motion(text: str, emotion: str = "neutral") -> str:
    lowered = text.lower()
    if any(k in lowered for k in ("跳舞", "dance", "音乐", "唱歌", "吉他", "guitar")):
        return "dance_music" if any(k in lowered for k in ("音乐", "唱歌", "吉他", "guitar")) else "dance_groove"
    if any(k in lowered for k in ("鼓掌", "拍手", "clap", "太棒了")):
        return "clap_sway"
    if any(k in lowered for k in ("你好", "早上好", "晚上好", "hello", "hi ", "hey", "おはよう", "こんにちは", "こんばんは", "再见", "bye")):
        return "wave"
    if any(k in lowered for k in ("蹲", "squat", "しゃが")):
        return "squat"
    if any(k in lowered for k in ("散步", "走一走", "walk", "stroll", "歩")):
        return "stroll"
    if emotion == "happy":
        return "happy"
    if emotion == "alert":
        return "alert"
    if emotion == "thinking":
        return "thinking"
    return "nod"


def infer_emotion(text: str, requested: str = "neutral") -> str:
    req = requested.strip().lower()
    if req in VALID_EMOTIONS and req != "neutral":
        return req
    lowered = text.lower()
    if any(k in lowered for k in ("error", "fail", "exception", "失败", "报错", "异常", "警告", "エラー", "失敗")):
        return "alert"
    if any(k in lowered for k in ("pass", "success", "done", "完成", "通过", "成功", "完了")):
        return "happy"
    return "neutral"


class PersonaRewriter:
    def __init__(self, base_url: str, model: str, timeout_sec: float = 8.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_sec = timeout_sec

    async def rewrite(
        self,
        title: str,
        message: str,
        requested_emotion: str = "neutral",
        enable_llm: bool = True,
        language: str = "ja",
    ) -> RewriteResult:
        fallback_emotion = infer_emotion(f"{title} {message}", requested_emotion)
        fallback_motion = infer_motion(f"{title} {message}", fallback_emotion)
        raw_text = f"{title}：{message}" if title and title not in message else message
        fallback_text = re.sub(r"\s+", " ", raw_text).strip()[:90]
        short_display = re.sub(r"\s+", " ", message).strip()[:36] or fallback_text[:36]

        if not enable_llm:
            return RewriteResult(
                spoken_text=fallback_text,
                display_text=short_display,
                emotion=fallback_emotion,
                rewritten_by_llm=False,
                motion=fallback_motion,
            )

        is_ja = language.strip().lower() in ("ja", "jp", "japanese")
        sys_prompt = SYSTEM_PROMPT_JA_SUB_ZH if is_ja else SYSTEM_PROMPT_ZH
        user_msg = (
            f"タイトル: {title}\n内容: {message}"
            if is_ja
            else f"标题: {title}\n内容: {message}"
        )

        payload = {
            "model": self.model,
            "temperature": 0.2,
            "max_tokens": 180,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
            ],
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
                resp = await client.post(f"{self.base_url}/chat/completions", json=payload)
                resp.raise_for_status()
                data = resp.json()
            content = data["choices"][0]["message"]["content"].strip()
            match = re.search(r"\{.*\}", content, re.DOTALL)
            if match:
                parsed = json.loads(match.group(0))
                if is_ja:
                    spoken = str(parsed.get("spoken_ja") or parsed.get("spoken_text") or "").strip() or fallback_text
                    display = str(parsed.get("display_zh") or "").strip() or short_display
                else:
                    spoken = str(parsed.get("spoken_text") or "").strip() or fallback_text
                    display = spoken
                emotion = str(parsed.get("emotion", fallback_emotion)).strip().lower()
                if emotion not in VALID_EMOTIONS:
                    emotion = fallback_emotion
                motion = str(parsed.get("motion", "")).strip().lower()
                if motion not in VALID_MOTIONS:
                    motion = infer_motion(f"{title} {message} {display}", emotion)
                return RewriteResult(
                    spoken_text=spoken,
                    display_text=display,
                    emotion=emotion,
                    rewritten_by_llm=True,
                    motion=motion,
                )
        except Exception:
            pass

        return RewriteResult(
            spoken_text=fallback_text,
            display_text=short_display,
            emotion=fallback_emotion,
            rewritten_by_llm=False,
            motion=fallback_motion,
        )
