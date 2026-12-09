"""History-conditioned ASR client used by the slow branch and background history."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import Sequence
from typing import Any
from urllib.request import Request, urlopen


class OpenAICompatibleHistoryConditionedASR:
    """One-shot speech transcription and context-dependent query completion."""

    def __init__(self, *, api_base: str, model_id: str, timeout_seconds: float = 60.0):
        self.endpoint = f"{api_base.rstrip('/')}/v1/chat/completions"
        self.model_id = model_id
        self.timeout_seconds = timeout_seconds

    async def transcribe(
        self, speech_query: Any, history: Sequence[tuple[str, str]]
    ) -> str:
        wav_base64 = self._wav_base64(speech_query)
        payload = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": self._system_prompt(history)},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {"data": wav_base64, "format": "wav"},
                        }
                    ],
                },
            ],
            "modalities": ["text"],
            "max_tokens": 200,
        }
        return await asyncio.to_thread(self._post, payload)

    def _post(self, payload: dict[str, Any]) -> str:
        request = Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=self.timeout_seconds) as response:
            body = json.loads(response.read().decode("utf-8"))
        choices = body.get("choices", [])
        if not choices:
            return ""
        return str(choices[0].get("message", {}).get("content", "")).strip()

    @staticmethod
    def _wav_base64(speech_query: Any) -> str:
        value = getattr(speech_query, "wav_base64", speech_query)
        if value is None:
            raise ValueError("speech query does not contain WAV data for ASR")
        if isinstance(value, bytes):
            return base64.b64encode(value).decode("ascii")
        if isinstance(value, str):
            return value
        raise TypeError("ASR expects base64 WAV text, WAV bytes, or SpeechQuery.wav_base64")

    @staticmethod
    def _system_prompt(history: Sequence[tuple[str, str]]) -> str:
        if not history:
            return "你是一个语音转文字助手。请准确转写用户的语音内容，只输出转写文字，不要添加任何额外内容。"
        recent = history[-8:]
        history_text = "\n".join(
            f"{'用户' if role == 'user' else '客服'}：{content[:50]}"
            for role, content in recent
        )
        return f"""你是语音转文字+查询补全助手。

任务：
1. 准确转写用户语音
2. 如果转写结果不完整（含代词、省略、指代不明），基于对话历史补全为可独立理解的完整查询
3. 如果转写结果已经完整，直接输出转写文字

对话历史：
{history_text}

只输出最终文字，不要解释。"""
