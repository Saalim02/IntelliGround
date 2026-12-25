"""Gnani Timbre REST and realtime WebSocket integrations."""

from __future__ import annotations

import asyncio
import base64
import json
import re
from collections.abc import AsyncIterator

import httpx
import websockets

from app.core.config import (
    GNANI_API_KEY,
    GNANI_REQUEST_TIMEOUT_SECONDS,
    GNANI_TTS_MODEL,
    GNANI_TTS_URL,
    GNANI_TTS_VOICE,
    GNANI_TTS_WS_URL,
)
from app.services.gnani_prisma_service import (
    VOICE_LANGUAGE_CODES,
    GnaniConfigurationError,
    GnaniProviderError,
)
from app.services.voice_catalogue import validate_voice_language
from app.services.observability.langsmith_service import observed

# Timbre v2.5's current integration contract does not advertise a verified
# emotion/prosody field. Keep this empty until the provider exposes one.
SUPPORTED_TTS_EMOTIONS = frozenset()


def _validate(text: str, language: str, voice: str | None = None) -> None:
    if not text.strip():
        raise GnaniProviderError("Text-to-speech input is empty.")
    if not GNANI_API_KEY or not GNANI_TTS_MODEL or not (voice or GNANI_TTS_VOICE):
        raise GnaniConfigurationError(
            "Gnani Timbre requires GNANI_API_KEY, GNANI_TTS_MODEL, and GNANI_TTS_VOICE."
        )
    if language not in VOICE_LANGUAGE_CODES:
        raise GnaniConfigurationError(
            f"Gnani Timbre does not have a verified mapping for language '{language}'."
        )
    selected_voice = voice or GNANI_TTS_VOICE
    if GNANI_TTS_MODEL != "timbre-v2.5":
        raise GnaniConfigurationError(
            "IntelliGround Voice Studio requires GNANI_TTS_MODEL=timbre-v2.5."
        )
    try:
        validate_voice_language(selected_voice, language)
    except ValueError as exc:
        raise GnaniConfigurationError(str(exc)) from exc


# Timbre v2.5 supports speed, not emotion tags. Unknown delivery stays neutral.
SPEEDS = {
    "warm": 1.04,
    "happy": 1.04,
    "enthusiastic": 1.1,
    "empathetic": 0.91,
    "sad": 0.91,
    "supportive": 0.92,
    "simplified": 0.87,
    "calm": 0.96,
    "reassuring": 0.93,
    "angry": 0.96,
    "friendly": 1.04,
}


def spoken_text(text: str) -> str:
    """Clean a speech copy only. Keep page links and code in the visual answer."""
    text = re.sub(r"```[\s\S]*?(?:```|$)|<[^>]*>|\{[^{}]*\}", " ", text)
    text = re.sub(r"!?\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\[[^\]]*\]|【[^】]*】|https?://\S+", " ", text)
    text = re.sub(r"(?im)^\s*(?:[-+•>]\s+|(?:emotion|style|tone):.*$)", "", text)
    text = re.sub(
        r"(?i)\((?:page|pages|p\.?|pp\.?|source|chunk)\s*[:#]?\s*[\d, –-]+\)", " ", text
    )
    text = re.sub(r"[*#_`~|]", "", text)
    return " ".join(text.split())


def _payload(
    text: str,
    language: str,
    container: str,
    voice: str | None = None,
    emotion: str | None = None,
) -> dict:
    payload = {
        "text": text,
        "voice": voice or GNANI_TTS_VOICE,
        "model": GNANI_TTS_MODEL,
        "language": VOICE_LANGUAGE_CODES[language],
        "audio_config": {
            "sample_rate": 48000,
            "num_channels": 1,
            "sample_width": 2,
            "encoding": "linear_pcm",
            "container": container,
        },
    }
    speed = SPEEDS.get((emotion or "").lower())
    if speed:
        payload["speed"] = speed
    return payload


@observed("voice.tts", voice_stage="tts", provider="gnani_timbre")
def synthesize_speech(
    text: str, *, language: str, voice: str | None = None, emotion: str | None = None
) -> tuple[bytes, str]:
    """Buffered REST synthesis used by non-realtime callers and fallback."""
    text = spoken_text(text)
    _validate(text, language, voice)
    try:
        payload_kwargs = {"voice": voice, **({"emotion": emotion} if emotion else {})}
        response = httpx.post(
            GNANI_TTS_URL,
            headers={"X-API-Key-ID": GNANI_API_KEY, "Content-Type": "application/json"},
            json=_payload(text, language, "wav", **payload_kwargs),
            timeout=GNANI_REQUEST_TIMEOUT_SECONDS,
        )
        if response.status_code in {400, 422} and (emotion or "").lower() in SPEEDS:
            return synthesize_speech(text, language=language, voice=voice)
    except httpx.HTTPError as exc:
        raise GnaniProviderError("Gnani Timbre could not be reached.") from exc
    if response.status_code >= 400:
        try:
            detail = response.json().get("message")
        except ValueError:
            detail = None
        raise GnaniProviderError(
            detail or "Gnani Timbre rejected the synthesis request."
        )
    return response.content, response.headers.get("content-type", "audio/wav")


def _decode_audio_event(message: dict) -> bytes | None:
    data = message.get("data")
    encoded = data.get("audio") if isinstance(data, dict) else message.get("audio")
    if not encoded:
        return None
    try:
        return base64.b64decode(encoded, validate=True)
    except (ValueError, TypeError) as exc:
        raise GnaniProviderError(
            "Gnani Timbre returned an invalid audio chunk."
        ) from exc


async def stream_speech(
    text: str, *, language: str, voice: str | None = None, emotion: str | None = None
) -> AsyncIterator[dict]:
    """Yield ordered raw PCM chunks from the documented Timbre WebSocket."""
    text = spoken_text(text)
    _validate(text, language, voice)
    if len(text) > 2048:
        sequence = 0
        while text:
            end = len(text)
            if end > 2048:
                stops = list(re.finditer(r"[.!?।]\s", text[:2048]))
                end = stops[-1].end() if stops else text.rfind(" ", 0, 2048)
                if end < 1:
                    end = 2048
            part, text = text[:end], text[end:].lstrip()
            async for chunk in stream_speech(
                part, language=language, voice=voice, emotion=emotion
            ):
                yield {
                    **chunk,
                    "sequence": sequence,
                    "is_final": not text and chunk["is_final"],
                }
                sequence += 1
        return
    try:
        async with websockets.connect(
            GNANI_TTS_WS_URL,
            additional_headers={
                "X-API-Key-ID": GNANI_API_KEY,
                "Content-Type": "application/json",
            },
            open_timeout=GNANI_REQUEST_TIMEOUT_SECONDS,
            close_timeout=2,
        ) as provider:
            payload_kwargs = {
                "voice": voice,
                **({"emotion": emotion} if emotion else {}),
            }
            await provider.send(
                json.dumps(_payload(text, language, "raw", **payload_kwargs))
            )
            sequence = 0
            incoming = aiter(provider)
            while True:
                try:
                    raw = await asyncio.wait_for(
                        anext(incoming), GNANI_REQUEST_TIMEOUT_SECONDS
                    )
                except StopAsyncIteration:
                    break
                if isinstance(raw, bytes):
                    raise GnaniProviderError(
                        "Gnani Timbre returned an unexpected binary frame."
                    )
                try:
                    message = json.loads(raw)
                except (TypeError, json.JSONDecodeError) as exc:
                    raise GnaniProviderError(
                        "Gnani Timbre returned invalid JSON."
                    ) from exc
                event_type = message.get("type")
                if event_type == "error":
                    raise GnaniProviderError(
                        str(
                            message.get("message")
                            or message.get("error")
                            or "Gnani Timbre stream failed."
                        )
                    )
                if event_type == "complete":
                    return
                if event_type != "audio":
                    continue
                audio = _decode_audio_event(message)
                if audio is None:
                    continue
                data = (
                    message.get("data") if isinstance(message.get("data"), dict) else {}
                )
                yield {
                    "audio": audio,
                    "sequence": sequence,
                    "sample_rate": 48000,
                    "channels": 1,
                    "sample_width": 2,
                    "encoding": "linear_pcm",
                    "is_final": bool(message.get("is_final") or data.get("is_final")),
                }
                sequence += 1
            raise GnaniProviderError(
                "Gnani Timbre closed before confirming completion."
            )
    except asyncio.CancelledError:
        raise
    except (GnaniConfigurationError, GnaniProviderError):
        raise
    except (OSError, websockets.WebSocketException, asyncio.TimeoutError) as exc:
        raise GnaniProviderError(
            "Gnani Timbre realtime stream could not be reached."
        ) from exc
