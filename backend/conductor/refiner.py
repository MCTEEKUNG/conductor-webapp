"""OpenAI-backed Thai Gloss-to-Sentence refiner with safe offline fallback.

Reads ``OPENAI_API_KEY`` exclusively from the environment (never hardcoded).
"""
from __future__ import annotations

import json
import os
from typing import Any
import urllib.error
import urllib.request

DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_GEMINI_MODEL = "gemini-3-flash-preview"
GEMINI_FALLBACK_MODELS = ("gemini-3-flash-preview", "gemini-flash-lite-latest")
GEMINI_GENERATE_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

SYSTEM_PROMPT = (
    "คุณคือผู้เชี่ยวชาญภาษามือไทย (Thai Sign Language: TSL) ที่ทำหน้าที่แปลงลำดับคำภาษามือ (TSL Gloss) "
    "ให้เป็นประโยคภาษาไทยพูด/เขียนที่เป็นธรรมชาติ สุภาพ และตรงความหมายเดิม\n\n"
    "หลักไวยากรณ์ภาษามือไทยที่ต้องคำนึงถึง (ภาษามือไทยไม่ได้เรียงแบบ ประธาน-กริยา-กรรม เหมือนภาษาไทยพูด):\n"
    "1. โครงสร้าง หัวเรื่อง-คำอธิบาย (Topic-Comment): มักวางกรรมหรือหัวเรื่องไว้ข้างหน้า เช่น 'ข้าว กิน แล้ว' -> 'กินข้าวแล้วครับ/ค่ะ', 'โรงพยาบาล ไป' -> 'อยากไปโรงพยาบาลครับ/ค่ะ'\n"
    "2. คำบอกเวลามักอยู่ต้นประโยค: เช่น 'เมื่อวาน ฉัน ปวดหัว' -> 'เมื่อวานฉันปวดหัวครับ/ค่ะ', 'พรุ่งนี้ หมอ พบ' -> 'พรุ่งนี้จะไปพบหมอครับ/ค่ะ'\n"
    "3. คำปฏิเสธ (ไม่, ไม่มี, ไม่ได้) และคำถาม (อะไร, ไหน, เท่าไร, ทำไม, ใคร) มักอยู่ท้ายประโยค: "
    "เช่น 'เข้าใจ ไม่' -> 'ไม่เข้าใจครับ/ค่ะ', 'ห้องน้ำ ไหน' -> 'ห้องน้ำอยู่ที่ไหนครับ/ค่ะ', 'คุณ ชื่อ อะไร' -> 'คุณชื่ออะไรครับ/ค่ะ'\n"
    "4. ภาษามือไทยมักละคำเชื่อม (ที่, ซึ่ง, ว่า, จะ) และละประธานเมื่อเข้าใจจากบริบท ให้เติมคำเชื่อมให้เป็นธรรมชาติโดยห้ามแต่งเติมข้อเท็จจริงใหม่\n\n"
    "ตัวอย่างการแปลง:\n"
    "- ลำดับคำภาษามือ: สวัสดี | คุณ | ชื่อ | อะไร -> สวัสดีครับ คุณชื่ออะไรครับ\n"
    "- ลำดับคำภาษามือ: ฉัน | ปวดหัว | มาก | โรงพยาบาล | ไป -> ฉันปวดหัวมาก อยากไปโรงพยาบาลครับ\n"
    "- ลำดับคำภาษามือ: ห้องน้ำ | ไหน -> ห้องน้ำอยู่ที่ไหนครับ\n"
    "- ลำดับคำภาษามือ: ข้าว | กิน | ไม่ | หิว | ไม่ -> ยังไม่กินข้าวครับ ยังไม่หิว\n"
    "- ลำดับคำภาษามือ: เมื่อวาน | นอน | ไม่ | ได้ -> เมื่อวานนอนไม่หลับครับ\n\n"
    "กฎเอาต์พุต: ตอบกลับเฉพาะประโยคภาษาไทยที่เรียบเรียงแล้ว 1 ประโยคเท่านั้น ห้ามใส่คำอธิบายหรือเครื่องหมายคำพูด"
)


def available() -> bool:
    return bool(
        os.environ.get("OPENAI_API_KEY", "").strip()
        or os.environ.get("GEMINI_API_KEY", "").strip()
        or os.environ.get("GOOGLE_API_KEY", "").strip()
    )


def _call_openai(
    api_key: str,
    user_msg: str,
    *,
    timeout_s: float,
) -> tuple[str, str]:
    model = os.environ.get("OPENAI_MODEL", DEFAULT_OPENAI_MODEL).strip() or DEFAULT_OPENAI_MODEL
    base_url = os.environ.get("OPENAI_BASE_URL", "").strip().rstrip("/")
    url = f"{base_url}/chat/completions" if base_url else DEFAULT_OPENAI_CHAT_URL
    body = json.dumps(
        {
            "model": model,
            "temperature": 0.2,
            "max_tokens": 120,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
        },
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    text = (
        payload.get("choices", [{}])[0]
        .get("message", {})
        .get("content", "")
        .strip()
    )
    if not text:
        raise ValueError("Empty LLM response")
    return text, model


def _call_gemini(
    api_key: str,
    user_msg: str,
    *,
    timeout_s: float,
) -> tuple[str, str]:
    configured = os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    candidates: list[str] = [configured]
    for fb in GEMINI_FALLBACK_MODELS:
        if fb not in candidates:
            candidates.append(fb)
    body = json.dumps(
        {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
            "generationConfig": {
                "temperature": 0.2,
                "maxOutputTokens": 200,
                "thinkingConfig": {"thinkingLevel": "MINIMAL"},
            },
        },
        ensure_ascii=False,
    ).encode("utf-8")
    last_exc: Exception | None = None
    for model in candidates:
        url = GEMINI_GENERATE_URL.format(model=model) + f"?key={api_key}"
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            parts = (
                payload.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [])
            )
            text = "".join(str(p.get("text", "")) for p in parts).strip()
            if not text:
                raise ValueError("Empty Gemini response")
            return text, model
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in (404, 429, 500, 503):
                continue
            raise
    if last_exc is not None:
        raise last_exc
    raise ValueError("No Gemini model succeeded")


def refine_glosses(
    glosses: list[str],
    *,
    context: str | None = None,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    cleaned = [g.strip() for g in glosses if isinstance(g, str) and g.strip()]
    if not cleaned:
        raise ValueError("ต้องมีคำภาษามืออย่างน้อย 1 คำ")

    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    gemini_key = (
        os.environ.get("GEMINI_API_KEY", "").strip()
        or os.environ.get("GOOGLE_API_KEY", "").strip()
    )
    if not openai_key and not gemini_key:
        return {
            "text": " ".join(cleaned),
            "glosses": cleaned,
            "llm_used": False,
            "model": None,
            "note": "ยังไม่ได้ตั้งค่า OPENAI_API_KEY หรือ GEMINI_API_KEY จึงแสดงคำเรียงต่อกันโดยตรง",
        }

    user_msg = f"ลำดับคำภาษามือ: {' | '.join(cleaned)}"
    if context and context.strip():
        user_msg = f"บริบทก่อนหน้า: {context.strip()}\n{user_msg}"

    errors: list[str] = []
    # Prefer Gemini if GEMINI_API_KEY is explicitly set, or fall back between providers seamlessly
    providers: list[tuple[str, str]] = []
    if gemini_key:
        providers.append(("gemini", gemini_key))
    if openai_key:
        providers.append(("openai", openai_key))

    for prov, key in providers:
        try:
            if prov == "gemini":
                text, model = _call_gemini(key, user_msg, timeout_s=timeout_s)
            else:
                text, model = _call_openai(key, user_msg, timeout_s=timeout_s)
            return {
                "text": text,
                "glosses": cleaned,
                "llm_used": True,
                "provider": prov,
                "model": model,
            }
        except urllib.error.HTTPError as exc:
            errors.append(f"{prov}:HTTP_{exc.code}")
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as exc:
            errors.append(f"{prov}:{type(exc).__name__}")

    return {
        "text": " ".join(cleaned),
        "glosses": cleaned,
        "llm_used": False,
        "model": None,
        "note": f"เรียก LLM ไม่สำเร็จ ({', '.join(errors)}) จึงแสดงคำเรียงต่อกันชั่วคราว",
    }
