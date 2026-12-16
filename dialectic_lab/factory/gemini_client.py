"""Thread-safe, free-tier-resilient batched Gemini JSON client with multi-model round-robin & backoff."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import requests

ENV_PATH = Path("/Users/jun/code/agy/.env")

# Live Gemini 3.x Flash models on the user's key — round-robin across separate free-tier quota buckets.
MODEL_CASCADE = [
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
]


def load_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("GEMINI_API_KEY="):
                return line.split("=", 1)[1].strip().strip("\"'")
    raise RuntimeError("GEMINI_API_KEY not found in environment or /Users/jun/code/agy/.env")


class GeminiBatchClient:
    """Thread-safe Gemini JSON client that load-balances across models and auto-recovers from 429/404."""

    def __init__(self, models: list[str] | None = None, min_interval_per_model: float = 2.0):
        self.api_key = load_api_key()
        self.models = list(models or MODEL_CASCADE)
        self._lock = threading.Lock()
        self._rr = 0
        self.exhausted_until: dict[str, float] = {}
        self.last_call_by_model: dict[str, float] = {}
        self.min_interval_per_model = min_interval_per_model
        self.total_calls = 0

    def _acquire_model(self) -> str:
        while True:
            wait_s = 0.0
            with self._lock:
                now = time.time()
                n = len(self.models)
                for offset in range(n):
                    idx = (self._rr + offset) % n
                    m = self.models[idx]
                    cool_until = self.exhausted_until.get(m, 0.0)
                    pace_until = self.last_call_by_model.get(m, 0.0) + self.min_interval_per_model
                    if now >= max(cool_until, pace_until):
                        self._rr = (idx + 1) % n
                        self.last_call_by_model[m] = now
                        return m
                soonest = min(
                    max(
                        self.exhausted_until.get(m, 0.0),
                        self.last_call_by_model.get(m, 0.0) + self.min_interval_per_model,
                    )
                    for m in self.models
                )
                wait_s = max(0.5, soonest - now)
            time.sleep(min(wait_s, 15.0))

    def _cooldown(self, model: str, seconds: float, reason: str) -> None:
        with self._lock:
            self.exhausted_until[model] = max(self.exhausted_until.get(model, 0.0), time.time() + seconds)
        print(f"  [{reason}] {model} cooling down {seconds:.0f}s", flush=True)

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: dict[str, Any],
        temperature: float = 0.75,
        max_output_tokens: int = 8192,
        max_attempts: int = 12,
    ) -> dict[str, Any]:
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_output_tokens,
                "responseMimeType": "application/json",
                "responseSchema": response_schema,
            },
        }
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }

        last_err = ""
        for attempt in range(1, max_attempts + 1):
            model = self._acquire_model()
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=120)
                with self._lock:
                    self.total_calls += 1
            except requests.RequestException as exc:
                last_err = f"network error on {model}: {exc}"
                time.sleep(min(15, 2 * attempt))
                continue

            if resp.status_code == 200:
                data = resp.json()
                cands = data.get("candidates") or []
                if not cands:
                    last_err = f"empty candidates on {model}: {str(data)[:200]}"
                    time.sleep(1.5)
                    continue
                parts = cands[0].get("content", {}).get("parts", [])
                raw_text = "".join(p.get("text", "") for p in parts).strip()
                try:
                    return json.loads(raw_text)
                except json.JSONDecodeError as exc:
                    last_err = f"JSON parse error on {model}: {exc} | snippet={raw_text[:160]}"
                    time.sleep(1.5)
                    continue

            body = resp.text[:240]
            last_err = f"HTTP {resp.status_code} on {model}: {body}"
            if resp.status_code == 429:
                cooldown = 65.0 if ("per day" not in body.lower() and "daily" not in body.lower()) else 600.0
                self._cooldown(model, cooldown, "429")
                continue
            if resp.status_code in (400, 404):
                self._cooldown(model, 3600.0, str(resp.status_code))
                continue
            if resp.status_code in (500, 502, 503, 504):
                time.sleep(min(20, 2 * attempt))
                continue

            time.sleep(2)

        raise RuntimeError(f"GeminiBatchClient failed after {max_attempts} attempts. Last error: {last_err}")
