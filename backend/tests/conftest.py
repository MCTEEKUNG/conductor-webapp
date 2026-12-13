"""Backend test isolation.

`conductor.app` loads the repo `.env` at import time (test collection runs before PYTEST_CURRENT_TEST is set),
which puts real LLM keys into the environment. Blank them for every test so no test can reach a paid external API;
tests that need a key set a fake one and mock `urllib.request.urlopen`.
"""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _no_real_llm_keys(monkeypatch):
    for key in ("OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.setenv(key, "")
