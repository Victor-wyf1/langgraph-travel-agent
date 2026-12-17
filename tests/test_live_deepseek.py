"""Verification that production default requires real DEEPSEEK_API_KEY (no silent fake fallback),
plus an end-to-end live DeepSeek cloud API test that runs automatically once .env is populated.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from dotenv import load_dotenv
from fastapi.testclient import TestClient

from travel.app import make_app
from travel.catalog import ZONE

load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
LIVE_KEY = (os.getenv("DEEPSEEK_API_KEY") or "").strip()


class LiveDeepSeekTest(unittest.TestCase):
    def test_no_fake_fallback_when_api_key_missing(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        db = Path(temp.name) / "no_key.sqlite3"
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "", "OPENAI_API_KEY": ""}, clear=False):
            with patch("travel.llm.load_dotenv", return_value=False):
                with TestClient(make_app(db)) as client:
                    client.get("/api/session")
                    res = client.post("/api/intake", json={"text": "两大两小，周六去"})
                    self.assertEqual(res.status_code, 503)
                    self.assertIn("DEEPSEEK_API_KEY", res.json()["detail"])

    @unittest.skipUnless(LIVE_KEY, "填入 .env 中的 DEEPSEEK_API_KEY 后自动运行真实 DeepSeek 云端全链路测试")
    def test_real_deepseek_end_to_end_multi_agent_flow(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        db = Path(temp.name) / "live.sqlite3"
        day = str(datetime.now(ZONE).date() + timedelta(days=12))
        with TestClient(make_app(db)) as client:
            client.get("/api/session")
            consult = client.post("/api/intake", json={"text": "酒店可以免费退订吗？"}).json()
            self.assertEqual(consult["intent"], "consult")
            self.assertIn("18:00", consult["message"])

            # Multi-turn clarify -> resume -> parallel 3-Agent DeepSeek tool calling
            turn1 = client.post(
                "/api/chat",
                json={"text": f"我们两大两小，{day}出发，预算1800元，上午没票下午也行"},
            ).json()
            self.assertEqual(turn1["stage"], "awaiting_clarification")

            turn2 = client.post(
                f"/api/trips/{turn1['id']}/resume",
                json={"text": "两个孩子分别是7岁和9岁"},
            ).json()
            self.assertEqual(turn2["stage"], "awaiting_confirmation")
            self.assertTrue(turn2["plans"])
            self.assertGreater(turn2["token_usage"]["total_tokens"], 0)
