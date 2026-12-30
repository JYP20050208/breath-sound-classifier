# -*- coding: utf-8 -*-
import requests

from conftest import upload, wav_bytes
from core.advice import DISCLAIMER, AdviceService


class _FakeResp:
    def __init__(self, text, status=200):
        self.text = text
        self.status = status

    def raise_for_status(self):
        if self.status >= 400:
            raise requests.HTTPError(f"HTTP {self.status}")

    def json(self):
        return {"choices": [{"message": {"content": self.text}}]}


def test_retrieve_relevant_entries_by_class():
    svc = AdviceService(api_key="")
    cough_ids = [r["id"] for r in svc.retrieve("cough")]
    snore_ids = [r["id"] for r in svc.retrieve("snore")]
    assert set(cough_ids) & {"K1", "K2"}
    assert set(snore_ids) & {"K3", "K4"}
    assert all(r["score"] > 0 for r in svc.retrieve("breath_normal"))


def test_rule_fallback_without_key():
    svc = AdviceService(api_key="")
    out = svc.generate("cough", 0.9)
    assert out["source"] == "rule"
    assert out["llm_status"] == "no_api_key"
    assert DISCLAIMER in out["advice"]
    assert out["references"]


def test_llm_success_appends_disclaimer(monkeypatch):
    svc = AdviceService(api_key="test-key", base_url="https://example.invalid")
    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured.update(url=url, headers=headers, body=json)
        return _FakeResp("1. 保持室内湿度 50%~60% [K1]\n2. 少量多次喝温水 [K1]\n3. 持续不缓解请就医 [K2]")

    monkeypatch.setattr(requests, "post", fake_post)
    out = svc.generate("cough", 0.9)
    assert out["source"] == "llm"
    assert out["llm_status"] == "ok"
    assert DISCLAIMER in out["advice"]
    assert captured["url"] == "https://example.invalid/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer test-key"
    user_msg = captured["body"]["messages"][1]["content"]
    assert "[K1]" in user_msg  # 检索片段作为上下文传入
    assert "确诊为" not in user_msg  # 只传分类结果与置信度


def test_llm_output_guardrail_blocks_diagnosis(monkeypatch):
    svc = AdviceService(api_key="k")
    monkeypatch.setattr(requests, "post",
                        lambda *a, **k: _FakeResp("孩子确诊为哮喘，建议立即用药。"))
    out = svc.generate("cough", 0.9)
    assert out["source"] == "rule"
    assert out["llm_status"].startswith("guardrail_blocked")
    assert "确诊" not in out["advice"]
    assert DISCLAIMER in out["advice"]


def test_llm_http_error_falls_back_to_rule(monkeypatch):
    svc = AdviceService(api_key="k")
    monkeypatch.setattr(requests, "post", lambda *a, **k: _FakeResp("", status=500))
    out = svc.generate("snore", 0.8)
    assert out["source"] == "rule"
    assert out["llm_status"].startswith("llm_error")


def test_llm_timeout_falls_back_to_rule(monkeypatch):
    svc = AdviceService(api_key="k")

    def boom(*a, **k):
        raise requests.Timeout("timed out")

    monkeypatch.setattr(requests, "post", boom)
    out = svc.generate("breath_normal", 0.95)
    assert out["source"] == "rule"
    assert out["llm_status"] == "llm_error:Timeout"


def test_advice_endpoint_with_record(client):
    rec = client.post("/predict", **upload(wav_bytes(5.0))).get_json()
    r = client.post("/advice", json={"record_id": rec["record_id"]})
    assert r.status_code == 200
    j = r.get_json()
    assert j["prediction"] == rec["prediction"]
    assert j["source"] == "rule"
    assert DISCLAIMER in j["advice"]
    assert j["references"]
    assert j["request_id"] == r.headers["X-Request-Id"]


def test_advice_endpoint_stateless_and_validation(client):
    r = client.post("/advice", json={"prediction": "snore", "confidence": 0.8})
    assert r.status_code == 200
    assert r.get_json()["prediction"] == "snore"

    assert client.post("/advice", json={"record_id": "nope"}).status_code == 404
    assert client.post("/advice", json={"prediction": "foo"}).status_code == 400
    assert client.post("/advice", json={"prediction": "cough", "confidence": "x"}).status_code == 400
    assert client.post("/advice", data="x", content_type="application/json").status_code == 400
