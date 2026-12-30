# -*- coding: utf-8 -*-
"""健康调护建议模块：轻量 RAG（TF-IDF 检索小知识库）+ 大模型 API + 输出护栏。

未配置 API key 或调用失败时回退到规则模板；无论哪条路径都附带检索来源与固定免责声明。
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_KB = BASE_DIR / "knowledge" / "pediatric_breath_care.json"

DISCLAIMER = "以上内容仅供健康参考，不构成医疗诊断，不能替代医生面诊；如症状持续或加重请及时就医。"
SYSTEM_PROMPT = (
    "你是儿童呼吸健康科普助手，不是医生。请严格基于提供的知识片段，给出 3 条温和、可执行的中医调护与居家护理建议，"
    "每条不超过 40 字，总字数不超过 120 字；每条末尾用方括号标注引用编号（如 [K1]）。"
    "禁止下诊断、禁止推荐处方药或中成药、禁止制造恐慌；结尾附一句就医提醒。"
)
BANNED_PATTERNS = ["确诊", "诊断为", "患有", "肯定是", "就是得了", "治愈率"]
QUERY_HINTS = {
    "cough": "咳嗽 护理 就医 危险信号 中医 调护",
    "snore": "打鼾 侧卧 呼吸暂停 就医 危险信号 中医 调护",
    "breath_normal": "正常呼吸 日常护理 环境 鼻腔",
}
CLASS_NAMES = {"cough": "咳嗽", "snore": "打鼾", "breath_normal": "正常呼吸"}


class AdviceService:
    def __init__(self, knowledge_path=None, api_key: str | None = None,
                 base_url: str | None = None, model: str | None = None, timeout: float = 15.0):
        path = Path(knowledge_path or DEFAULT_KB)
        self.entries = json.loads(path.read_text("utf-8"))
        self._by_id = {e["id"]: e for e in self.entries}
        docs = [f"{e['title']} {' '.join(e['tags'])} {e['text']}" for e in self.entries]
        self._vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3))
        self._matrix = self._vectorizer.fit_transform(docs)
        self.api_key = api_key if api_key is not None else (
            os.environ.get("BREATH_LLM_API_KEY") or os.environ.get("LLM_API_KEY") or "")
        self.base_url = (base_url or os.environ.get("BREATH_LLM_BASE_URL") or "https://api.deepseek.com").rstrip("/")
        self.model = model or os.environ.get("BREATH_LLM_MODEL") or "deepseek-chat"
        self.timeout = timeout

    def retrieve(self, prediction: str, k: int = 3) -> list[dict]:
        query = QUERY_HINTS.get(prediction, str(prediction))
        q = self._vectorizer.transform([query])
        sims = cosine_similarity(q, self._matrix)[0]
        mask = np.array([prediction in e["tags"] for e in self.entries])
        if mask.any():
            sims = np.where(mask, sims, -1.0)
        order = np.argsort(sims)[::-1][:k]
        return [{
            "id": self.entries[i]["id"],
            "title": self.entries[i]["title"],
            "text": self.entries[i]["text"],
            "source": self.entries[i]["source"],
            "score": round(float(sims[i]), 4),
        } for i in order if sims[i] > 0]

    def _rule_advice(self, prediction: str, confidence: float, refs: list[dict]) -> str:
        title = CLASS_NAMES.get(prediction, prediction)
        conf = f"（置信度 {confidence:.0%}）" if confidence else ""
        lines = [f"检测结果：{title}{conf}。"]
        picked = [r for r in refs if r["id"] != "K9"][:3]
        for r in picked:
            lines.append(f"· {r['text']} [{r['id']}]")
        return "\n".join(lines)

    def _call_llm(self, prediction: str, confidence: float, low_confidence: bool, refs: list[dict]):
        if not self.api_key:
            return None, "no_api_key"
        import requests

        ref_text = "\n".join(f"[{r['id']}] {r['title']}：{r['text']}" for r in refs)
        user_msg = (
            f"分类结果：{CLASS_NAMES.get(prediction, prediction)}（{prediction}），置信度 {confidence:.0%}，"
            f"{'置信度偏低，请提示结果仅供参考并建议复查' if low_confidence else '置信度正常'}。\n"
            f"知识片段：\n{ref_text}"
        )
        try:
            resp = requests.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                    "temperature": 0.3,
                    "max_tokens": 300,
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            return None, f"llm_error:{type(e).__name__}"
        text = text[:400]
        if not text:
            return None, "empty_output"
        for pattern in BANNED_PATTERNS:
            if pattern in text:
                return None, f"guardrail_blocked:{pattern}"
        return text, "ok"

    def generate(self, prediction: str, confidence: float, low_confidence: bool = False) -> dict:
        refs = self.retrieve(prediction)
        llm_text, status = self._call_llm(prediction, confidence, low_confidence, refs)
        if llm_text:
            advice_text = f"{llm_text}\n\n{DISCLAIMER}"
            source = "llm"
        else:
            advice_text = f"{self._rule_advice(prediction, confidence, refs)}\n\n{DISCLAIMER}"
            source = "rule"
        return {
            "prediction": prediction,
            "confidence": confidence,
            "advice": advice_text,
            "source": source,
            "llm_status": status,
            "disclaimer": DISCLAIMER,
            "references": [{k: r[k] for k in ("id", "title", "source", "score")} for r in refs],
        }


def contains_banned(text: str) -> bool:
    return any(re.search(p, text) for p in BANNED_PATTERNS)
