from __future__ import annotations

from collections import deque
import contextlib
from datetime import datetime
import html
import io
import json
from pathlib import Path
from queue import Empty, Queue
import re
import threading
import time
import traceback
from typing import Any
from urllib.parse import urlparse

import streamlit as st
import streamlit.components.v1 as components

from debate_runner import DebateRunResult, run_debate


st.set_page_config(page_title="Local Debate Researcher", layout="wide", initial_sidebar_state="collapsed")

MAX_LOG_LINES = 120
MAX_SOURCES_PER_AGENT = 8

SOURCE_BLOCK_PATTERN = re.compile(
    r"(?m)^\d+\.\s+(?P<title>.+?)\nURL:\s+(?P<url>https?://\S+)\nSnippet:\s+(?P<snippet>.*?)(?=\n\d+\.\s+|\Z)",
    re.DOTALL,
)
MARKDOWN_LINK_PATTERN = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")
VERDICT_PATTERN = re.compile(
    r"(?ims)^(?:#+\s*)?(?:Final Judge Verdict|Final Verdict|Investment Stance|Recommendation|Verdict)\s*\n+(.+?)(?=\n(?:#+\s*|\*\*|[A-Z][^\n]{0,80}:)|\Z)"
)
CONFIDENCE_PATTERN = re.compile(
    r"(?ims)^(?:#+\s*)?(?:Confidence|Confidence Level)\s*\n+(.+?)(?=\n(?:#+\s*|\*\*|[A-Z][^\n]{0,80}:)|\Z)"
)
CONFIDENCE_SCORE_PATTERN = re.compile(
    r"(?ims)^(?:#+\s*)?(?:Confidence Score)\s*\n+(.+?)(?=\n(?:#+\s*|\*\*|[A-Z][^\n]{0,80}:)|\Z)"
)
INLINE_VERDICT_PATTERN = re.compile(
    r"(?im)^(?:#+\s*)?(?:Final Judge Verdict|Final Verdict|Investment Stance|Recommendation|Verdict)\s*[:\-]\s*(.+)$"
)
INLINE_CONFIDENCE_PATTERN = re.compile(
    r"(?im)^(?:#+\s*)?(?:Confidence|Confidence Level)\s*[:\-]\s*(.+)$"
)
INLINE_CONFIDENCE_SCORE_PATTERN = re.compile(
    r"(?im)^(?:#+\s*)?(?:Confidence Score)\s*[:\-]\s*(.+)$"
)
SCRATCHPAD_PREFIXES = ("thought:", "action:", "action input:", "observation:")


def _initial_agent_state(title: str) -> dict[str, Any]:
    return {
        "title": title,
        "status": "idle",
        "output": "",
        "logs": deque(maxlen=MAX_LOG_LINES),
        "tool_outputs": deque(maxlen=20),
        "sources": deque(maxlen=MAX_SOURCES_PER_AGENT),
        "source_urls": set(),
    }


def _initial_ui_state() -> dict[str, Any]:
    return {
        "meta": {},
        "console": deque(maxlen=600),
        "timeline": deque(maxlen=160),
        "error": "",
        "report_path": "",
        "report_text": "",
        "agents": {
            "bull": _initial_agent_state("Bull"),
            "judge": _initial_agent_state("Judge"),
            "bear": _initial_agent_state("Bear"),
        },
    }


class QueueWriter(io.TextIOBase):
    def __init__(self, event_queue: Queue[dict[str, Any]]):
        self.event_queue = event_queue

    def write(self, text: str) -> int:
        if text and text.strip():
            self.event_queue.put({"type": "console", "text": text})
        return len(text)

    def flush(self) -> None:
        return None


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 100%;
            padding-top: 1rem;
            padding-left: 1.2rem;
            padding-right: 1.2rem;
            padding-bottom: 2rem;
        }
        section[data-testid="stSidebar"] {
            width: 280px !important;
            min-width: 280px !important;
        }
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(18, 89, 138, 0.12), transparent 28%),
                radial-gradient(circle at top right, rgba(0, 143, 93, 0.10), transparent 24%),
                linear-gradient(180deg, #f4f7fb 0%, #eef3f8 100%);
        }
        .app-shell {
            background: rgba(255, 255, 255, 0.82);
            border: 1px solid rgba(15, 23, 42, 0.08);
            border-radius: 24px;
            padding: 1.25rem 1.4rem;
            box-shadow: 0 16px 48px rgba(15, 23, 42, 0.08);
            backdrop-filter: blur(12px);
            margin-bottom: 1rem;
        }
        .hero-title {
            font-size: 2.2rem;
            font-weight: 750;
            letter-spacing: -0.04em;
            color: #0f172a;
            margin: 0;
        }
        .hero-subtitle {
            color: #475569;
            margin-top: 0.35rem;
            margin-bottom: 0;
            font-size: 1rem;
        }
        .agent-card {
            background: rgba(255, 255, 255, 0.92);
            border: 1px solid rgba(15, 23, 42, 0.08);
            border-radius: 22px;
            padding: 1rem;
            min-height: 100%;
            box-shadow: 0 12px 32px rgba(15, 23, 42, 0.06);
        }
        .agent-card.bull {
            border-top: 4px solid #0f9d58;
        }
        .agent-card.judge {
            border-top: 4px solid #2563eb;
        }
        .agent-card.bear {
            border-top: 4px solid #dc2626;
        }
        .agent-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            margin-bottom: 0.75rem;
        }
        .agent-title {
            font-size: 1.65rem;
            font-weight: 760;
            color: #111827;
            margin: 0;
        }
        .status-pill {
            display: inline-flex;
            align-items: center;
            border-radius: 999px;
            padding: 0.3rem 0.72rem;
            font-size: 0.82rem;
            font-weight: 700;
            letter-spacing: 0.01em;
            text-transform: capitalize;
            border: 1px solid transparent;
        }
        .status-idle {
            color: #475569;
            background: #eef2f7;
            border-color: #dbe3ee;
        }
        .status-running {
            color: #9a3412;
            background: #ffedd5;
            border-color: #fdba74;
        }
        .status-completed {
            color: #166534;
            background: #dcfce7;
            border-color: #86efac;
        }
        .status-failed {
            color: #991b1b;
            background: #fee2e2;
            border-color: #fca5a5;
        }
        .section-label {
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #64748b;
            font-weight: 700;
            margin: 0.95rem 0 0.4rem;
        }
        .meta-card {
            background: rgba(15, 23, 42, 0.03);
            border: 1px solid rgba(15, 23, 42, 0.06);
            border-radius: 18px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.9rem;
        }
        .meta-label {
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #64748b;
            font-weight: 700;
            margin-bottom: 0.2rem;
        }
        .meta-value {
            color: #0f172a;
            font-size: 0.98rem;
            font-weight: 650;
            word-break: break-word;
        }
        .source-card {
            display: block;
            text-decoration: none;
            background: linear-gradient(180deg, rgba(255, 255, 255, 0.97), rgba(248, 250, 252, 0.97));
            border: 1px solid rgba(15, 23, 42, 0.08);
            border-radius: 16px;
            padding: 0.85rem 0.95rem;
            margin-bottom: 0.7rem;
            box-shadow: 0 8px 20px rgba(15, 23, 42, 0.05);
        }
        .source-card:hover {
            border-color: rgba(37, 99, 235, 0.34);
            box-shadow: 0 12px 24px rgba(37, 99, 235, 0.10);
        }
        .source-domain {
            color: #2563eb;
            font-size: 0.76rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-bottom: 0.24rem;
        }
        .source-title {
            color: #0f172a;
            font-weight: 720;
            margin-bottom: 0.3rem;
            line-height: 1.35;
        }
        .source-snippet {
            color: #475569;
            font-size: 0.92rem;
            line-height: 1.45;
        }
        .panel-card {
            background: rgba(255, 255, 255, 0.88);
            border: 1px solid rgba(15, 23, 42, 0.08);
            border-radius: 22px;
            padding: 1rem 1.1rem;
            box-shadow: 0 12px 32px rgba(15, 23, 42, 0.05);
            margin-top: 1rem;
        }
        .progress-card, .verdict-card {
            background: rgba(255, 255, 255, 0.92);
            border: 1px solid rgba(15, 23, 42, 0.08);
            border-radius: 20px;
            padding: 1rem 1.1rem;
            box-shadow: 0 12px 30px rgba(15, 23, 42, 0.05);
            margin-bottom: 0.9rem;
        }
        .progress-name {
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #64748b;
            font-weight: 800;
            margin-bottom: 0.35rem;
        }
        .progress-value {
            color: #0f172a;
            font-size: 1.05rem;
            font-weight: 720;
        }
        .verdict-label {
            color: #64748b;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-size: 0.8rem;
            font-weight: 800;
            margin-bottom: 0.45rem;
        }
        .verdict-value {
            color: #0f172a;
            font-size: 2.45rem;
            line-height: 1.2;
            font-weight: 800;
            letter-spacing: -0.03em;
            margin-bottom: 0.5rem;
            text-align: center;
        }
        .verdict-detail {
            color: #475569;
            font-size: 0.96rem;
            line-height: 1.5;
            text-align: center;
        }
        .verdict-card {
            padding: 1.35rem 1.4rem;
            background:
                radial-gradient(circle at top left, rgba(37, 99, 235, 0.14), transparent 32%),
                linear-gradient(180deg, rgba(255,255,255,0.97), rgba(248,250,252,0.95));
        }
        .verdict-label {
            text-align: center;
        }
        .verdict-score {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            min-width: 110px;
            padding: 0.45rem 0.9rem;
            border-radius: 999px;
            background: #dbeafe;
            color: #1d4ed8;
            font-size: 1rem;
            font-weight: 800;
            letter-spacing: 0.02em;
            margin: 0.2rem auto 0.75rem;
        }
        .conflict-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
            gap: 0.9rem;
        }
        .thinking-card {
            background: rgba(255, 255, 255, 0.92);
            border: 1px solid rgba(37, 99, 235, 0.12);
            border-radius: 18px;
            padding: 0.9rem 1rem;
            box-shadow: 0 10px 24px rgba(37, 99, 235, 0.08);
            margin-bottom: 0.8rem;
        }
        .thinking-row {
            display: grid;
            grid-template-columns: 78px 1fr;
            gap: 0.7rem;
            align-items: start;
            padding: 0.45rem 0;
            border-bottom: 1px solid rgba(15, 23, 42, 0.06);
        }
        .thinking-row:last-child {
            border-bottom: none;
        }
        .thinking-time {
            color: #64748b;
            font-size: 0.78rem;
            font-weight: 700;
        }
        .thinking-text {
            color: #0f172a;
            font-size: 0.94rem;
            line-height: 1.45;
        }
        .quality-badge {
            display: inline-flex;
            align-items: center;
            border-radius: 999px;
            padding: 0.16rem 0.5rem;
            font-size: 0.7rem;
            font-weight: 800;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            margin-left: 0.35rem;
        }
        .quality-primary {
            color: #1d4ed8;
            background: #dbeafe;
        }
        .quality-research {
            color: #166534;
            background: #dcfce7;
        }
        .quality-news {
            color: #9a3412;
            background: #ffedd5;
        }
        .quality-blog {
            color: #6b21a8;
            background: #f3e8ff;
        }
        .quality-other {
            color: #334155;
            background: #e2e8f0;
        }
        .history-card {
            background: rgba(255, 255, 255, 0.8);
            border: 1px solid rgba(15, 23, 42, 0.08);
            border-radius: 16px;
            padding: 0.85rem 0.9rem;
            margin-bottom: 0.75rem;
        }
        .history-topic {
            color: #0f172a;
            font-size: 0.95rem;
            font-weight: 680;
            line-height: 1.35;
            margin-bottom: 0.3rem;
        }
        .history-meta {
            color: #64748b;
            font-size: 0.82rem;
        }
        .timeline-card, .conflict-card {
            background: rgba(255, 255, 255, 0.92);
            border: 1px solid rgba(15, 23, 42, 0.08);
            border-radius: 18px;
            padding: 0.9rem 1rem;
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.05);
            margin-bottom: 0.8rem;
        }
        .timeline-row {
            display: grid;
            grid-template-columns: 72px 86px 1fr;
            gap: 0.7rem;
            align-items: start;
            padding: 0.5rem 0;
            border-bottom: 1px solid rgba(15, 23, 42, 0.06);
        }
        .timeline-row:last-child {
            border-bottom: none;
        }
        .timeline-time {
            color: #64748b;
            font-size: 0.8rem;
            font-weight: 700;
        }
        .timeline-agent {
            color: #0f172a;
            font-size: 0.78rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }
        .timeline-event {
            color: #334155;
            font-size: 0.94rem;
            line-height: 1.45;
        }
        .conflict-label {
            color: #991b1b;
            font-size: 0.76rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-bottom: 0.5rem;
        }
        .conflict-side {
            color: #0f172a;
            font-size: 0.92rem;
            line-height: 1.45;
            margin-bottom: 0.45rem;
        }
        .panel-note {
            color: #64748b;
            font-size: 0.88rem;
            margin-top: 0.35rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _parse_source_blocks(text: str) -> list[dict[str, str]]:
    sources: list[dict[str, str]] = []
    for match in SOURCE_BLOCK_PATTERN.finditer(text):
        sources.append(
            {
                "title": match.group("title").strip(),
                "url": match.group("url").strip(),
                "snippet": " ".join(match.group("snippet").strip().split()),
            }
        )
    return sources


def _extract_report_links(text: str) -> list[dict[str, str]]:
    seen: set[str] = set()
    links: list[dict[str, str]] = []
    for label, url in MARKDOWN_LINK_PATTERN.findall(text):
        if url in seen:
            continue
        seen.add(url)
        links.append({"title": label.strip(), "url": url.strip(), "snippet": ""})
    return links


def _strip_markdown_emphasis(text: str) -> str:
    cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    cleaned = re.sub(r"__(.*?)__", r"\1", cleaned)
    cleaned = cleaned.replace("`", "")
    return " ".join(cleaned.split()).strip()


def _source_domain(url: str) -> str:
    return urlparse(url).netloc.replace("www.", "") or "source"


def _source_quality(domain: str) -> tuple[str, str]:
    lowered = domain.lower()
    if any(token in lowered for token in ("sec.gov", "tatamotors.com", ".gov", ".org")):
        return "Primary", "quality-primary"
    if any(token in lowered for token in ("arxiv.org", "ssrn.com", "nature.com", "ieee.org", "isaca.org")):
        return "Research", "quality-research"
    if any(token in lowered for token in ("reuters.com", "bloomberg.com", "ft.com", "economictimes", "moneycontrol")):
        return "News", "quality-news"
    if any(token in lowered for token in ("medium.com", "substack.com", "blog", "linkedin.com")):
        return "Blog", "quality-blog"
    return "Source", "quality-other"


def _source_type(source: dict[str, str]) -> str:
    domain = _source_domain(source["url"]).lower()
    url = source["url"].lower()
    title = source["title"].lower()
    if any(token in domain for token in ("moneycontrol", "investing.com", "tijorifinance", "screener")):
        return "Financial"
    if url.endswith(".pdf") or "annual-report" in url or "investors" in url or "report" in title:
        return "Report"
    if any(token in domain for token in ("reuters", "bloomberg", "economictimes", "prnewswire", "news")):
        return "News"
    if any(token in domain for token in ("arxiv", "nature", "ieee", "isaca", "ssrn")):
        return "Research"
    return "Analysis"


def _source_confidence(source_type: str) -> str:
    if source_type in {"Report", "Research"}:
        return "High"
    if source_type == "Financial":
        return "Medium"
    if source_type == "News":
        return "Medium"
    if source_type in {"Blog", "Analysis"}:
        return "Low"
    return "Medium"


def _record_sources(agent_state: dict[str, Any], text: str) -> None:
    for source in _parse_source_blocks(text):
        if source["url"] in agent_state["source_urls"]:
            continue
        agent_state["source_urls"].add(source["url"])
        agent_state["sources"].append(source)


def _extract_verdict(report_text: str) -> dict[str, str]:
    if not report_text.strip():
        return {"headline": "", "confidence": "", "confidence_score": "", "summary": ""}

    verdict_match = VERDICT_PATTERN.search(report_text)
    confidence_match = CONFIDENCE_PATTERN.search(report_text)
    confidence_score_match = CONFIDENCE_SCORE_PATTERN.search(report_text)
    inline_verdict_match = INLINE_VERDICT_PATTERN.search(report_text)
    inline_confidence_match = INLINE_CONFIDENCE_PATTERN.search(report_text)
    inline_confidence_score_match = INLINE_CONFIDENCE_SCORE_PATTERN.search(report_text)

    verdict_text = verdict_match.group(1).strip() if verdict_match else ""
    confidence_text = confidence_match.group(1).strip() if confidence_match else ""
    confidence_score_text = confidence_score_match.group(1).strip() if confidence_score_match else ""

    if not verdict_text and inline_verdict_match:
        verdict_text = inline_verdict_match.group(1).strip()
    if not confidence_text and inline_confidence_match:
        confidence_text = inline_confidence_match.group(1).strip()
    if not confidence_score_text and inline_confidence_score_match:
        confidence_score_text = inline_confidence_score_match.group(1).strip()

    if not verdict_text:
        compact = re.search(r"(?im)^\s*(buy|hold|avoid)\s*$", report_text)
        verdict_text = compact.group(1).title() if compact else "Preliminary Signal"

    score_match = re.search(r"\b(\d{1,3})\s*%", confidence_score_text or confidence_text)
    confidence_score = f"{score_match.group(1)}%" if score_match else ""
    first_line = next((_strip_markdown_emphasis(line.strip(" -*")) for line in verdict_text.splitlines() if line.strip()), "")
    remaining = [_strip_markdown_emphasis(line.strip(" -*")) for line in verdict_text.splitlines()[1:] if line.strip()]
    summary = " ".join(remaining[:2])
    confidence_display = _strip_markdown_emphasis(confidence_score_text or confidence_text)

    return {
        "headline": first_line or "Preliminary Signal",
        "confidence": confidence_display,
        "confidence_score": confidence_score,
        "summary": summary or "Final verdict pending synthesis.",
    }


def _report_summary_text(report_text: str) -> str:
    executive_match = re.search(
        r"(?ims)^(?:#+\s*)?Executive Summary\s*\n+(.+?)(?=\n(?:#+\s*)|\Z)",
        report_text,
    )
    if executive_match:
        return _strip_markdown_emphasis(executive_match.group(1).strip())

    verdict = _extract_verdict(report_text)
    parts = [verdict["headline"], verdict["confidence_score"] or verdict["confidence"], verdict["summary"]]
    return "\n".join(part for part in parts if part)


def _sanitize_agent_output(text: str) -> str:
    if not text.strip():
        return ""

    cleaned_lines: list[str] = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        lowered = stripped.lower()
        if not stripped:
            cleaned_lines.append("")
            continue
        if lowered in {"```", "```markdown"}:
            continue
        if lowered.startswith("here is my response"):
            continue
        if lowered.startswith(SCRATCHPAD_PREFIXES):
            continue
        if lowered.startswith("final answer:"):
            final_line = stripped.split(":", 1)[1].strip()
            if final_line:
                cleaned_lines.append(final_line)
            continue
        cleaned_lines.append(raw_line)

    cleaned = "\n".join(cleaned_lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def _progress_metrics(state: dict[str, Any]) -> tuple[int, list[tuple[str, str]]]:
    ordered = [("Bull", state["agents"]["bull"]["status"]), ("Judge", state["agents"]["judge"]["status"]), ("Bear", state["agents"]["bear"]["status"])]
    completed = sum(1 for _, status in ordered if status == "completed")
    return completed, ordered


def _append_timeline(state: dict[str, Any], agent: str, message: str) -> None:
    clean = " ".join(message.strip().split())
    if not clean:
        return
    state["timeline"].append(
        {
            "time": datetime.now().strftime("%H:%M:%S"),
            "agent": agent.title(),
            "message": clean,
        }
    )


def _display_status(agent_key: str, agent_state: dict[str, Any], state: dict[str, Any]) -> str:
    raw_status = agent_state["status"]
    if agent_key != "judge":
        return raw_status.title()
    bull_done = state["agents"]["bull"]["status"] == "completed"
    bear_done = state["agents"]["bear"]["status"] == "completed"
    if raw_status == "idle" and not (bull_done and bear_done):
        return "Waiting for inputs"
    if raw_status == "running":
        return "Pending synthesis"
    if raw_status == "completed":
        return "Synthesis complete"
    if raw_status == "failed":
        return "Synthesis failed"
    return raw_status.title()


def _placeholder_message(agent_key: str, agent_state: dict[str, Any], state: dict[str, Any]) -> str:
    if _sanitize_agent_output(agent_state["output"]):
        return ""
    if agent_key == "judge":
        if agent_state["status"] == "idle":
            return "Waiting for Bull and Bear submissions before synthesis begins."
        if agent_state["status"] == "running":
            return "Pending synthesis. The Judge is reconciling both cases and preparing the final report."
    if agent_state["status"] == "running":
        return "Live research in progress. Evidence and conclusions will appear here as the agent works."
    if agent_state["status"] == "completed":
        return "The agent finished, but no structured memo was captured."
    if agent_state["status"] == "failed":
        return "The agent hit an error. Check the reasoning logs for details."
    return "Queued and ready to start."


def _extract_claim_lines(text: str, *, max_items: int = 6) -> list[str]:
    claims: list[str] = []
    for raw_line in _sanitize_agent_output(text).splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#") or line.lower().startswith("citations"):
            continue
        line = line.lstrip("-*0123456789. ").strip()
        if len(line) < 40:
            continue
        claims.append(line)
        if len(claims) >= max_items:
            break
    return claims


def _claim_keywords(text: str) -> set[str]:
    stopwords = {
        "that", "with", "from", "this", "will", "into", "have", "more", "their", "than", "over",
        "should", "could", "where", "which", "while", "about", "because", "after", "before",
        "under", "using", "through", "between", "into", "such", "also", "they", "them",
    }
    return {
        token
        for token in re.findall(r"[a-zA-Z]{4,}", text.lower())
        if token not in stopwords
    }


def _find_contradictions(state: dict[str, Any]) -> list[dict[str, str]]:
    bull_claims = _extract_claim_lines(state["agents"]["bull"]["output"])
    bear_claims = _extract_claim_lines(state["agents"]["bear"]["output"])
    candidates: list[tuple[int, str, str]] = []
    for bull_claim in bull_claims:
        bull_terms = _claim_keywords(bull_claim)
        if not bull_terms:
            continue
        for bear_claim in bear_claims:
            overlap = bull_terms & _claim_keywords(bear_claim)
            if len(overlap) >= 2:
                candidates.append((len(overlap), bull_claim, bear_claim))

    candidates.sort(key=lambda item: item[0], reverse=True)
    seen_pairs: set[tuple[str, str]] = set()
    contradictions: list[dict[str, str]] = []
    for _, bull_claim, bear_claim in candidates:
        key = (bull_claim, bear_claim)
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        contradictions.append({"bull": bull_claim, "bear": bear_claim})
        if len(contradictions) >= 3:
            break
    return contradictions


def _judge_thinking_stream(state: dict[str, Any]) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    for item in state["timeline"]:
        agent = str(item.get("agent", "")).lower()
        message = str(item.get("message", "")).strip()
        if agent != "judge":
            continue
        if not message:
            continue
        messages.append(
            {
                "time": str(item.get("time", "")),
                "message": message,
            }
        )
    return messages[-6:]


def _serialize_state(state: dict[str, Any]) -> dict[str, Any]:
    serialized_agents: dict[str, Any] = {}
    for key, agent_state in state["agents"].items():
        serialized_agents[key] = {
            "title": agent_state["title"],
            "status": agent_state["status"],
            "output": agent_state["output"],
            "logs": list(agent_state["logs"]),
            "tool_outputs": list(agent_state["tool_outputs"]),
            "sources": list(agent_state["sources"]),
        }
    return {
        "meta": dict(state["meta"]),
        "console": list(state["console"]),
        "timeline": list(state["timeline"]),
        "error": state["error"],
        "report_path": state["report_path"],
        "report_text": state["report_text"],
        "agents": serialized_agents,
    }


def _restore_state(snapshot: dict[str, Any]) -> dict[str, Any]:
    restored = _initial_ui_state()
    restored["meta"] = dict(snapshot.get("meta", {}))
    restored["console"].extend(snapshot.get("console", []))
    restored["timeline"].extend(snapshot.get("timeline", []))
    restored["error"] = snapshot.get("error", "")
    restored["report_path"] = snapshot.get("report_path", "")
    restored["report_text"] = snapshot.get("report_text", "")
    for key, agent_snapshot in snapshot.get("agents", {}).items():
        if key not in restored["agents"]:
            continue
        restored["agents"][key]["title"] = agent_snapshot.get("title", restored["agents"][key]["title"])
        restored["agents"][key]["status"] = agent_snapshot.get("status", "idle")
        restored["agents"][key]["output"] = agent_snapshot.get("output", "")
        restored["agents"][key]["logs"].extend(agent_snapshot.get("logs", []))
        restored["agents"][key]["tool_outputs"].extend(agent_snapshot.get("tool_outputs", []))
        for source in agent_snapshot.get("sources", []):
            url = source.get("url")
            if not url or url in restored["agents"][key]["source_urls"]:
                continue
            restored["agents"][key]["source_urls"].add(url)
            restored["agents"][key]["sources"].append(source)
    return restored


def _save_history_entry(state: dict[str, Any]) -> None:
    snapshot = _serialize_state(state)
    verdict = _extract_verdict(snapshot["report_text"])
    entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "topic": snapshot.get("meta", {}).get("topic", ""),
        "verdict": verdict["headline"],
        "snapshot": snapshot,
    }
    history = st.session_state.setdefault("debate_history", [])
    history.insert(0, entry)
    del history[8:]
    st.session_state["selected_history_index"] = 0
    st.session_state["latest_snapshot"] = snapshot


def _render_sidebar() -> dict[str, Any] | None:
    st.sidebar.markdown("## Debate History")
    st.sidebar.checkbox("Show reasoning", value=False, key="show_reasoning")
    history: list[dict[str, Any]] = st.session_state.setdefault("debate_history", [])
    if not history:
        st.sidebar.caption("Completed debates will appear here.")
        return st.session_state.get("latest_snapshot")

    options = list(range(len(history)))
    selected = st.sidebar.radio(
        "Recent Runs",
        options=options,
        index=min(st.session_state.get("selected_history_index", 0), len(options) - 1),
        format_func=lambda idx: f"{history[idx]['timestamp']} | {history[idx]['verdict'][:28] or 'No verdict'}",
    )
    st.session_state["selected_history_index"] = selected
    selected_entry = history[selected]
    st.sidebar.markdown(
        f"""
        <div class="history-card">
            <div class="history-topic">{html.escape(selected_entry["topic"])}</div>
            <div class="history-meta">{html.escape(selected_entry["timestamp"])} | {html.escape(selected_entry["verdict"] or "No verdict")}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.sidebar.button("Clear History"):
        st.session_state["debate_history"] = []
        st.session_state["selected_history_index"] = 0
        st.session_state["latest_snapshot"] = None
        return None
    return selected_entry["snapshot"]


def _render_source_cards(container: Any, sources: list[dict[str, str]], empty_message: str) -> None:
    if not sources:
        container.caption(empty_message)
        return

    for source in sources:
        title = html.escape(source["title"])
        url = html.escape(source["url"])
        snippet = html.escape(source.get("snippet", "")[:220] or "Open source")
        domain_name = _source_domain(source["url"])
        domain = html.escape(domain_name)
        quality_label, quality_class = _source_quality(domain_name)
        source_type = _source_type(source)
        confidence = _source_confidence(source_type)
        container.markdown(
            f"""
            <a class="source-card" href="{url}" target="_blank">
                <div class="source-domain">
                    {domain}
                    <span class="quality-badge {quality_class}">{quality_label}</span>
                </div>
                <div class="source-title">{title}</div>
                <div class="source-snippet"><strong>Type:</strong> {html.escape(source_type)} | <strong>Confidence:</strong> {html.escape(confidence)}</div>
                <div class="source-snippet">{snippet}</div>
            </a>
            """,
            unsafe_allow_html=True,
        )


def _worker(topic: str, event_queue: Queue[dict[str, Any]]) -> None:
    writer = QueueWriter(event_queue)
    try:
        with contextlib.redirect_stdout(writer), contextlib.redirect_stderr(writer):
            result = run_debate(
                topic,
                event_queue=event_queue,
                verbose=True,
            )
        event_queue.put({"type": "worker_done", "result": result})
    except Exception as exc:  # pragma: no cover - runtime UI path
        event_queue.put({"type": "console", "text": traceback.format_exc()})
        event_queue.put({"type": "worker_error", "error": str(exc)})


def _append_console(state: dict[str, Any], text: str) -> None:
    for line in text.splitlines():
        stripped = line.strip()
        lowered = stripped.lower()
        if not stripped:
            continue
        if lowered.startswith("here is my response"):
            continue
        if lowered.startswith(SCRATCHPAD_PREFIXES):
            continue
        state["console"].append(line)


def _drain_queue(event_queue: Queue[dict[str, Any]], state: dict[str, Any]) -> None:
    while True:
        try:
            payload = event_queue.get_nowait()
        except Empty:
            break

        event_type = payload.get("type")
        if event_type == "console":
            _append_console(state, payload["text"])
            continue

        if event_type == "timeline":
            _append_timeline(state, payload.get("agent", "system"), payload.get("message", ""))
            continue

        if event_type == "run_started":
            state["meta"] = {
                "topic": payload["topic"],
                "advocate_model": payload["advocate_model"],
                "judge_model": payload["judge_model"],
                "installed_models": payload["installed_models"],
            }
            continue

        if event_type in {"agent_status", "agent_log", "agent_output"}:
            agent_key = payload["agent"]
            agent_state = state["agents"].get(agent_key)
            if agent_state is None:
                continue
            if payload.get("status"):
                agent_state["status"] = payload["status"]
            message = payload.get("message")
            if message:
                agent_state["logs"].append(message)
            tool_output = payload.get("tool_output")
            if tool_output:
                agent_state["tool_outputs"].append(tool_output)
                _record_sources(agent_state, tool_output)
            output = payload.get("output")
            if output:
                agent_state["output"] = output
            continue

        if event_type == "run_completed":
            state["report_path"] = payload["report_path"]
            state["report_text"] = payload["report_text"]
            continue

        if event_type == "run_failed":
            state["error"] = payload["error"]
            continue

        if event_type == "worker_error":
            state["error"] = payload["error"]
            continue

        if event_type == "worker_done":
            result: DebateRunResult = payload["result"]
            state["report_path"] = str(result.report_path)
            state["report_text"] = result.report_text


def _render_agent_column(
    container: Any,
    agent_key: str,
    agent_state: dict[str, Any],
    state: dict[str, Any],
    show_reasoning: bool,
) -> None:
    card_class = agent_state["title"].lower()
    display_status = _display_status(agent_key, agent_state, state)
    status_class = f"status-{agent_state['status']}"
    clean_output = _sanitize_agent_output(agent_state["output"])
    container.markdown(
        f"""
        <div class="agent-card {card_class}">
            <div class="agent-header">
                <div class="agent-title">{html.escape(agent_state["title"])}</div>
                <div class="status-pill {status_class}">{html.escape(display_status)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if clean_output:
        container.markdown(clean_output)
    else:
        container.info(_placeholder_message(agent_key, agent_state, state))

    if agent_key == "judge":
        thinking_stream = _judge_thinking_stream(state)
        container.markdown('<div class="section-label">Live Thinking Stream</div>', unsafe_allow_html=True)
        if thinking_stream:
            thinking_box = container.container(border=True)
            for item in thinking_stream:
                time_col, text_col = thinking_box.columns([0.22, 0.78])
                time_col.caption(item["time"])
                text_col.write(item["message"])
        else:
            container.caption("Judge thinking will appear here as it analyzes both sides.")

        if state["report_text"]:
            container.markdown('<div class="section-label">Final Report Preview</div>', unsafe_allow_html=True)
            container.markdown(state["report_text"][:1200] + ("..." if len(state["report_text"]) > 1200 else ""))

    container.markdown('<div class="section-label">Recent Sources</div>', unsafe_allow_html=True)
    _render_source_cards(container, list(agent_state["sources"]), "No sources collected yet.")

    if show_reasoning:
        with container.expander("Activity Log", expanded=False) as activity_expander:
            activity_expander.code("\n".join(agent_state["logs"]) or "No activity yet.", language="text")

        if agent_state["tool_outputs"]:
            with container.expander("Raw Search Output", expanded=False) as output_expander:
                output_expander.code("\n\n---\n\n".join(agent_state["tool_outputs"]), language="text")


def _render_download_actions(state: dict[str, Any]) -> None:
    if not state["report_text"]:
        return

    key_base = re.sub(r"[^a-zA-Z0-9_-]+", "_", state["report_path"] or state["meta"].get("topic", "report"))[:80]
    summary_text = _report_summary_text(state["report_text"])
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    action_left, action_mid, action_right, action_far_right = st.columns([1.2, 0.8, 0.8, 0.8])
    with action_left:
        st.subheader("Actions")
    with action_mid:
        st.download_button(
            "Download Report",
            data=state["report_text"],
            file_name=Path(state["report_path"] or "final_research_report.md").name,
            mime="text/markdown",
            key=f"download_report_{key_base}",
        )
    with action_right:
        components.html(
            f"""
            <div style="margin-top:0.15rem;">
              <button
                style="border:none;border-radius:10px;padding:0.6rem 0.9rem;background:#0f172a;color:#ffffff;font-weight:700;cursor:pointer;width:100%;"
                onclick='navigator.clipboard.writeText({json.dumps(summary_text)})'>
                Copy Summary
              </button>
            </div>
            """,
            height=52,
        )
    with action_far_right:
        st.button("Save Analysis", disabled=True, key=f"save_analysis_{key_base}")
    with st.expander("More Exports", expanded=False):
        export_left, export_right = st.columns(2)
        export_left.download_button(
            "Bull Memo",
            data=_sanitize_agent_output(state["agents"]["bull"]["output"]),
            file_name="bull_memo.md",
            mime="text/markdown",
            key=f"download_bull_memo_{key_base}",
        )
        export_right.download_button(
            "Bear Memo",
            data=_sanitize_agent_output(state["agents"]["bear"]["output"]),
            file_name="bear_memo.md",
            mime="text/markdown",
            key=f"download_bear_memo_{key_base}",
        )
    st.caption("Download the report, copy a concise summary, or save analysis in a future release.")
    st.markdown("</div>", unsafe_allow_html=True)


def _render_dashboard(state: dict[str, Any], *, show_download_note: bool) -> None:
    meta = state["meta"]
    verdict = _extract_verdict(state["report_text"])
    completed, progress_steps = _progress_metrics(state)
    conflicts = _find_contradictions(state)
    show_reasoning = st.session_state.get("show_reasoning", False)
    if meta:
        top_left, top_center, top_right = st.columns([2.6, 1, 1])
        with top_left:
            st.markdown(
                f"""
                <div class="meta-card">
                    <div class="meta-label">Research Topic</div>
                    <div class="meta-value">{html.escape(meta.get("topic", ""))}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with top_center:
            st.markdown(
                f"""
                <div class="meta-card">
                    <div class="meta-label">Advocate Model</div>
                    <div class="meta-value">{html.escape(meta.get("advocate_model", ""))}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with top_right:
            st.markdown(
                f"""
                <div class="meta-card">
                    <div class="meta-label">Judge Model</div>
                    <div class="meta-value">{html.escape(meta.get("judge_model", ""))}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    verdict_col, progress_col = st.columns([1.1, 1.4], gap="large")
    with verdict_col:
        confidence_line = verdict["confidence_score"] or verdict["confidence"] or "Confidence will appear after Judge synthesis."
        confidence_detail = verdict["confidence"] if verdict["confidence_score"] else ""
        st.markdown(
            f"""
            <div class="verdict-card">
                <div class="verdict-label">Judge Verdict</div>
                <div class="verdict-value">{html.escape(verdict["headline"] or "Pending")}</div>
                <div class="verdict-score">{html.escape(confidence_line)}</div>
                <div class="verdict-detail">
                    {html.escape(confidence_detail or verdict["summary"] or "The final synthesis section will summarize the decision once the report is ready.")}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with progress_col:
        st.markdown('<div class="progress-card">', unsafe_allow_html=True)
        st.markdown("#### Progress")
        st.progress(completed / 3)
        step_columns = st.columns(3)
        for column, (name, status) in zip(step_columns, progress_steps, strict=False):
            column.markdown(
                f"""
                <div class="progress-name">{html.escape(name)}</div>
                <div class="progress-value">{html.escape(status.title())}</div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.subheader("Conflict Detection")
    if conflicts:
        conflict_columns = st.columns(len(conflicts))
        for column, conflict in zip(conflict_columns, conflicts, strict=False):
            with column:
                conflict_box = st.container(border=True)
                conflict_box.caption("Conflict detected")
                conflict_box.markdown(f"**Bull:** {conflict['bull']}")
                conflict_box.markdown(f"**Bear:** {conflict['bear']}")
    else:
        st.caption("Conflicts will appear here once Bull and Bear produce evidence-backed claims that point in different directions.")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="timeline-card">', unsafe_allow_html=True)
    st.markdown("#### Debate Timeline")
    if state["timeline"]:
        for item in list(state["timeline"])[-10:]:
            st.markdown(
                f"""
                <div class="timeline-row">
                    <div class="timeline-time">{html.escape(item["time"])}</div>
                    <div class="timeline-agent">{html.escape(item["agent"])}</div>
                    <div class="timeline-event">{html.escape(item["message"])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.caption("Timeline events will appear as agents search, counter, and synthesize.")
    st.markdown("</div>", unsafe_allow_html=True)

    left, center, right = st.columns([1, 1.18, 1], gap="large")
    _render_agent_column(left, "bull", state["agents"]["bull"], state, show_reasoning)
    _render_agent_column(center, "judge", state["agents"]["judge"], state, show_reasoning)
    _render_agent_column(right, "bear", state["agents"]["bear"], state, show_reasoning)

    report_links = _extract_report_links(state["report_text"])

    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    panel_left, panel_right = st.columns([1.2, 1])
    with panel_left:
        st.subheader("Console Output")
        if show_reasoning:
            st.code("\n".join(state["console"]) or "No console output yet.", language="text")
        else:
            st.caption("Console output is hidden. Enable `Show reasoning` in the sidebar to inspect raw logs.")
    with panel_right:
        st.subheader("Cited Sources")
        _render_source_cards(st, report_links, "Source tiles will appear when the report contains citations.")
    st.markdown("</div>", unsafe_allow_html=True)

    if state["report_text"]:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.subheader("Final Report")
        st.markdown(state["report_text"])
        if show_download_note:
            st.caption("Download actions appear below once the page finishes rendering.")
        st.markdown("</div>", unsafe_allow_html=True)

    if state["error"]:
        st.error(state["error"])


def main() -> None:
    _inject_styles()
    st.session_state.setdefault("debate_history", [])
    st.session_state.setdefault("selected_history_index", 0)
    st.session_state.setdefault("latest_snapshot", None)

    st.markdown(
        """
        <div class="app-shell">
            <p class="hero-title">Local Debate Researcher</p>
            <p class="hero-subtitle">
                Compare Bull and Bear research side by side, inspect live evidence, and let the Judge synthesize a
                final cited report.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    selected_snapshot = _render_sidebar()

    with st.form("debate_form"):
        sample_prompt = st.selectbox(
            "Sample prompts",
            [
                "Custom topic",
                "Should Tesla be a long-term investment?",
                "Is AI overhyped?",
                "Should enterprises adopt local LLMs for research workflows?",
            ],
        )
        topic = st.text_input(
            "Topic",
            value="",
            placeholder="Ask a question like: Should long-term investors buy Infosys shares over the next 12 to 36 months?",
        )
        submitted = st.form_submit_button("Run Debate")

    if not submitted:
        snapshot = selected_snapshot or st.session_state.get("latest_snapshot")
        if snapshot:
            restored = _restore_state(snapshot)
            _render_dashboard(restored, show_download_note=False)
            _render_download_actions(restored)
        else:
            st.info("Run a debate to see live agent output, sources, and the final judge report.")
        return

    topic = topic.strip() or (sample_prompt if sample_prompt != "Custom topic" else "")
    if not topic:
        st.warning("Enter a topic or choose a sample prompt.")
        return

    event_queue: Queue[dict[str, Any]] = Queue()
    state = _initial_ui_state()
    worker = threading.Thread(target=_worker, args=(topic, event_queue), daemon=True)
    worker.start()

    dashboard = st.empty()
    while worker.is_alive() or not event_queue.empty():
        _drain_queue(event_queue, state)
        with dashboard.container():
            _render_dashboard(state, show_download_note=True)
        time.sleep(0.25)

    _drain_queue(event_queue, state)
    with dashboard.container():
        _render_dashboard(state, show_download_note=False)
    _render_download_actions(state)
    _save_history_entry(state)


if __name__ == "__main__":
    main()
