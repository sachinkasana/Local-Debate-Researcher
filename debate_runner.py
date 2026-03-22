from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from queue import Queue
import re
from typing import Any, Callable, Optional
import urllib.error
import urllib.request

from runtime_env import configure_local_runtime

configure_local_runtime()

from crewai import Crew, Process
from crewai.events.event_bus import crewai_event_bus
from crewai.events.types.agent_events import (
    AgentExecutionCompletedEvent,
    AgentExecutionErrorEvent,
    AgentExecutionStartedEvent,
)
from crewai.events.types.task_events import TaskCompletedEvent, TaskFailedEvent, TaskStartedEvent
from crewai.events.types.tool_usage_events import ToolUsageErrorEvent, ToolUsageFinishedEvent, ToolUsageStartedEvent

from agents import DEFAULT_OLLAMA_BASE_URL, RuntimeModels, build_agents, resolve_runtime_models
from tasks import build_tasks

REPORT_PATH = Path("final_research_report.md")
ADVOCATE_MAX_ATTEMPTS = 2
REFUSAL_PATTERNS = (
    "i cannot provide",
    "cannot provide a response",
    "cannot provide a bearish analysis",
    "cannot provide a bullish analysis",
    "need more data",
    "need additional data",
    "without conducting further research",
    "let me know how you would like me to proceed",
)


@dataclass
class DebateRunResult:
    topic: str
    report_path: Path
    report_text: str
    raw_result: str
    models: RuntimeModels


def ensure_ollama_available(base_url: str = DEFAULT_OLLAMA_BASE_URL) -> None:
    tags_url = f"{base_url.rstrip('/')}/api/tags"
    try:
        with urllib.request.urlopen(tags_url, timeout=3):
            return
    except urllib.error.URLError as exc:  # pragma: no cover - depends on local machine state
        raise RuntimeError(
            f"Ollama is not reachable at {base_url}. Start the Ollama app or run `ollama serve`, then retry."
        ) from exc


def normalize_report_file(path: Path = REPORT_PATH) -> None:
    if not path.exists():
        return

    content = path.read_text(encoding="utf-8").strip()
    if content.startswith("```markdown"):
        content = content.removeprefix("```markdown").strip()
    elif content.startswith("```"):
        content = content.removeprefix("```").strip()

    if content.endswith("```"):
        content = content[: -len("```")].rstrip()

    path.write_text(content + "\n", encoding="utf-8")


def _count_sources(text: str) -> int:
    return len(re.findall(r"(?m)^\d+\.\s+", text))


def _normalize_output_text(result: Any) -> str:
    return getattr(result, "raw", str(result)).strip()


def _is_invalid_advocate_output(text: str) -> bool:
    normalized = text.strip()
    if not normalized:
        return True

    lowered = normalized.lower()
    if any(pattern in lowered for pattern in REFUSAL_PATTERNS):
        return True

    if "thought:" in lowered or "action input:" in lowered:
        return True

    if len(normalized.split()) < 80:
        return True

    section_markers = (
        "investment thesis",
        "core thesis",
        "business strengths",
        "major risks",
        "citations",
        "bull verdict",
        "bear verdict",
    )
    return not any(marker in lowered for marker in section_markers)


def _repair_description(original_description: str, previous_output: str) -> str:
    return (
        original_description
        + "\n\nYour previous output was invalid because it refused, hedged, or returned internal reasoning instead of a memo."
        + "\nRewrite it now as a complete Markdown memo using the evidence already gathered."
        + "\nDo not apologize, do not refuse, and do not ask for more data."
        + "\nIf the available evidence is incomplete, explicitly state assumptions and continue with the best constrained analysis."
        + "\nForbidden phrases include: 'I cannot provide', 'need more data', 'let me know how to proceed', 'Thought:', 'Action:'."
        + "\nPrevious invalid output for reference:\n"
        + previous_output
    )


def _agent_slot(role: str) -> str:
    lowered = role.lower()
    if "bull" in lowered:
        return "bull"
    if "bear" in lowered:
        return "bear"
    if "judge" in lowered:
        return "judge"
    return "system"


def _enqueue(event_queue: Optional[Queue[dict[str, Any]]], payload: dict[str, Any]) -> None:
    if event_queue is not None:
        event_queue.put(payload)


def _build_event_handlers(
    event_queue: Optional[Queue[dict[str, Any]]],
) -> list[tuple[type[Any], Callable[[Any, Any], None]]]:
    handlers: list[tuple[type[Any], Callable[[Any, Any], None]]] = []

    def register(event_type: type[Any], handler: Callable[[Any, Any], None]) -> None:
        crewai_event_bus.register_handler(event_type, handler)
        handlers.append((event_type, handler))

    def on_agent_started(_: Any, event: AgentExecutionStartedEvent) -> None:
        slot = _agent_slot(event.agent.role)
        _enqueue(
            event_queue,
            {
                "type": "agent_status",
                "agent": slot,
                "status": "running",
                "message": f"{event.agent.role} started",
            },
        )
        timeline_message = "Started research" if slot in {"bull", "bear"} else "Synthesizing bull and bear cases"
        _enqueue(event_queue, {"type": "timeline", "agent": slot, "message": timeline_message})

    def on_agent_completed(_: Any, event: AgentExecutionCompletedEvent) -> None:
        slot = _agent_slot(event.agent.role)
        _enqueue(
            event_queue,
            {
                "type": "agent_output",
                "agent": slot,
                "status": "completed",
                "message": f"{event.agent.role} completed",
                "output": event.output,
            },
        )
        timeline_message = "Completed memo" if slot in {"bull", "bear"} else "Finished synthesis"
        _enqueue(event_queue, {"type": "timeline", "agent": slot, "message": timeline_message})

    def on_agent_error(_: Any, event: AgentExecutionErrorEvent) -> None:
        slot = _agent_slot(event.agent.role)
        _enqueue(
            event_queue,
            {
                "type": "agent_log",
                "agent": slot,
                "status": "failed",
                "message": f"{event.agent.role} error: {event.error}",
            },
        )

    def on_task_started(_: Any, event: TaskStartedEvent) -> None:
        task_name = getattr(event.task, "name", None) or "task"
        mapped = "judge" if "judge" in task_name else "bull" if "bull" in task_name else "bear"
        _enqueue(
            event_queue,
            {
                "type": "agent_log",
                "agent": mapped,
                "message": f"Task started: {task_name}",
            },
        )
        timeline_lookup = {
            "bull": "Bull task started",
            "bear": "Bear task started",
            "judge": "Judge synthesis started",
        }
        _enqueue(event_queue, {"type": "timeline", "agent": mapped, "message": timeline_lookup[mapped]})

    def on_task_completed(_: Any, event: TaskCompletedEvent) -> None:
        task_name = getattr(event.task, "name", None) or "task"
        mapped = "judge" if "judge" in task_name else "bull" if "bull" in task_name else "bear"
        raw_output = getattr(event.output, "raw", str(event.output))
        _enqueue(
            event_queue,
            {
                "type": "agent_output",
                "agent": mapped,
                "status": "completed",
                "message": f"Task completed: {task_name}",
                "output": raw_output,
            },
        )
        _enqueue(
            event_queue,
            {
                "type": "timeline",
                "agent": mapped,
                "message": f"Task completed: {task_name}",
            },
        )

    def on_task_failed(_: Any, event: TaskFailedEvent) -> None:
        task_name = getattr(event.task, "name", None) or "task"
        mapped = "judge" if "judge" in task_name else "bull" if "bull" in task_name else "bear"
        _enqueue(
            event_queue,
            {
                "type": "agent_log",
                "agent": mapped,
                "status": "failed",
                "message": f"Task failed: {task_name} | {event.error}",
            },
        )

    def on_tool_started(_: Any, event: ToolUsageStartedEvent) -> None:
        slot = _agent_slot(event.agent_role or "")
        _enqueue(
            event_queue,
            {
                "type": "agent_log",
                "agent": slot,
                "message": f"Tool started: {event.tool_name} | args={event.tool_args}",
            },
        )
        if event.tool_name == "live_web_search":
            timeline_message = (
                "Searching for supporting evidence"
                if slot == "bull"
                else "Searching for counter-evidence"
                if slot == "bear"
                else "Spot-checking external evidence"
            )
            _enqueue(event_queue, {"type": "timeline", "agent": slot, "message": timeline_message})

    def on_tool_finished(_: Any, event: ToolUsageFinishedEvent) -> None:
        slot = _agent_slot(event.agent_role or "")
        output_text = str(event.output)
        _enqueue(
            event_queue,
            {
                "type": "agent_log",
                "agent": slot,
                "message": f"Tool finished: {event.tool_name}",
                "tool_output": output_text,
            },
        )
        if event.tool_name == "live_web_search":
            result_count = _count_sources(output_text)
            timeline_message = (
                f"Found {result_count} sources" if result_count else "Search returned limited evidence"
            )
            _enqueue(event_queue, {"type": "timeline", "agent": slot, "message": timeline_message})

    def on_tool_error(_: Any, event: ToolUsageErrorEvent) -> None:
        slot = _agent_slot(event.agent_role or "")
        _enqueue(
            event_queue,
            {
                "type": "agent_log",
                "agent": slot,
                "status": "failed",
                "message": f"Tool error: {event.tool_name} | {event.error}",
            },
        )

    register(AgentExecutionStartedEvent, on_agent_started)
    register(AgentExecutionCompletedEvent, on_agent_completed)
    register(AgentExecutionErrorEvent, on_agent_error)
    register(TaskStartedEvent, on_task_started)
    register(TaskCompletedEvent, on_task_completed)
    register(TaskFailedEvent, on_task_failed)
    register(ToolUsageStartedEvent, on_tool_started)
    register(ToolUsageFinishedEvent, on_tool_finished)
    register(ToolUsageErrorEvent, on_tool_error)
    return handlers


def _remove_event_handlers(handlers: list[tuple[type[Any], Callable[[Any, Any], None]]]) -> None:
    for event_type, handler in handlers:
        crewai_event_bus.off(event_type, handler)


def _run_single_task(
    agent: Any,
    task: Any,
    *,
    verbose: bool,
) -> str:
    result = Crew(
        agents=[agent],
        tasks=[task],
        process=Process.sequential,
        verbose=verbose,
    ).kickoff()
    return _normalize_output_text(result)


def _run_advocate_with_retry(
    *,
    slot: str,
    agent: Any,
    task: Any,
    verbose: bool,
    event_queue: Optional[Queue[dict[str, Any]]],
) -> str:
    output = ""
    for attempt in range(1, ADVOCATE_MAX_ATTEMPTS + 1):
        output = _run_single_task(agent, task, verbose=verbose)
        if not _is_invalid_advocate_output(output):
            return output

        if attempt < ADVOCATE_MAX_ATTEMPTS:
            _enqueue(
                event_queue,
                {
                    "type": "agent_log",
                    "agent": slot,
                    "message": f"Output validation failed on attempt {attempt}; retrying with stricter instructions.",
                },
            )
            _enqueue(
                event_queue,
                {
                    "type": "timeline",
                    "agent": slot,
                    "message": "Retrying after weak or refusal-style output",
                },
            )
            task.description = _repair_description(task.description, output)
    _enqueue(
        event_queue,
        {
            "type": "agent_log",
            "agent": slot,
            "status": "failed",
            "message": "Output remained weak after retries; proceeding with the best available memo.",
        },
    )
    _enqueue(
        event_queue,
        {
            "type": "timeline",
            "agent": slot,
            "message": "Output remained weak after retries",
        },
    )
    return output


def run_debate(
    topic: str,
    *,
    ollama_models_dir: Optional[str] = None,
    event_queue: Optional[Queue[dict[str, Any]]] = None,
    verbose: bool = True,
) -> DebateRunResult:
    ensure_ollama_available()

    topic = topic.strip()
    runtime_models = resolve_runtime_models(ollama_models_dir)
    bull, bear, judge, runtime_models = build_agents(runtime_models)
    bull_task, bear_task, judge_task = build_tasks(topic, bull, bear, judge, async_research=False)

    _enqueue(
        event_queue,
        {
            "type": "run_started",
            "topic": topic,
            "advocate_model": runtime_models.advocate_model,
            "judge_model": runtime_models.judge_model,
            "installed_models": list(runtime_models.installed_models),
        },
    )
    _enqueue(event_queue, {"type": "timeline", "agent": "system", "message": f"Debate started for topic: {topic}"})

    handlers = _build_event_handlers(event_queue)
    try:
        bull_output = _run_advocate_with_retry(
            slot="bull",
            agent=bull,
            task=bull_task,
            verbose=verbose,
            event_queue=event_queue,
        )
        bear_output = _run_advocate_with_retry(
            slot="bear",
            agent=bear,
            task=bear_task,
            verbose=verbose,
            event_queue=event_queue,
        )

        _enqueue(event_queue, {"type": "timeline", "agent": "system", "message": "Validated advocate outputs"})
        _enqueue(event_queue, {"type": "timeline", "agent": "judge", "message": "Analyzing Bull case..."})
        _enqueue(event_queue, {"type": "timeline", "agent": "judge", "message": "Evaluating Bear risks..."})
        _enqueue(event_queue, {"type": "timeline", "agent": "judge", "message": "Reconciling contradictions..."})
        _enqueue(event_queue, {"type": "timeline", "agent": "judge", "message": "Weighing evidence strength..."})
        _, _, judge_task = build_tasks(
            topic,
            bull,
            bear,
            judge,
            bull_memo=bull_output,
            bear_memo=bear_output,
            async_research=False,
        )
        result = _run_single_task(judge, judge_task, verbose=verbose)
        normalize_report_file()
        report_text = REPORT_PATH.read_text(encoding="utf-8") if REPORT_PATH.exists() else ""
        raw_result = str(result)
        _enqueue(
            event_queue,
            {
                "type": "run_completed",
                "report_path": str(REPORT_PATH.resolve()),
                "report_text": report_text,
                "raw_result": raw_result,
            },
        )
        _enqueue(event_queue, {"type": "timeline", "agent": "judge", "message": "Final report generated and ready for review"})
        return DebateRunResult(
            topic=topic,
            report_path=REPORT_PATH.resolve(),
            report_text=report_text,
            raw_result=raw_result,
            models=runtime_models,
        )
    except Exception as exc:
        _enqueue(
            event_queue,
            {
                "type": "run_failed",
                "error": str(exc),
            },
        )
        _enqueue(event_queue, {"type": "timeline", "agent": "system", "message": f"Run failed: {exc}"})
        raise
    finally:
        _remove_event_handlers(handlers)
