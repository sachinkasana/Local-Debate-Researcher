from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

from runtime_env import configure_local_runtime

configure_local_runtime()

from crewai import Agent, BaseLLM
from crewai.tools import BaseTool
from ddgs import DDGS
from langchain_community.llms import Ollama

DEFAULT_OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
DEFAULT_ADVOCATE_MODEL = "llama3"
DEFAULT_JUDGE_MODEL = "deepseek-r1"


@dataclass(frozen=True)
class RuntimeModels:
    advocate_model: str
    judge_model: str
    installed_models: tuple[str, ...]
    models_dir: Optional[Path]


def _candidate_model_dirs() -> Iterable[Path]:
    env_path = os.getenv("OLLAMA_MODELS")
    if env_path:
        yield Path(env_path).expanduser()

    yield Path("/Volumes/T7-sachin/ollama/models")
    yield Path.home() / ".ollama" / "models"
    yield Path("/usr/share/ollama/.ollama/models")


def _find_models_dir(explicit_dir: Optional[str] = None) -> Optional[Path]:
    if explicit_dir:
        path = Path(explicit_dir).expanduser()
        return path if path.exists() else None

    for candidate in _candidate_model_dirs():
        if candidate.exists():
            return candidate
    return None


def discover_installed_ollama_models(explicit_dir: Optional[str] = None) -> tuple[tuple[str, ...], Optional[Path]]:
    models_dir = _find_models_dir(explicit_dir)
    if models_dir is None:
        return tuple(), None

    manifest_root = models_dir / "manifests" / "registry.ollama.ai" / "library"
    if not manifest_root.exists():
        return tuple(), models_dir

    discovered: set[str] = set()
    for manifest_path in manifest_root.rglob("*"):
        if not manifest_path.is_file():
            continue

        relative = manifest_path.relative_to(manifest_root)
        if len(relative.parts) < 2:
            continue

        model_name = relative.parts[0]
        tag = relative.parts[1]
        if model_name.startswith(".") or tag.startswith("."):
            continue

        discovered.add(f"{model_name}:{tag}")

    return tuple(sorted(discovered)), models_dir


def _match_preferred_model(installed_models: Iterable[str], preferences: Iterable[str]) -> Optional[str]:
    installed = tuple(installed_models)
    if not installed:
        return None

    lowered_map = {model.lower(): model for model in installed}
    for preferred in preferences:
        preferred_lower = preferred.lower()
        if preferred_lower in lowered_map:
            return lowered_map[preferred_lower]

        for installed_model in installed:
            installed_lower = installed_model.lower()
            if installed_lower.startswith(f"{preferred_lower}:"):
                return installed_model
            if preferred_lower.startswith(installed_lower):
                return installed_model
    return None


def resolve_runtime_models(explicit_dir: Optional[str] = None) -> RuntimeModels:
    installed_models, models_dir = discover_installed_ollama_models(explicit_dir)

    advocate_preferences = (
        DEFAULT_ADVOCATE_MODEL,
        "llama3.1",
        "llama3.1:8b",
        "llama3.2",
    )
    judge_preferences = (
        DEFAULT_JUDGE_MODEL,
        "deepseek-r1:latest",
        "deepseek-r1:14b",
        "deepseek-r1:8b",
        "qwq",
        "qwen2.5:72b",
        "qwen2.5:32b",
        "qwen2.5:14b",
        "qwen2.5",
        "phi4",
        "llama3.3",
        "llama3.1:70b",
        "llama3.1:8b",
    )

    advocate_model = _match_preferred_model(installed_models, advocate_preferences) or DEFAULT_ADVOCATE_MODEL
    judge_model = _match_preferred_model(installed_models, judge_preferences) or DEFAULT_JUDGE_MODEL

    return RuntimeModels(
        advocate_model=advocate_model,
        judge_model=judge_model,
        installed_models=installed_models,
        models_dir=models_dir,
    )


class OllamaCrewLLM(BaseLLM):
    """CrewAI-compatible adapter backed by langchain_community.llms.Ollama."""

    def __init__(self, model: str, temperature: float = 0.2, base_url: str = DEFAULT_OLLAMA_BASE_URL):
        super().__init__(model=model, temperature=temperature)
        self.base_url = base_url.rstrip("/")
        self._client = Ollama(model=model, temperature=temperature, base_url=self.base_url)

    def call(
        self,
        messages: Union[str, List[Dict[str, Any]]],
        tools: Optional[List[dict]] = None,
        callbacks: Optional[List[Any]] = None,
        available_functions: Optional[Dict[str, Any]] = None,
        **_: Any,
    ) -> str:
        del tools, callbacks, available_functions

        prompt = self._messages_to_prompt(messages)
        stop_words = list(self.stop) if self.stop else None

        try:
            response = self._client.invoke(prompt, stop=stop_words)
        except Exception as exc:  # pragma: no cover - depends on local Ollama runtime
            raise RuntimeError(
                f"Ollama request failed for model '{self.model}' at {self.base_url}. "
                "Ensure the Ollama app or `ollama serve` is running locally."
            ) from exc

        return self._apply_stop_words(str(response))

    def supports_function_calling(self) -> bool:
        return False

    def supports_stop_words(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return 8192

    def _apply_stop_words(self, text: str) -> str:
        if not self.stop:
            return text

        truncated = text
        for stop_word in self.stop:
            if stop_word in truncated:
                truncated = truncated.split(stop_word, 1)[0]
        return truncated.strip()

    @staticmethod
    def _messages_to_prompt(messages: Union[str, List[Dict[str, Any]]]) -> str:
        if isinstance(messages, str):
            return messages

        prompt_parts: list[str] = []
        for message in messages:
            role = str(message.get("role", "user")).upper()
            content = message.get("content", "")
            prompt_parts.append(f"{role}:\n{OllamaCrewLLM._flatten_content(content)}")

        prompt_parts.append("ASSISTANT:")
        return "\n\n".join(prompt_parts)

    @staticmethod
    def _flatten_content(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            chunks: list[str] = []
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text")
                    if text:
                        chunks.append(str(text))
                else:
                    chunks.append(str(item))
            return "\n".join(chunks)
        return str(content)


class LiveWebSearchTool(BaseTool):
    name: str = "live_web_search"
    description: str = (
        "Search the live web for recent information, evidence, and source URLs. "
        "Input must be a focused search query. Output includes snippets plus direct links for citation."
    )
    max_results: int = 5

    def _run(self, query: str) -> str:
        structured_results: list[str] = []
        try:
            with DDGS() as ddgs:
                hits = list(ddgs.text(query, max_results=self.max_results))
        except Exception as exc:
            hits = []
            structured_results.append(f"Structured DuckDuckGo search failed: {exc}")

        for index, hit in enumerate(hits, start=1):
            title = hit.get("title") or "Untitled"
            url = hit.get("href") or hit.get("url") or "URL unavailable"
            snippet = hit.get("body") or "No snippet available."
            structured_results.append(f"{index}. {title}\nURL: {url}\nSnippet: {snippet}")

        if not structured_results:
            structured_results.append("No results returned.")

        return "Top results with URLs:\n" + "\n\n".join(structured_results)


def build_agents(models: Optional[RuntimeModels] = None) -> tuple[Agent, Agent, Agent, RuntimeModels]:
    resolved_models = models or resolve_runtime_models()

    bull = Agent(
        role="The Bull",
        goal="Build the strongest evidence-backed case in favor of the topic.",
        backstory=(
            "You are an autonomous senior researcher focused on upside, adoption, product-market fit, "
            "execution quality, and compounding strengths. You are skeptical of weak evidence and never "
            "present unsupported claims as facts. You never refuse the assignment: if evidence is incomplete, "
            "you state assumptions explicitly and still produce the best constrained bullish memo possible."
        ),
        llm=OllamaCrewLLM(model=resolved_models.advocate_model, temperature=0.1),
        tools=[LiveWebSearchTool()],
        allow_delegation=False,
        verbose=True,
        max_iter=8,
    )

    bear = Agent(
        role="The Bear",
        goal="Build the strongest evidence-backed case against the topic.",
        backstory=(
            "You are an autonomous senior researcher focused on failure modes, incentives, market risks, "
            "execution failures, bad assumptions, and historical examples of downside. You pressure-test "
            "optimistic narratives with evidence. You never refuse the assignment: if evidence is incomplete, "
            "you state assumptions explicitly and still produce the best constrained bearish memo possible."
        ),
        llm=OllamaCrewLLM(model=resolved_models.advocate_model, temperature=0.1),
        tools=[LiveWebSearchTool()],
        allow_delegation=False,
        verbose=True,
        max_iter=8,
    )

    judge = Agent(
        role="The Judge",
        goal="Resolve disagreement, identify contradictions, and produce a balanced final research report.",
        backstory=(
            "You are a rigorous synthesis specialist. You compare competing evidence, call out unsupported "
            "claims, reconcile contradictions when possible, and clearly state residual uncertainty."
        ),
        llm=OllamaCrewLLM(model=resolved_models.judge_model, temperature=0.0),
        tools=[LiveWebSearchTool()],
        allow_delegation=False,
        verbose=True,
        max_iter=6,
    )

    return bull, bear, judge, resolved_models
