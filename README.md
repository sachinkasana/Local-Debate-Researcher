# Local-Debate-Researcher

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Ollama](https://img.shields.io/badge/LLM-Ollama-111827)
![CrewAI](https://img.shields.io/badge/Orchestration-CrewAI-0EA5E9)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Local Only](https://img.shields.io/badge/Runtime-Local%20Only-16A34A)

Local-Debate-Researcher is a local-first multi-agent research system built with CrewAI and Ollama. It runs three agents:

- `Bull` builds the strongest supporting case
- `Bear` builds the strongest counter-case
- `Judge` reconciles both sides and writes the final Markdown report

Everything runs locally. No OpenAI or Anthropic APIs are required.

## Why This Project

This repo is designed for structured, adversarial research instead of single-answer prompting. It is useful when you want:

- a pro vs con debate before making a decision
- a judge that synthesizes conflicting evidence
- live web search with citations
- a local UI that shows what each agent is doing in real time

## Features

- Local-only LLM execution through `langchain_community.llms.Ollama`
- Bull, Bear, and Judge agents with separate roles
- Live web search via DuckDuckGo using `ddgs`
- Retry loop for weak or refusal-style Bull/Bear outputs
- Conflict-aware judge synthesis
- Final report written to `final_research_report.md`
- Streamlit dashboard with verdict card, timeline, source tiles, and live agent activity
- Investment-topic mode for stock/share questions with `Buy`, `Hold`, or `Avoid` style verdicts

## Quick Start

### 1. Install Ollama models

```bash
ollama serve
ollama pull llama3
ollama pull deepseek-r1
```

Expected model usage:

- `llama3` for Bull and Bear
- `deepseek-r1` for Judge

### 2. Install Python dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

Python `3.11` or `3.12` is recommended.

### 3. Run from CLI

```bash
python3 main.py "Should enterprises adopt local LLMs for research workflows?"
```

### 4. Run the dashboard

```bash
streamlit run ui_app.py
```

## Example Topics

General research:

- `Should enterprises adopt local LLMs for research workflows?`
- `Is AI overhyped for enterprise productivity?`
- `Should companies move from SaaS search to in-house RAG systems?`

Investment-style research:

- `Should investors buy Infosys shares over the next 12 to 36 months?`
- `Should we purchase Tata Motors shares?`
- `Is Tesla a strong long-term investment from here?`

## Demo Flow

The typical run looks like this:

1. Bull searches for supporting evidence and writes a structured memo.
2. Bear searches for risks, failures, and counter-arguments.
3. The system retries either advocate once if it detects refusal-style or invalid output.
4. Judge compares both memos, identifies conflicts, and writes the final report.
5. The final output is saved to `final_research_report.md`.

## UI Highlights

The Streamlit app provides:

- a centered verdict card with confidence
- live Bull / Judge / Bear status
- source tiles with clickable links
- conflict detection view
- debate timeline
- judge live thinking stream
- report download actions

Screenshots and demo assets can be added under `assets/`.

## Architecture

```mermaid
flowchart LR
    A[User Topic] --> B[Bull Agent]
    A --> C[Bear Agent]
    B --> D[Judge Agent]
    C --> D
    B --> E[Live Web Search]
    C --> E
    D --> E
    D --> F[final_research_report.md]
    D --> G[Streamlit UI]
```

## How It Works

### Agent Roles

- `Bull`: finds strengths, supporting data, upside scenarios, and positive catalysts
- `Bear`: finds risks, failures, downside scenarios, and counter-evidence
- `Judge`: resolves contradictions, scores confidence, and writes the final report

### Self-Correction

Bull and Bear are instructed to:

- reflect after the first search pass
- identify evidence gaps
- perform a second targeted search when needed
- avoid refusal responses
- continue with explicit assumptions when evidence is incomplete

### Judge Output

For investment-style topics, the judge is prompted to produce a decision-oriented result such as:

- `Buy`
- `Hold`
- `Avoid`

with a confidence score and reasoning.

## Local Model Discovery

The app auto-discovers Ollama models from:

- `OLLAMA_MODELS`
- `/Volumes/T7-sachin/ollama/models`
- `~/.ollama/models`
- `/usr/share/ollama/.ollama/models`

You can also provide the models directory explicitly from the CLI:

```bash
python3 main.py "Should investors buy Infosys shares?" --ollama-models-dir /Volumes/T7-sachin/ollama/models
```

## Project Structure

```text
.
├── agents.py
├── debate_runner.py
├── main.py
├── requirements.txt
├── runtime_env.py
├── tasks.py
├── ui_app.py
└── final_research_report.md
```

File roles:

- `agents.py`: agent definitions, Ollama model selection, and search tool
- `tasks.py`: Bull, Bear, and Judge prompts
- `debate_runner.py`: orchestration, retries, event streaming, and report generation
- `main.py`: CLI entry point
- `ui_app.py`: Streamlit dashboard
- `runtime_env.py`: local runtime isolation and telemetry disabling

## Output

The final synthesized report is written to:

```text
final_research_report.md
```

That file is treated as a generated artifact and is ignored by Git in this repo setup.

## Troubleshooting

### Ollama is not reachable

Start Ollama first:

```bash
ollama serve
```

### The UI opens but agents look weak

The system retries weak Bull/Bear outputs once, but final quality still depends on the installed local models. Judge quality is usually strongest when `deepseek-r1` is available locally.

### Streamlit shows stale behavior

Stop the existing Streamlit process and restart it:

```bash
streamlit run ui_app.py
```

## Requirements

Current Python dependencies are listed in [requirements.txt](requirements.txt):

- `crewai`
- `langchain-community`
- `duckduckgo-search`
- `ddgs`
- `streamlit`

Install them with:

```bash
python3 -m pip install -r requirements.txt
```

## Contributing

Contributions should keep the project local-first and Ollama-only.

Suggested workflow:

1. Create a branch for your change.
2. Keep prompts, orchestration, and UI changes isolated when possible.
3. Run a local sanity check before opening a PR:

```bash
python3 -m py_compile main.py agents.py tasks.py debate_runner.py ui_app.py runtime_env.py
```

Areas that are especially worth improving:

- stronger Bull/Bear output reliability
- better contradiction detection
- richer source ranking and confidence scoring
- UI polish for research workflows

## Local-Only Constraint

- Uses Ollama for all model inference
- Does not require hosted LLM APIs
- Keeps CrewAI runtime state inside `.crewai_home/`
- Designed to run fully on a local machine

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
