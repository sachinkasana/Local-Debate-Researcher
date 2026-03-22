# Local-Debate-Researcher

Local-Debate-Researcher is a Python-based multi-agent research system that runs entirely on local Ollama models. It uses CrewAI to orchestrate three agents:

- `Bull`: builds the strongest case in favor of a topic
- `Bear`: builds the strongest case against a topic
- `Judge`: reconciles both sides and writes the final Markdown report

The project supports both a CLI workflow and a Streamlit dashboard for live debate monitoring.

## Features

- Local-only LLM execution through `langchain_community.llms.Ollama`
- Separate Bull, Bear, and Judge agents
- Live web search via DuckDuckGo (`ddgs`)
- Retry/repair loop for weak or refusal-style advocate outputs
- Final report generation with citations in `final_research_report.md`
- Streamlit UI with timeline, source cards, conflict view, and live judge activity

## Tech Stack

- Python
- CrewAI
- Ollama
- `langchain-community`
- `ddgs` / DuckDuckGo search
- Streamlit

## Requirements

- Python 3.11 or 3.12 recommended
- Ollama installed locally and running
- Local Ollama models:
  - `llama3` for Bull and Bear
  - `deepseek-r1` for Judge

Start Ollama and pull the required models:

```bash
ollama serve
ollama pull llama3
ollama pull deepseek-r1
```

The code will auto-discover Ollama models from:

- `OLLAMA_MODELS`
- `/Volumes/T7-sachin/ollama/models`
- `~/.ollama/models`
- `/usr/share/ollama/.ollama/models`

## Installation

Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

If you already use the project’s existing Python 3.12 environment, keep using that instead.

## Run From CLI

Run a debate from the terminal:

```bash
python3 main.py "Should enterprises adopt local LLMs for research workflows?"
```

Optional:

```bash
python3 main.py "Should investors buy Infosys shares over the next 12 to 36 months?" --ollama-models-dir /Volumes/T7-sachin/ollama/models
```

When the run finishes, the final synthesized report is written to:

```text
final_research_report.md
```

## Run The UI

Start the Streamlit app:

```bash
streamlit run ui_app.py
```

The UI provides:

- live Bull / Judge / Bear status
- source tiles with direct links
- debate timeline
- conflict detection view
- final verdict card and confidence
- report download actions

## Project Structure

```text
.
├── agents.py            # Agent definitions, Ollama model resolution, search tool
├── debate_runner.py     # Debate orchestration, retries, event/timeline streaming
├── main.py              # CLI entry point
├── requirements.txt     # Python dependencies
├── runtime_env.py       # Local runtime isolation for CrewAI state
├── tasks.py             # Task prompts for Bull, Bear, and Judge
├── ui_app.py            # Streamlit dashboard
└── final_research_report.md  # Generated output file
```

## How It Works

1. Bull researches the strongest supporting case for the topic.
2. Bear researches risks, failures, and counter-arguments.
3. If either advocate returns a weak or refusal-style answer, the system retries once with stricter instructions.
4. Judge synthesizes both sides, performs its own reconciliation, and writes the final report.

For stock/investment-style topics, the prompts switch into an investment research mode and ask the Judge for a verdict such as `Buy`, `Hold`, or `Avoid`, along with a confidence score.

## Notes

- Everything runs locally through Ollama. No OpenAI or Anthropic APIs are used.
- CrewAI runtime state is redirected into `.crewai_home/` inside the project.
- `final_research_report.md` is a generated artifact and is ignored by Git in this repo setup.

## Install Dependencies

```bash
python3 -m pip install -r requirements.txt
```
