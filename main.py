from __future__ import annotations

import argparse

from debate_runner import run_debate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a local CrewAI research debate using Ollama-backed agents."
    )
    parser.add_argument(
        "topic",
        nargs="+",
        help="Topic for the debate researchers to investigate.",
    )
    parser.add_argument(
        "--ollama-models-dir",
        default=None,
        help="Optional path to the local Ollama models directory used for model discovery.",
    )
    return parser.parse_args()

def main() -> int:
    args = parse_args()
    topic = " ".join(args.topic).strip()
    result = run_debate(topic, ollama_models_dir=args.ollama_models_dir, verbose=True)

    print(f"Topic: {topic}")
    print(f"Advocate model: {result.models.advocate_model}")
    print(f"Judge model: {result.models.judge_model}")
    if result.models.installed_models:
        print("Discovered Ollama models:")
        for model_name in result.models.installed_models:
            print(f"  - {model_name}")
    else:
        print("No local Ollama manifests were discovered; using configured model defaults.")

    print("\nCrew execution complete.")
    print(f"Final report: {result.report_path}")
    print("\nFinal result preview:\n")
    print(result.raw_result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
