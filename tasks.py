from __future__ import annotations

from runtime_env import configure_local_runtime

configure_local_runtime()

from crewai import Agent, Task


def _is_stock_topic(topic: str) -> bool:
    lowered = topic.lower()
    keywords = (
        " stock",
        "stocks",
        "share",
        "shares",
        "equity",
        "buy ",
        "purchase ",
        "invest ",
        "investment",
        "nse",
        "bse",
        "nasdaq",
        "nyse",
        "ticker",
        "market cap",
        "price target",
        "pe ratio",
        "p/e",
    )
    return any(keyword in lowered for keyword in keywords)


def _bull_description(topic: str, stock_mode: bool) -> str:
    if not stock_mode:
        return f"""
Research the bullish or supportive case for "{topic}".

Non-negotiable behavior rules:
1. You must produce a useful memo from the evidence you can gather.
2. Do not refuse, do not say you need more data, and do not ask the user how to proceed.
3. If evidence is limited, explicitly state assumptions and uncertainty, then continue the analysis.
4. Never output internal reasoning scaffolding such as "Thought", "Action", "Observation", or "I cannot provide".

Execution rules:
1. Start with a live web search to collect the strongest supporting evidence, current examples, data points, and success cases.
2. After the first search pass, explicitly reflect on what information is still missing, weakly evidenced, outdated, or contradictory.
3. If you find any information gaps, perform a second targeted search before finalizing your report.
4. Prefer dated, sourceable evidence over vague claims.
5. Include only claims you can support with a citation.
6. If evidence is limited, write a constrained memo based only on the search results you found and label uncertainty explicitly.
7. Cite the URLs returned by the tool directly. Do not invent citations or reference an internal memo as evidence.
8. Do not reuse the exact same search query twice. Change the angle of the second search.

Return a Markdown memo with these sections:
- Core Thesis
- Strongest Supporting Evidence
- Best Case Scenarios and Catalysts
- Information Gaps After Reflection
- Final Bull Verdict
- Citations

Citation rule:
Use Markdown links for every material factual claim, for example [Source Name](https://example.com).
""".strip()

    return f"""
Research the bullish or supportive investment case for "{topic}".

Interpretation rules:
1. Treat this as a stock or share-analysis question, not a generic company overview.
2. If the user did not specify a horizon, assume a 12-36 month investment horizon.
3. Focus on whether a rational investor should consider buying or accumulating the share, not on day-trading.

Non-negotiable behavior rules:
1. You must produce an investable bull memo from the evidence you can gather.
2. Do not refuse, do not ask for more data, and do not say analysis is impossible.
3. If evidence is incomplete, state the assumptions clearly and continue with a constrained conclusion.
4. Never output internal reasoning scaffolding such as "Thought", "Action", "Observation", or "I cannot provide".

Execution rules:
1. First search for recent company developments, earnings, guidance, valuation commentary, and business catalysts.
2. Use at least two distinct search angles. Example angles:
   - latest results, guidance, margins, volumes, backlog, product pipeline
   - valuation, analyst commentary, market share, capex payoff, macro tailwinds
3. After the first pass, explicitly reflect on missing items such as current valuation, debt, profitability trend, segment growth, regulatory tailwinds, or management execution.
4. If any investment-relevant gap remains, do a second targeted search with a different query.
5. Prefer recent, sourceable evidence. State the date context when possible.
6. If exact market data is unavailable from the search results, say it is unavailable rather than inventing it.
7. Write the best constrained bull memo possible from the available evidence and label uncertainty explicitly.
8. Cite the URLs returned by the tool directly. Do not invent citations or reference an internal memo as evidence.

Return a Markdown memo with these sections:
- Investment Thesis
- Business Strengths
- Growth Drivers and Catalysts
- Valuation and Market Position
- What Would Need To Go Right
- Information Gaps After Reflection
- Bull Verdict
- Citations

Citation rule:
Use Markdown links for every material factual claim, for example [Source Name](https://example.com).
""".strip()


def _bear_description(topic: str, stock_mode: bool) -> str:
    if not stock_mode:
        return f"""
Research the bearish or opposing case for "{topic}".

Non-negotiable behavior rules:
1. You must produce a useful memo from the evidence you can gather.
2. Do not refuse, do not say you need more data, and do not ask the user how to proceed.
3. If evidence is limited, explicitly state assumptions and uncertainty, then continue the analysis.
4. Never output internal reasoning scaffolding such as "Thought", "Action", "Observation", or "I cannot provide".

Execution rules:
1. Start with a live web search to find risks, failures, counter-arguments, missing prerequisites, and negative case studies.
2. After the first search pass, explicitly reflect on what information is still missing, weakly evidenced, outdated, or contradictory.
3. If you find any information gaps, perform a second targeted search before finalizing your report.
4. Prefer dated, sourceable evidence over vague claims.
5. Include only claims you can support with a citation.
6. If evidence is limited, write a constrained memo based only on the search results you found and label uncertainty explicitly.
7. Cite the URLs returned by the tool directly. Do not invent citations or reference an internal memo as evidence.
8. Do not reuse the exact same search query twice. Change the angle of the second search.

Return a Markdown memo with these sections:
- Core Thesis
- Strongest Risks and Counter-Arguments
- Historical Failures or Warning Signs
- Information Gaps After Reflection
- Final Bear Verdict
- Citations

Citation rule:
Use Markdown links for every material factual claim, for example [Source Name](https://example.com).
""".strip()

    return f"""
Research the bearish or opposing investment case for "{topic}".

Interpretation rules:
1. Treat this as a stock or share-analysis question, not a generic company overview.
2. If the user did not specify a horizon, assume a 12-36 month investment horizon.
3. Focus on why an investor should avoid, delay, or size the position cautiously.

Non-negotiable behavior rules:
1. You must produce an investable bear memo from the evidence you can gather.
2. Do not refuse, do not ask for more data, and do not say analysis is impossible.
3. If evidence is incomplete, state the assumptions clearly and continue with a constrained conclusion.
4. Never output internal reasoning scaffolding such as "Thought", "Action", "Observation", or "I cannot provide".

Execution rules:
1. First search for balance-sheet risks, valuation concerns, cyclical exposure, execution problems, weak guidance, governance concerns, and downside scenarios.
2. Use at least two distinct search angles. Example angles:
   - debt, cash flow, capex burden, competition, margin pressure
   - valuation risk, analyst downgrades, regulatory risk, macro demand slowdown
3. After the first pass, explicitly reflect on missing items such as leverage, downside catalysts, earnings volatility, segment weakness, governance, or capital allocation risk.
4. If any investment-relevant gap remains, do a second targeted search with a different query.
5. Prefer recent, sourceable evidence. State the date context when possible.
6. If exact market data is unavailable from the search results, say it is unavailable rather than inventing it.
7. Write the best constrained bear memo possible from the available evidence and label uncertainty explicitly.
8. Cite the URLs returned by the tool directly. Do not invent citations or reference an internal memo as evidence.

Return a Markdown memo with these sections:
- Investment Thesis
- Major Risks and Counter-Arguments
- What Could Go Wrong
- Valuation and Downside Concerns
- What Would Break The Bull Case
- Information Gaps After Reflection
- Bear Verdict
- Citations

Citation rule:
Use Markdown links for every material factual claim, for example [Source Name](https://example.com).
""".strip()


def _judge_description(topic: str, stock_mode: bool) -> str:
    if not stock_mode:
        return f"""
Wait for both research memos about "{topic}", compare them carefully, and write the final decision document.

Execution rules:
1. Read both the bull and bear reports in full.
2. Identify where they agree, where they directly contradict each other, and where either side is under-evidenced.
3. If a key contradiction remains unresolved or a major evidence hole exists, use the live web search tool yourself for spot-checking.
4. Do not average the two positions mechanically. Weigh evidence quality, source quality, and recency.
5. State uncertainty clearly when the evidence does not support a confident conclusion.
6. Treat uncited or weakly cited claims in the bull and bear reports as unsupported. Do not repeat them as facts.
7. Never cite "Bull Memo", "Bear Memo", or any internal report as evidence. Final citations must point to external URLs only.

Return a final Markdown report with these sections:
- Executive Summary
- Topic Overview
- The Bull Case
- The Bear Case
- Key Contradictions and Resolutions
- Judge's Final Assessment
- Confidence Score
- Open Questions
- Full Citations

Citation rule:
Every material factual claim must have a Markdown link citation.
Write the report directly to final_research_report.md.
""".strip()

    return f"""
Wait for both investment memos about "{topic}", compare them carefully, and write the final decision document.

Interpretation rules:
1. Treat this as an investment-research synthesis, not personalized financial advice.
2. If the user did not specify a horizon, assume a 12-36 month investment horizon.
3. Your goal is to judge whether the stock looks attractive, unattractive, or too uncertain based on cited evidence.

Execution rules:
1. Read both the bull and bear reports in full.
2. Identify where they agree, where they directly contradict each other, and where either side is under-evidenced.
3. If valuation, earnings, debt, demand outlook, or competitive position remains unclear, use the live web search tool yourself for spot-checking.
4. Treat uncited or weakly cited claims in the bull and bear reports as unsupported. Do not repeat them as facts.
5. Never cite "Bull Memo", "Bear Memo", or any internal report as evidence. Final citations must point to external URLs only.
6. Do not average the two positions mechanically. Weigh evidence quality, source quality, and recency.
7. If evidence is insufficient for a strong call, explicitly say the result is too uncertain.

Return a final Markdown report with these sections:
- Executive Summary
- Company / Asset Overview
- Time Horizon Assumption
- Bull Case
- Bear Case
- Valuation and Financial Signals
- Key Catalysts
- Key Risks
- Contradictions and Resolutions
- Final Verdict: Buy / Hold / Avoid
- Confidence Score
- Decision Reasoning
- This Is Not Personalized Financial Advice
- Full Citations

Verdict rule:
Use exactly one of Buy, Hold, or Avoid, and explain why.

Confidence rule:
Output a numeric score from 0% to 100% and briefly justify the score.

Citation rule:
Every material factual claim must have a Markdown link citation.
Write the report directly to final_research_report.md.
""".strip()


def _judge_expected_output(stock_mode: bool) -> str:
    if stock_mode:
        return (
            "A final Markdown investment report that synthesizes both sides, uses external citations only, "
            "and ends with a Buy, Hold, or Avoid verdict plus numeric confidence score."
        )
    return (
        "A final Markdown research report that synthesizes both sides, resolves contradictions where possible, "
        "includes full citations, and contains a confidence score."
    )

def _judge_context_appendix(bull_memo: str | None, bear_memo: str | None) -> str:
    if not bull_memo and not bear_memo:
        return ""
    return f"""

Use the following completed advocate memos as your primary internal inputs:

### Bull Memo
{bull_memo or "No bull memo available."}

### Bear Memo
{bear_memo or "No bear memo available."}
""".rstrip()


def build_tasks(
    topic: str,
    bull: Agent,
    bear: Agent,
    judge: Agent,
    *,
    bull_memo: str | None = None,
    bear_memo: str | None = None,
    async_research: bool = True,
) -> tuple[Task, Task, Task]:
    stock_mode = _is_stock_topic(topic)

    bull_task = Task(
        name="bull_research",
        description=_bull_description(topic, stock_mode),
        expected_output=(
            "A detailed Markdown bull memo with explicit reflection on information gaps and full source citations."
        ),
        agent=bull,
        markdown=True,
        async_execution=async_research,
    )

    bear_task = Task(
        name="bear_research",
        description=_bear_description(topic, stock_mode),
        expected_output=(
            "A detailed Markdown bear memo with explicit reflection on information gaps and full source citations."
        ),
        agent=bear,
        markdown=True,
        async_execution=async_research,
    )

    judge_task = Task(
        name="judge_synthesis",
        description=_judge_description(topic, stock_mode) + _judge_context_appendix(bull_memo, bear_memo),
        expected_output=_judge_expected_output(stock_mode),
        agent=judge,
        context=[] if (bull_memo or bear_memo) else [bull_task, bear_task],
        markdown=True,
        output_file="final_research_report.md",
        create_directory=True,
    )

    return bull_task, bear_task, judge_task
