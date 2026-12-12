# Design

The agent helps an analyst find US airports where a terminal expansion or renovation is most likely to pay off. One rule shapes the design: **code computes every number; the language model only decides what to compute and explains the result.** Investment figures must be reproducible and auditable, and language models invent plausible numbers.

## Architecture

```mermaid
flowchart LR
    subgraph Sources["Public data"]
        T100["BTS T-100<br/>per airport (API)"]
        SEG["BTS T-100 Segment<br/>per route (web form)"]
        OT["BTS On-Time<br/>(monthly files)"]
        OA["OurAirports<br/>(CSV)"]
    end
    ING["ingest/build_db.py<br/>one command"]
    DB[("data/airports.db<br/>SQLite, 12 months")]
    CFG["config/scoring.yaml<br/>weights, regions"]
    CORE["core/<br/>metrics and score<br/>plain Python"]
    TOOLS["agent/tools.py<br/>6 tools"]
    UI["app.py (Streamlit)<br/>cli.py, evals/"]
    AGENT["agent/agent.py<br/>ask()"]
    LLM["Gemini<br/>agent/llm.py"]
    GUARD["agent/guard.py<br/>number check"]

    T100 & SEG & OT & OA --> ING --> DB --> CORE
    CFG --> CORE --> TOOLS
    UI -->|question and history| AGENT
    AGENT <-->|messages, tool schemas| LLM
    AGENT -->|tool calls| TOOLS
    AGENT -->|answer and tool results| GUARD

    classDef model fill:#fde68a,stroke:#b45309,color:#111
    class LLM model
```

The model (highlighted) is the only part that is not deterministic. Every figure it quotes comes from the tools, which run plain Python over a local snapshot.

- **Data:** four public sources, pulled by code with one command into one SQLite file. Every metric covers the same twelve months, September 2025 to August 2026, the latest the BTS has published.
- **No live data, on purpose:** an expansion is a decision over decades. A live feed, or a single month, would let one storm move the ranking.
- **One agent, three callers:** the Streamlit chat, the terminal chat and the evals all call the same `ask()`.

What happens when a question is asked:

```mermaid
sequenceDiagram
    actor U as User
    participant A as ask() in agent.py
    participant M as Gemini
    participant T as Tools (tools.py over core/)
    participant G as Number check (guard.py)

    U->>A: question and the conversation so far
    loop while the model asks for a tool (at most 6 model calls)
        A->>M: conversation and the 6 tool schemas
        M-->>A: tool call, e.g. rank_airports(region=new_england)
        A->>T: run the tool
        T-->>A: JSON with values, period and source
    end
    A->>M: conversation with the tool results
    M-->>A: answer in text
    A->>G: answer and every tool result so far
    alt every number traces to a tool result
        G-->>A: pass
    else some numbers do not
        A->>M: rewrite with tool-result numbers only (one round)
        M-->>A: new answer
        A->>G: check again
        G-->>A: pass, or a warning that lists the numbers
    end
    A-->>U: answer, plus the tool calls and their tables
```

The conversation kept between turns includes the tool calls and results, so a follow-up such as "and Seattle?" can use the earlier figures, and its numbers are checked too.

## Scoring methodology

**What is measured.** Revenue, construction cost and terminal size have no uniform public source. So the score measures **demand pressure on existing capacity** as a proxy for where an expansion pays off: many passengers, growing demand, full planes and a crowded airfield. Answers say so.

| Pillar | Metrics (higher means more pressure) |
|---|---|
| Demand size | departing passengers |
| Growth | change in departing passengers against 2019, and against the year before |
| Capacity pressure | load factor (passengers / seats); departing flights per day per runway |
| Congestion | taxi-out time, April to October; NAS delay minutes per arriving flight |

```mermaid
flowchart LR
    R["8 raw metrics<br/>per airport, 12 months"] --> P["Percentile 0-100<br/>against 228 peer airports"]
    P --> PL["4 pillar scores<br/>average of their metrics"]
    PL --> S["Score 0-100<br/>weighted sum"]
    W["Weights<br/>a profile, or the user's"] --> S
    S --> O["Ranking, breakdown<br/>and sensitivity check"]
```

1. Each metric becomes a **percentile against a national peer set**: the 228 US airports with at least 100,000 departing passengers. Percentiles put minutes, percentages and passengers on one scale, and giants like ATL do not stretch it. The raw value is always shown next to the percentile, because a percentile hides how big a gap is.
2. A **pillar** is the average percentile of its metrics.
3. The **score** (0 to 100) is the weighted sum of the pillars. The weights sum to 1:

| Profile | Size | Growth | Capacity | Congestion | For questions about |
|---|---|---|---|---|---|
| `expansion` | 0.25 | 0.25 | 0.25 | 0.25 | strong candidates for expansion |
| `unmet_demand` | 0 | 0.2 | 0.4 | 0.4 | unmet demand |

Unmet demand cannot be observed: a passenger who found no seat leaves no record. So that profile weighs the signs of it and leaves out size, since a small airport can be just as constrained. The user can change the weights from the chat, or set their own view in the "What if" window: four sliders that always add up to 100%, and the ranking redone in code at every move, with no model call, each airport's move shown against the default weights. The code rejects unknown pillars and negative weights, and rescales the weights to sum to 1, whatever the model sends.

- **Missing data is never filled with zero.** The pillar is dropped for that airport, the other weights are rescaled, and the airport is flagged low-confidence. 13 of the 228 peers have no On-Time data, so no congestion pillar.
- **Sensitivity:** every ranking is rerun with each weight moved 10 points up and down, and the answer says which airports stay in the top three. In New England, BOS and BGR hold in all 8 variations while third place moves.
- **Example, SFO on unmet demand:** score 82.1, 6th of 228. Congestion contributes 39.6 (NAS delay of 10.6 minutes per arrival, the highest of the peers), capacity pressure 35.9, growth 6.6 and size 0. Passengers are still 4.9% below 2019, so the data says SFO is held back by its airfield, not by growing demand.

**Choices inside the metrics:**

- **Congestion that belongs to the airport:** taxi-out counts April to October only, because winter de-icing made Burlington look more congested than Boston. Departure delays are left out, because 73% of delay minutes are caused by airlines or late aircraft.
- **Twelve-month totals:** totals are summed over the twelve months and ratios are computed from the sums, so a quiet month weighs less than a busy one.
- **Departing passengers:** about half the total an airport publishes, so answers do not compare the two.
- **Long-haul** (the Anchorage question) means over 4,000 km (2,485 miles), with 3,000 miles shown too, and passenger flights split from all-cargo flights: 41.1% of all ANC departures, but 9.5% of passenger flights.

## Where and how AI is used

**The model** (Gemini 3.8 Flash, through its OpenAI-compatible API) does the language work:

- **Understands the question:** which profile, which region or airports, what "LA" or "that one" refers to.
- **Picks the tool calls** from six general tools, so new questions work, not only the four examples: `find_airports`, `get_airport_metrics`, `rank_airports`, `explain_score`, `route_distance_breakdown`, `get_methodology`.
- **Explains** which pillar and metric drive a result, and which assumptions matter.
- **Handles each type of question** as the system prompt sets out: ambiguous ("Portland"), no data (gate counts, forecasts), "right now", general knowledge, unrelated, and attempts to change the rules.

**It never computes.** No sums, differences or averages: a comparison of two airports comes back from a tool with the differences already computed.

**What must not fail is enforced in code, not only in the prompt:**

- **The number check:** every number in the answer must round from a number in a tool result. "26.5 million" passes for 26,498,215; "31" does not. The model gets one rewrite, then the answer carries a warning that names the numbers.
- **Weights** are validated in code.
- **A bad tool call** returns an error that the model can read and correct.
- **At most 6 model calls** per question, and 3 more for the one rewrite. The last call carries a note to answer from the results so far, so a question that needs many lookups still gets an answer.

**Evals:** 13 conversations with deterministic checks measured each change. The fixes they led to cut needless `find_airports` calls from 4 to 0, and cut answers needing a number rewrite from 13 to 5, over 28 questions on each side.

## Key trade-offs

| Choice | Why | Cost |
|---|---|---|
| Demand pressure as the proxy for profit | Uniform public data exists for it | Revenue, cost and gates are not in the score; answers say so |
| Historical snapshot, no live data | Reproducible answers; an investment should not depend on today's weather | Cannot answer "is SFO delayed now"; every answer states its period |
| National percentiles | One scale for every unit, stable even in a small region | They hide the size of gaps, so raw values are shown too |
| Number check in code | An invented number is the worst failure in an investment tool | The model cannot do even simple arithmetic; a false alarm costs a model call |
| Tables and tools, not RAG | The questions are numeric: filter, rank, compare | No "why" from written sources such as airport master plans |
| On-Time data for congestion | The best public measure of taxi-out and delay causes | Large US airlines only; 13 peers lack the pillar and are flagged |
| Route data from the BTS web form | The Anchorage question needs distances, which have no API | Breaks if the form changes; the build stops rather than save bad data |
| No streaming | The number check needs the whole answer first | A wait of about 20 seconds, up to a minute |

## Uncertainty, and how it is shown

- **Weights are a judgment:** the sensitivity check shows which ranks survive other reasonable weights.
- **Coverage gaps:** an airport missing a pillar is flagged low-confidence, and the missing pillar is named.
- **Data differences:** T-100 runs 0.5% to 2.3% below airports' own counts in the checks made. In August 2026 the BTS changed Palm Beach's code from PBI to DJT in some tables only; the code counts both as DJT.
- **The model varies** between runs in how many tools it calls. The rankings and figures do not vary, because code computes them.

Each answer states its period, its sources and the limits that matter for it. The sidebar states the scope, in sections that open on demand, and the PDF report of a conversation carries the same scope with the answers.

## Voice: the plan

Planned, not built. It comes in three steps, each usable on its own.

1. **Speaking a question.** Streamlit's chat input has a microphone button (`accept_audio=True`). The recording goes to the same Gemini model, through the same API and key, with a request to transcribe it. A test with a spoken "Compare LA and Santa Ana airport congestion levels." came back word for word in 5.6 seconds. The transcript is shown as the user's message, so a misheard airport can be seen and corrected, and then it goes to `ask()` like typed text: the tools, the number check and the PDF do not change. The work: one function, `transcribe(audio) -> str`, and eval cases with recorded questions full of codes and names (BDL, Tweed New Haven).
2. **Hearing the answer.** Read out only the first paragraph, the direct answer the prompt already puts first, because tables and lists do not work by ear. It has passed the number check, so nothing unchecked is spoken. The browser's own speech synthesis needs no key and no server; a hosted voice sounds better and costs a call.
3. **A real-time voice agent**, on the phone, is a different architecture: audio streamed both ways, turn-taking, and the caller cutting in. It meets the number check head-on, since the check needs the whole answer before any of it is said. The way through: a short holding line while the tools run ("let me pull the numbers"), then only the checked direct answer spoken, and the tables sent afterwards as a link or the PDF. A wait of 20 seconds is too long for a call, so this step also needs a faster model and fewer model calls per question.
