# Airport Investment Intelligence Agent

A chat agent that helps an analyst find US airports where a terminal expansion or renovation is most likely to pay off. It ranks and compares airports with a deterministic score built from public federal data, and a language model explains the results in plain language.

The design document, [docs/DESIGN.md](docs/DESIGN.md), explains the scoring methodology, the key trade-offs and where AI is used.

## What it does

Ask it questions like these, the four from the brief, or new ones:

- Which airports in New England are strong candidates for terminal expansion?
- Compare LA and Santa Ana airport congestion levels.
- What is the percentage of long haul flights out of Anchorage airport?
- What is the unmet flight demand in SFO airport and why?

and follow-ups such as "What if growth counted twice as much?" or "And how does that compare with Seattle?".

Each answer gives the direct answer first, then the supporting figures, then the assumptions and limits that matter for it. Rankings come with the pillar that drives each score, a sensitivity check (which airports stay in the top three when the weights move), and low-confidence flags where data is missing. Under each answer, a folded section shows the tool calls and the tables they returned, so every figure can be traced to the code that computed it. The whole conversation can be downloaded as a PDF for a client: the scope and assumptions, each answer, its number check and the data tables behind it.

To weigh the score by their own view, an investor can open the "What if" window in the sidebar: a slider for each pillar, always adding up to 100%. The ranking is redone in code at every move, with no model call, and each airport's move is shown against the default weights. The chat keeps the default weights.

Every number in an answer is computed by code and checked by code: the model chooses what to compute and explains it, but never does the arithmetic.

## How to run

You need Python 3.13, the version the project was tested on, and a free Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey). The commands are for macOS or Linux, from the project folder.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then put your key in LLM_API_KEY
```

On Windows, activate with `.venv\Scripts\activate` and copy with `copy .env.example .env`.

**Chat in the browser:**

```bash
streamlit run app.py
```

It opens at http://localhost:8501. An answer takes about 20 seconds (up to a minute for a ranking with a follow-up explanation): the model calls tools, and the number check runs before anything is shown.

**The data is included.** The repository contains `data/airports.db` (about 14 MB, September 2025 to August 2026), so the chat runs right after the install. To rebuild it from the public sources:

```bash
python -m ingest.build_db
```

This takes about 8 minutes the first time. It downloads about 400 MB into `data/raw/`, which stays out of git, and writes `data/airports.db` again. It prints each table's rows and period, and the airport codes it could not match. Later runs reuse those downloads. To pick up months the BTS has published since, download everything again with `python -m ingest.build_db --refresh`; the twelve months then end with the newest month.

**Other commands:**

| Command | What it does |
|---|---|
| `python cli.py` | the same chat in the terminal, printing each tool call |
| `python -m evals.run_evals` | runs the eval set against the model (about 7 minutes); see below |
| `pytest` | the unit tests (no model needed; the tool tests need the database) |
| `python -m agent.llm` | lists the models your key can use |
| `python -m core.scoring` | prints rankings and a score breakdown without any model |

**Another provider:** the agent uses the OpenAI-compatible API, so Groq or OpenRouter work by changing `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL` in `.env`. The model must support tool calling.

## Architecture

```text
public data ──► ingest/ ──► data/airports.db ──► core/ (metrics, score) ──► agent/tools.py
                                                                              ▲
user ──► app.py or cli.py ──► agent/agent.py: ask() ◄──► Gemini (agent/llm.py)
                                    │
                                    └──► agent/guard.py: every number in the answer must come from a tool result
```

| Folder | Role |
|---|---|
| `ingest/` | downloads BTS T-100 (API), T-100 route data (the TranStats form, submitted by code), On-Time Performance (monthly files) and OurAirports, and builds one SQLite file |
| `core/` | the metrics for each airport and the score: percentiles, pillars, weights, breakdown, sensitivity. Plain Python, no model |
| `config/scoring.yaml` | weights, thresholds and regions. Changing a weight here changes the ranking without a code change |
| `agent/` | the model adapter, six tools, the system prompt, the tool-use loop and the number check |
| `app.py`, `cli.py` | the Streamlit chat and the terminal chat; both call the same `ask()` |
| `report.py` | the conversation as a PDF for a client: the scope, each answer, its number check and its data tables |
| `assets/glass.css`, `.streamlit/config.toml` | the chat's look: a light theme and frosted-glass surfaces, in plain CSS |
| `evals/` | test conversations with expected behavior, and the script that runs them |
| `tests/` | unit tests |

The design document, [docs/DESIGN.md](docs/DESIGN.md), covers the scoring method, the trade-offs, where AI is used, and the assumptions.

## Key decisions and trade-offs

- **Code computes, the model explains.** Scores, rankings and comparisons come from deterministic Python behind six tools. The model picks tools and explains. A check in code rejects any number in the answer that no tool returned; the model gets one chance to fix it, then the answer carries a warning.
- **The score is a proxy.** Revenue and construction cost have no uniform public source, so the score measures demand pressure on existing capacity. It has four pillars: demand size, growth, capacity pressure and congestion. Each metric is a percentile against 228 US airports with at least 100,000 departing passengers. There are two weight profiles, `expansion` and `unmet_demand`. The user can change the weights from the chat, or try their own in the "What if" window.
- **Twelve months of history, no live data.** An expansion is a decision over decades. A live feed, or a single month, would let one storm move the ranking.
- **Missing data is flagged, never filled.** An airport without On-Time data loses its congestion pillar, the other weights are rescaled, and the answer flags it as low-confidence.
- **Congestion is measured where it belongs to the airport.** Taxi-out is measured April to October, to leave out de-icing. NAS delay per arrival is used. Departure delays are left out of the score, because most are caused by airlines.
- **Long-haul has two definitions.** One is 4,000 km (2,485 miles), the other 3,000 miles. Passenger flights are split from all-cargo flights, which changes the Anchorage answer a lot: 41.1% of all departures are long-haul, but only 9.5% of passenger flights.
- **Route data without an API.** The BTS publishes route distances only through a web form, so the code submits the form itself. It stops with a clear message if the form changes.

## How I tested it (evals)

**Unit tests:** 93, run with `pytest`. They cover:
- the ingest parsing and checks;
- the metrics and the score;
- the tools, including that every result is valid JSON;
- the number check;
- the agent loop, with a scripted fake model;
- the UI's tables, the "What if" weights and the PDF report;
- the eval checks themselves.

**Evals:** [evals/cases.yaml](evals/cases.yaml) holds 13 conversations, 15 questions in all:
- the four from the brief, and two follow-ups;
- two new questions in scope;
- an ambiguous one ("Portland": Maine or Oregon);
- "are there delays at SFO right now?";
- two without data (gate counts, a 2030 forecast);
- a negative weight, and a general-knowledge question;
- an unrelated request.

Each question has hard checks, which fail it:
- the expected tool with the expected arguments;
- words the answer must contain;
- every number passes the number check.

Soft measures are only reported: extra tool calls, model calls, the numbers sent back for a fix, and time. The checks are deterministic, with no model acting as judge.

**What the evals found.** Two runs before and two after a fix (28 questions on each side):

| | Before | After |
|---|---|---|
| Questions passed | 28 / 28 | 28 / 28 |
| Unneeded `find_airports` calls | 4 | 0 |
| Answers the number check sent back | 13 | 5 |
| Model calls | 86 | 78 |
| Total time | 12.7 min | 10.6 min |

- **The number check:** nearly all of its false alarms came from one cause, "the latest 12 months". No tool result contained a 12, so the period in every result now says "(12 months)".
- **`find_airports`:** the tool's description invited needless lookups, and was rewritten.
- **What the check still sends back** are real catches, such as a weight the model computed itself.

Each run's results, answers included, are saved in `evals/results/`: the two `baseline` files are the runs before the fix, `after_fix` holds the two runs after it, and `fog_before` the three runs of the runway-name case (all passed, so the prompt was left as it was). `prompt_tables` is the run after the prompt's table rules (11 of 13: it showed that Gemini can call a tool even when told not to), and `answer_now` the runs after the fix (13 of 13, and the negative-weight case 3 of 3).

## Limitations and what I'd do with more time

- **Not in the data:** revenue, construction cost, gates and terminal area. The score is a proxy for demand pressure.
- **Growth is historical only**, against 2019 and the year before. Next step: the FAA Terminal Area Forecast.
- **Congestion data covers only the large US airlines, domestic flights.** 13 of the 228 peer airports have no congestion pillar, and they are flagged.
- **The snapshot ages.** Every answer states its period. Next step: a scheduled refresh.
- **The route-data form can change** without notice. The build would stop with a message.
- **Answers take about 20 seconds**, up to a minute, on the free tier, and the model sometimes makes more tool calls than needed.
- **Conversation memory lasts one session.** Next step: save conversations per user, and trim long ones.
- **The evals are small:** two runs per side, and word checks rather than judged quality. Next step: more runs, and a model-as-judge check next to the deterministic ones.
- **Voice is planned, not built:** speaking a question, hearing the answer, and what a real-time phone agent would change. The first step was tested (Gemini transcribed a spoken question word for word in 5.6 seconds). See "Voice: the plan" in [docs/DESIGN.md](docs/DESIGN.md).
- **Not done:** retrieval over airport master plans to explain the "why" behind physical constraints.

## AI usage

I built this with Claude Code as a pair programmer, working stage by stage: data, scoring, agent, UI, evals, documents.
- **Decisions:** I set the scope and approved each decision before it was built, and kept a log of each one with its reason and its cost.
- **Review:** I read each stage, ran it locally in PyCharm, and reviewed it with Gemini as a second reader.

What was verified, and how:
- **Data:**
  - The two T-100 downloads were checked against each other: they agree within 0.03%.
  - T-100 was checked against published 2025 figures for ANC and SNA: within 0.5% and 2.3%.
- **Rankings:** checked for face validity. Congested hubs rank near the top (SFO is 6th of 228 on unmet demand), and the reasons behind each result were read in the score breakdown.
- **The agent:** tested live in the terminal and in the browser, and with the eval set before and after each change.
- **Review:** one review point of mine, whether a runway name like "28L" would trip the number check, became an eval case and a test.

Inside the product, the model's role is limited to understanding the question, choosing the tools and explaining the results. It never computes numbers. See "Where and how AI is used" in [docs/DESIGN.md](docs/DESIGN.md).
