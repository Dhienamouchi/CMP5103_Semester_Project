# Tree of Thoughts on the Game of 24: a small-scale partial reproduction study

CMP5103 Semester Project.

Author: DHIA EDDINE NAMOUCHI. Student number: 2487317.

## Abstract

Yao et al. (2023) propose Tree of Thoughts (ToT), in which a language model proposes intermediate
steps, evaluates them and searches over them. On the Game of 24 they report 74% success for ToT with
beam width 5, against 7.3% for direct (IO) prompting and 4.0% for chain-of-thought (CoT). This project
rebuilds the pipeline with the authors' prompts and search procedure, an exact-arithmetic validator and
a cost-guarded API client, and evaluates it with `gpt-6-luna`. **The ToT comparison could not be run:**
the API account was limited to 50 requests per day and 10 per minute, and one ToT puzzle is estimated to
need more requests than that. ToT is tested offline; two real one-puzzle probes started but neither
finished, so there is **no ToT result**. On ten puzzles IO solved 1 of 10; CoT
solved 1 of the 7 puzzles that were answered. These samples are far too small to rank the two methods.

## 1. Paper summary

A standard prompt produces an answer left to right and cannot return to an early bad choice. ToT treats
reasoning as search over "thoughts", which are units small enough to generate and large enough to judge.
It has four parts: how thoughts are generated, how states are evaluated, which search algorithm is used,
and when to stop. For the Game of 24 a thought is one arithmetic operation that replaces two numbers by
one, so a solution has three operations. The model **proposes** next operations, **values** each new
state as likely or unlikely to reach 24, and breadth-first search keeps the best *b* states per level.

Reported results (GPT-4, temperature 0.7, puzzles 901-1000 of 4nums.com):

| Method | Success |
|---|---|
| IO prompt | 7.3% |
| CoT prompt | 4.0% |
| CoT self-consistency (k=100) | 9.0% |
| ToT, b=1 | 45% |
| ToT, b=5 | 74% |

For IO and CoT these are averages over 100 samples per puzzle. These figures are quoted from the
paper (arXiv:2305.10601v2, Table 2); none of them was produced by this project.

## 2. Methods

**IO.** The authors' five-shot prompt with the puzzle's numbers sorted ascending; one request.

**CoT.** The authors' five-shot prompt whose examples show the three operations; one request.

**ToT-BFS** (ported from the authors' `bfs.py` and `tasks/game24.py`):

1. Four levels: three operations, then the final expression.
2. At each state, one *propose* request; each output line becomes a new state.
3. Each new state is *valued* by 3 independent requests answering sure / likely / impossible, scored
   20, 1 and 0.001 and summed. The paper's text says "maybe"; the authors' code and prompts say "likely".
4. Duplicate states score 0; identical value prompts within a puzzle are reused from cache.
5. The *b* highest states survive (greedy). The answer is the top-ranked final state; the trace also
   keeps all *b* candidates so "any of *b* correct" can be computed.

**Answer extraction** (all methods) is the authors' rule: last line, lowercased, `answer: ` removed,
text before the first `=`.

**Validation.** The expression is parsed with Python's `ast` module (never `eval`), only integers and
`+ - * /` are accepted, each input number must be used exactly once, and the value is computed with
`Fraction`, so `8/(3-8/3)` equals exactly 24.

## 3. Implementation

| Module | Role |
|---|---|
| `game24/` | puzzle generator, exact solver, validator |
| `api/` | OpenAI Responses adapter, response cache, cost ledger, budget guard, retries |
| `methods/` | `io.py`, `cot.py`, `tot_bfs.py`, prompts, extraction |
| `experiments/` | runner and pilot driver with duplicate-run protection |
| `reporting/summarize.py` | validation, accuracy, tokens, latency, cost |
| `scripts/make_results.py` | builds the tables from the committed `results/data/`, first adding any new records from `outputs/raw/` |

CoT self-consistency (`cot_sc.py`) is not implemented.

## 4. Experimental setup

| Setting | Value |
|---|---|
| Model | `gpt-6-luna`, OpenAI Responses API |
| Reasoning effort | `none` (no hidden reasoning; 0 reasoning tokens observed) |
| Temperature | not sent, so the provider default applies |
| Output limit | 128 tokens for IO; 1000 for CoT and ToT |
| Input limit | 2000 for IO, 4000 for CoT and ToT; requests whose prompt exceeds it in bytes are rejected, and the budget reserves for it |
| Retries | only retryable API errors (network, server, rate limit, failed provider response), never a wrong answer (see below) |
| Samples | one per puzzle |
| Puzzles | 10 fixed puzzles: 4 hard, 3 medium, 3 easy (`configs/pilot_io.yaml`) |
| Dataset | 100 generated puzzles, version 2.0.0; difficulty = number of distinct solutions |
| Budget | guard stops at US$8, ceiling US$10 |

All ten puzzles are solvable. The dataset is this project's own, **not** the paper's test set.

**Retry and failure policy.** Waits double from 1 s between retries. IO allows 2 retries. CoT and ToT now
allow 8 (waits of 1 to 128 s); `cot-01` ran **before** that change, with 2. A daily-quota error is not
retried (added after the ToT probes). If a request still fails, the puzzle is skipped, gets no result line
and is reported as *not evaluated* (added after `io-pilot-01`, which stopped at its first error).

### 4.1 What happened during the runs

| Experiment | What happened |
|---|---|
| `io-pilot-01` | Stopped at the third puzzle (0015) with HTTP 400 `invalid_response`. The details were not recorded then; logging was fixed afterwards. Partial, **not used** in the results. |
| `io-pilot-02` | All ten puzzles answered, 0015 first. **Used.** |
| `cot-01` | Seven answered; 0001, 0004 and 0005 failed with HTTP 429 after 3 attempts each. **Used.** The limit that was hit was not logged; later messages suggest the 10-per-minute limit. |
| `tot-probe-01` | b=5, puzzle 0012: 5 attempts, 1 reply, stopped by HTTP 429. No result. |
| `tot-probe-02` | b=1, puzzle 0012: 20 attempts, 7 replies; rejected on the per-minute and then the 50-per-day limit. No result. |
| `cot-fill-*` | Retries of puzzle 0001 only, each rejected on the daily limit; the job was then stopped. No result. 0004 and 0005 were not retried. |

**Repeated attempts.** IO puzzles 0011 and 0012 were answered twice (in `io-pilot-01` and `io-pilot-02`);
0015 was attempted twice (an error, then an answer). CoT puzzle 0001 was attempted again after `cot-01`.
Puzzle 0012 was also used by both ToT probes. Only the answers from `io-pilot-02` and `cot-01` are scored.
Puzzles without an answer are never counted as incorrect.

## 5. Results

Full tables, per-puzzle answers, costs and every API call: [`results/tables.md`](../results/tables.md).

<!-- RESULTS -->

| Method | Ours: correct / evaluated | Incorrect | Incomplete | Not evaluated | Mean tokens in/out | Mean API s | Paper (GPT-4) |
|---|---|---|---|---|---|---|---|
| IO | 1/10 (10%) | 8 | 1 | 0 | 179 / 45 | 1.09 | 7.3% |
| CoT | 1/7 (14%) | 6 | 0 | 3 | 436 / 122 | 0.94 | 4.0% |
| ToT b=1 | not run | - | - | - | - | - | 45% |
| ToT b=5 | not run | - | - | - | - | - | 74% |

<!-- /RESULTS -->

## 6. Extension: how much does answer extraction matter?

The planned extension, ToT with b=1 against b=5, is implemented but could not be run. The extension
carried out instead needs no API calls and uses the real replies: each one is re-scored with a
**lenient** extractor that removes Markdown, normalises typographic operators and takes the *last*
four-number expression. It never searches for a correct one.

<!-- SENSITIVITY -->

| Method | Authors' extraction | Lenient extraction |
|---|---|---|
| IO | 1/10 | 1/10 |
| CoT | 1/7 | 1/7 |

<!-- /SENSITIVITY -->

The scores do not change, so the authors' strict extraction rule does not explain the low accuracy. A
one-off pattern search made while writing also found no valid expression anywhere in a failed reply of
`io-pilot-02` or `cot-01`; that search is not saved as a script or test in the repository.

## 7. Discussion

**Failure types.** IO mostly returned a well-formed expression that broke a rule: it used an extra or
repeated number, or did not equal 24. CoT replies more often failed to give an expression at all, and
several stated that no solution exists, although every puzzle is solvable.

**Why ToT needs so many requests.** A CoT puzzle is one request. A ToT puzzle with b=5 makes one propose
request per kept state and three value requests per new state at every level. This is **estimated**, not
measured, at roughly 60 or more requests per puzzle for b=1 and a few hundred for b=5. The method trades requests for accuracy, and a rate-limited account cannot pay that price even
though the money involved is small (the paper reports US$0.74 per puzzle with GPT-4).

**Limitations**

- No ToT results, so the paper's central claim is **neither confirmed nor contradicted** here.
- Ten puzzles and one sample each: a single puzzle changes accuracy by 10 points.
- Different model, puzzles, sampling and temperature from the paper, so the figures are not comparable.
- The sampling seed is only a label; reruns will not give identical text.
- CoT covers only 7 of the 10 puzzles, and the missing three are not a random subset.

**Next steps.** With a higher request limit, run the commands in section 8 for ToT b=1 and b=5 on the
same ten puzzles.

## 8. Reproduction

PowerShell, from the repository root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --require-hashes -r requirements.lock
python -m pip install --no-deps -e .
python -m pytest                 # offline, no key needed
tot-game24 check-config
tot-game24 verify-dataset
Copy-Item .env.example .env      # then put your OpenAI key in .env

# paid; each needs a new experiment ID
tot-game24 pilot-io --method io      --experiment-id io-run-01  --confirm
tot-game24 pilot-io --method cot     --experiment-id cot-run-01 --confirm
tot-game24 summarize-io --experiment-id io-run-01     # repeat runs are reported on their own
tot-game24 summarize-io --experiment-id cot-run-01
tot-game24 pilot-io --method tot_bfs --breadth 1 --experiment-id tot-b1-01 --confirm
tot-game24 pilot-io --method tot_bfs --breadth 5 --experiment-id tot-b5-01 --confirm
python scripts/make_results.py   # offline: rebuilds the tables, adds new ToT runs to them
```

The raw outputs and cost ledger behind every number are committed in `results/data/`, with checksums in
`results/SHA256SUMS`. `make_results.py` builds the tables from that folder, so it works in a fresh clone.
It adds new records from `outputs/raw/` but never removes or replaces committed ones. The IO and CoT rows
stay tied to the runs described above (the first answer per puzzle counts).

## 9. AI-use declaration

ChatGPT (OpenAI, 2026a) helped me understand the paper, debug, and write and polish this work.
Since I am not a software developer, Claude Code (Anthropic, 2026) helped me write the code and prepared the report under my direction.
I made the main project decisions and reviewed the results. The model evaluated was gpt-6-luna (OpenAI, 2026b).
The prompts and method are from Yao et al. (2023), used under the MIT licence.

## References

1. S. Yao, D. Yu, J. Zhao, I. Shafran, T. Griffiths, Y. Cao, K. Narasimhan. Tree of Thoughts: Deliberate
   Problem Solving with Large Language Models. NeurIPS 2023. arXiv:2305.10601.
2. Code: https://github.com/princeton-nlp/tree-of-thought-llm
3. J. Wei et al. Chain-of-Thought Prompting Elicits Reasoning in Large Language Models. NeurIPS 2022.
4. X. Wang et al. Self-Consistency Improves Chain of Thought Reasoning in Language Models. ICLR 2023.
