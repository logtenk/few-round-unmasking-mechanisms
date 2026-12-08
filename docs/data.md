# Data files

Everything here is saved output from completed runs. None of it requires running a model to read or check.

## `data/corpus/`: the synthetic task

| File | Rows | Contents |
|---|---:|---|
| `train.jsonl` | 1,500 | Training problems (300 / 600 / 600 for 3 / 4 / 5 cities) |
| `validation.jsonl` | 150 | The evaluation panel used throughout (50 per city count) |
| `statistics.json` | | Split-level statistics |

Useful fields:

| Field | Description |
|---|---|
| `id` | Problem ID |
| `num_cities` | 3, 4 or 5 |
| `problem` | Task text |
| `reference_solution` | Reference answer |
| `cities`, `durations` | `**`-separated city names and stay lengths, used by the grader |
| `solver_order` | City order in the solution |
| `solver_solution_count` | Number of valid orders (1 for all but 13 problems) |
| `content_length` | Answer length in tokens |
| `structure_group_id` | Groups renamed variants of the same structure; splits never share a group |
| `demonstration_ids`, `prompt_sha256` | Which NATURAL PLAN five-shot examples formed the prompt, and its hash |

The full prompt text and token IDs are omitted because they embed the NATURAL PLAN demonstrations.

## `data/one_round/`: scaffold → one forward (360 training problems)

- **`one_round_cases.json`**: one record per problem. Fields:
  - `scaffold_positions`: 15 positions;
  - `initial_state`: the 256 token IDs, with `126336` = MASK;
  - `gold_tokens`: the reference answer as token IDs;
  - `completion`: the single round of committed positions and tokens, the final state, the response and both grades;
  - `construction_verified` / `construction_rounds`: whether, and in how many rounds, the model produced the scaffold itself.
- **`one_round_cases.csv`**: a one-line-per-problem summary.
- **`one_round_summary.json`**: totals by city count.

## `data/budget/`: few-round decoding (Native600 vs Scaffold + content1200)

- **`budget_cases.jsonl`**: 1,800 generations: 150 problems × 6 budgets (2, 4, 8, 12, 18, 64) × 2 models. Each has the response, the final 256-token state and both grades.
- **`budget_cases.csv`**: the same, scores only.
- **`budget_comparison.csv`**: aggregate scores per budget, with paired gains and bootstrap intervals.
- **`budget_results.json`**: the full original analysis, including the per-city breakdown.
- **`validation_cases.json`**: the problem fields the graders need.

## `data/demo_cases.json`

The three demo problems (one each for 3, 4 and 5 cities), with every deletion sweep of the scaffold search. For each candidate it records the local and global gold probabilities and the KL, plus the construction replay and the completion. `demo/scaffold_demo.html` embeds the same data.

## `results/`: compact tables

| File | Used in |
|---|---|
| `four_model_budget.csv` | Four models × standard / content-first decoding × 2–18 rounds |
| `first14_vs_content_first.csv` | First14 schedule comparison |
| `oracle_vs_practical.csv` | Oracle commitment vs the best real decoder |
| `oracle_depth.csv` | Histogram of exact-match oracle depth |
| `gold_anchor_sweep.csv` | One-forward success for every pool × placement × *k* |
| `plan_hints.csv` | Plan-in-prompt hints at 1 / 2 / 4 rounds |
| `one_forward_by_reveal_state.csv` | 24-problem reveal-state comparison, including predicted anchors |
| `dependence_by_distance.csv` | Prediction-change KL by distance |
| `dependence_regression.json` | Exploratory fixed-effects regression |
| `crossmodel_completion.csv` | Cross-model check: exact / task-correct counts, Wilson 95% CIs, token accuracy and shift-error fraction per model × task × condition |
| `crossmodel_paired.csv` | Cross-model check: paired B − A and B − mean(C) exact-rate differences with bootstrap CIs |

Model names in the files: `native600`, `content1200` (Scaffold + content1200), `uniform1200`, `scaffoldonly1200`. Token IDs: MASK `126336`, EOS `126081`, end-of-turn `126348`.

## `data/crossmodel/`: cross-model, cross-task check

- **`per_state.csv`:** one row per (model, task, problem, condition), 1,000 rows. It has no prompts and no answer text. Columns:
  - `model`: `llada_native600`, `llada_base` or `dream_void` (Dream + VoidPadding).
  - `task` (`trip` / `math`) and `stratum` (city count or MATH level).
  - `condition`: `A_allmask`, `B_scaffold`, `C1_random` or `C2_random`.
  - `k`: revealed content tokens. `mapped`: 1 if the scaffold was translated from another tokenizer. `extra_char_ratio`: characters revealed relative to the source scaffold (B only).
  - `exact`, plus `published` / `strict` for trip and `boxed_correct` for MATH. `task_correct` is the published grader for trip and `boxed_correct` for MATH.
  - `token_accuracy`, `wrong_tokens` and `shift_errors` (wrong tokens equal to the gold token 1–6 positions away), over masked answer positions.
  - `response_tokens` and `reference_tokens`.
- **`independent_audit.json`:** counts recomputed by a separately written scorer, plus every disagreement with `per_state.csv`.

Token IDs for Dream: MASK `151666`, EOS `151643`.
