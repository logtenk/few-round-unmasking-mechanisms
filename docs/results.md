# Results in detail

Every number here comes from a CSV in [`results/`](../results) or from the per-case records in [`data/`](../data). Terms are defined in [method.md](method.md#glossary). "Published" and "strict" are the two [graders](method.md#graders).

1. [One-forward completion from a scaffold](#1-one-forward-completion-from-a-scaffold)
2. [Oracle commitment: how many forwards are really needed?](#2-oracle-commitment-how-many-forwards-are-really-needed)
3. [Few-round decoding after adaptation](#3-few-round-decoding-after-adaptation)
4. [Commitment schedules: first14](#4-commitment-schedules-first14)
5. [Which revealed tokens allow one-forward completion?](#5-which-revealed-tokens-allow-one-forward-completion)
6. [Predicted instead of gold anchors](#6-predicted-instead-of-gold-anchors)
7. [Plan hints in the prompt](#7-plan-hints-in-the-prompt)
8. [How strongly do predictions depend on each other?](#8-how-strongly-do-predictions-depend-on-each-other)
9. [Negative result: an early learned selector](#9-negative-result-an-early-learned-selector)
10. [Across models and tasks: Dream and MATH](#10-across-models-and-tasks-dream-and-math)

---

## 1. One-forward completion from a scaffold

**Data:** [`data/one_round/`](../data/one_round). 360 training problems, Native600.

| Cities | Problems | Exact after 1 forward | Published | Strict | Scaffold constructed by model (≤ 5 rounds) |
|---|---:|---:|---:|---:|---:|
| 3 | 72 | 72 | 72 | 72 | 71 |
| 4 | 144 | 144 | 144 | 144 | 141 |
| 5 | 144 | 144 | 144 | 144 | 120 |
| **All** | **360** | **360** | **360** | **360** | **332** |

Each record contains the full initial 256-token state, the single round of commitments, the final state and both grades. `verify/verify_results.py` replays all of them.

<p align="center"><img src="../figures/scaffold_discovery.png" width="640" alt="Visible token count falling across deletion sweeps for three example problems"></p>

**How to read it.** This result is conditional: given 14 correct content tokens + EOS at the discovered positions, the rest follows in one forward. The positions were found using the answer. EOS also reveals the answer's length. Construction from all-MASK, with gold-assisted position choice, fails on 28 problems, mostly 5-city ones.

## 2. Oracle commitment: how many forwards are really needed?

**Data:** [`results/oracle_vs_practical.csv`](../results/oracle_vs_practical.csv), [`results/oracle_depth.csv`](../results/oracle_depth.csv). 150 validation problems.

Starting from all-MASK, each round commits **every** position whose current prediction equals the gold token. Token values are always the model's own, so this measures how quickly the model *could* converge if selection were perfect. It is a greedy oracle and not proven minimal.

| Strict correct / 150 | 2 forwards | 4 | 8 | Gap at 2 forwards (95% CI) |
|---|---:|---:|---:|---|
| Native600 · oracle | 115 | 143 | 144 | |
| Native600 · best practical decoder | 19 | 69 | 87 | 64 pp (56–71) |
| Uniform1200 · oracle | 125 | 142 | 144 | |
| Uniform1200 · best practical decoder | 69 | 88 | 102 | 37 pp (29–45) |

"Best practical" is the best of the standard, content-first and first14 decoders, reselected within each bootstrap resample.

**Exact-match depth** (number of oracle forwards until the fill equals the reference):

| Model / cities | Depth ≤ 2 | ≤ 4 | ≤ 8 | Never (stalled) |
|---|---:|---:|---:|---:|
| Native600 / 3 | 48 | 49 | 49 | 1 |
| Native600 / 4 | 44 | 49 | 49 | 1 |
| Native600 / 5 | 21 | 45 | 46 | 4 |
| Uniform1200 / 3 | 49 | 49 | 49 | 1 |
| Uniform1200 / 4 | 48 | 49 | 50 | 0 |
| Uniform1200 / 5 | 28 | 44 | 45 | 5 |

Each row is out of 50. Most 3- and 4-city problems need only 2 oracle forwards; 5-city problems need more.

## 3. Few-round decoding after adaptation

**Data:** [`results/four_model_budget.csv`](../results/four_model_budget.csv) (four models, two decoders, 2–18 rounds); [`data/budget/`](../data/budget) (every generation for Native600 vs Scaffold+content1200 at 2–64 rounds).

Standard confidence decoding, published grader, out of 150:

| Model | 2 | 4 | 8 | 12 | 18 | 64 |
|---|---:|---:|---:|---:|---:|---:|
| Native600 | 25 | 70 | 91 | 94 | 100 | 104 |
| Scaffold + content1200 | 58 | 88 | 105 | 107 | 116 | 118 |
| Uniform1200 | 68 | 90 | 103 | 104 | 111 | — |
| Scaffold-only1200 | 48 | 90 | 106 | 103 | 113 | — |

Paired comparison of Scaffold + content1200 against Native600 (published):

| Rounds | Gain | Newly correct | Newly wrong |
|---|---:|---:|---:|
| 2 | +22.0 pp | 33 | 0 |
| 4 | +12.0 pp | 24 | 6 |
| 8 | +9.3 pp | 21 | 7 |
| 18 | +10.7 pp | 22 | 6 |
| 64 | +9.3 pp | 16 | 2 |

<p align="center"><img src="../figures/few_round_by_city.png" width="640" alt="Few-round accuracy by city count for native600 and scaffold+content1200"></p>

**How to read it.** The uniform control was built to match the scaffold arms in every respect except the token weighting. It is as good as or better than they are at 2–4 rounds. The improvement over Native600 is therefore mainly due to extra training on fully masked inputs, not scaffold weighting. Native600 saw only 10% fully masked inputs. Under the content-first decoder at 18 rounds, the counts are 98 / 123 / 117 / 117, in the same model order as the table above.

## 4. Commitment schedules: first14

**Data:** [`results/first14_vs_content_first.csv`](../results/first14_vs_content_first.csv). Content-first → first14, out of 150:

| Model | Rounds | Published | Strict | Paired 95% CI of change (published) |
|---|---:|---:|---:|---|
| Scaffold + content1200 | 2 | 58 → 77 | 51 → 69 | +6.0 to +19.3 pp |
| Uniform1200 | 2 | 62 → 75 | 51 → 69 | +2.0 to +16.0 pp |
| Scaffold-only1200 | 2 | 47 → 74 | 42 → 68 | +11.3 to +24.7 pp |
| Scaffold + content1200 | 4 | 94 → 96 | 90 → 95 | includes 0 |
| Uniform1200 | 4 | 91 → 88 | 87 → 85 | includes 0 |
| Scaffold-only1200 | 4 | 91 → 92 | 89 → 89 | includes 0 |
| Scaffold + content1200 | 8 | 108 → 100 | 105 → 98 | — |
| Uniform1200 | 8 | 105 → 103 | 102 → 95 | — |
| Scaffold-only1200 | 8 | 111 → 99 | 110 → 100 | −14.0 to −2.0 pp |

A small, content-only first commitment helps every model at 2 rounds, including the uniform model. That points to the schedule itself rather than scaffold training. The change also alters EOS handling and later quotas, so these effects can't be separated. Intervals are not adjusted for multiple comparisons.

## 5. Which revealed tokens allow one-forward completion?

### 5a. Gold-anchor sweep (150 validation problems)

**Data:** [`results/gold_anchor_sweep.csv`](../results/gold_anchor_sweep.csv). Reveal *k* gold tokens, run one forward, grade the fill (strict). The header (text before the first `**Day` line) is never used as an anchor.

14 anchors, strict, out of 50 per city count:

| Anchor pool and placement | Native600 3 / 4 / 5 | Uniform1200 3 / 4 / 5 |
|---|---|---|
| Plan tokens, random | 50 / 50 / 48 | 49 / 50 / 48 |
| Plan tokens, evenly spaced | 50 / 50 / 46 | 50 / 50 / 45 |
| Any itinerary token, random | 50 / 47 / 31 | 50 / 45 / 37 |
| Any itinerary token, evenly spaced | 50 / 45 / 34 | 50 / 46 / 37 |
| Template tokens, random | 47 / 29 / 11 | 49 / 41 / 21 |
| Template tokens, evenly spaced | 47 / 36 / 15 | 49 / 39 / 22 |
| No anchors | 15 / 2 / 0 | 32 / 11 / 0 |

Clustering the plan tokens at the start (the first 14 in reading order) gives 77/150 (native) and 88/150 (uniform), far below the 145–148 from random or spaced placement.

**Smallest *k* reaching 90% strict success:**

| Model / cities | Plan (spaced) | Template (spaced) | Itinerary (spaced) |
|---|---:|---:|---:|
| Native600 / 3 | 4 | 4 | 7 |
| Native600 / 4 | 7 | > 14 | 14 |
| Native600 / 5 | 14 | > 14 | > 14 |
| Uniform1200 / 3 | 2 | 2 | 2 |
| Uniform1200 / 4 | 4 | > 14 | 14 |
| Uniform1200 / 5 | 14 | > 14 | > 14 |

<p align="center"><img src="../figures/anchor_pools.png" width="760" alt="One-forward success versus k by pool and city count"></p>

### 5b. Head-to-head with the discovered scaffold (24 problems)

**Data:** [`results/one_forward_by_reveal_state.csv`](../results/one_forward_by_reveal_state.csv). The 24 problems come from a development panel that has scaffolds. They deliberately include all 3 problems where construction failed, so the sample is harder than average. Published grader:

| Model | All-MASK | Random 14 | Spaced 14 | **Scaffold 14** | Scaffold 14 + EOS | Model's own top-14 |
|---|---:|---:|---:|---:|---:|---:|
| Native600 | 5 | 21 | 20 | **24** | 24 | 4 |
| Scaffold + content1200 | 8 | 22 | 22 | **24** | 24 | 10 |
| Uniform1200 | 10 | 22 | 22 | **24** | 24 | 12 |
| Scaffold-only1200 | 8 | 22 | 22 | **24** | 24 | 13 |

The discovered scaffold is the only placement with a perfect score, but random positions get close. The scaffold's advantage is partly built in, because discovery kept only token sets Native600 could complete.

## 6. Predicted instead of gold anchors

**Data:** [`results/one_forward_by_reveal_state.csv`](../results/one_forward_by_reveal_state.csv), states `random14_model` and `spaced14_model`.

Same 24 problems and the same random/spaced positions, but each revealed value is the model's own all-MASK prediction, with no correction:

| Model | Positions | Anchors correct | Exact after 1 forward (published) | Same positions with gold values |
|---|---|---:|---:|---:|
| Native600 | random | 278 / 336 (83%) | 10 / 24 | 21 / 24 |
| Native600 | spaced | 276 / 336 (82%) | 10 / 24 | 20 / 24 |
| Uniform1200 | random | 278 / 336 (83%) | 11 / 24 | 22 / 24 |
| Uniform1200 | spaced | 281 / 336 (84%) | 15 / 24 | 22 / 24 |

About one wrong anchor in six removes roughly half the benefit. Positions still came from the reference (they need its length), so this is not a fully model-driven decoder.

## 7. Plan hints in the prompt

**Data:** [`results/plan_hints.csv`](../results/plan_hints.csv). The hint is appended to the task text only; the five-shot demonstrations are unchanged.

- **H1:** the correct city order.
- **H2:** the full dated itinerary, e.g. "Porto on days 1–4, Vienna on days 4–10, …".
- **H0w:** a wrong city order, used to check whether models follow hints at all.

Strict correct out of 150:

| Model | Hint | 1 forward | 2 rounds | 4 rounds |
|---|---|---:|---:|---:|
| Native600 | none | 17 | 16 | 65 |
| Native600 | H1 order | 4 | 18 | 102 |
| Native600 | H2 itinerary | 58 | 103 | 146 |
| Native600 | H0w wrong order | 0 | | |
| Uniform1200 | none | 43 | 57 | 88 |
| Uniform1200 | H1 order | 34 | 86 | 122 |
| Uniform1200 | H2 itinerary | 81 | 137 | 144 |
| Uniform1200 | H0w wrong order | 12 | | |

One-forward H2 by city count:

| Model / cities | Strict | Follows the hinted order | Token accuracy | Error rate at positions ≥ 64 |
|---|---:|---:|---:|---:|
| Native600 / 3 | 44/50 | 88% | 99.1% | 2.5% |
| Native600 / 4 | 14/50 | 32% | 91.3% | 16.9% |
| Native600 / 5 | 0/50 | 0% | 77.3% | 37.2% |
| Uniform1200 / 3 | 46/50 | 92% | 99.5% | 1.4% |
| Uniform1200 / 4 | 28/50 | 64% | 94.3% | 11.2% |
| Uniform1200 / 5 | 7/50 | 24% | 82.7% | 28.6% |

**How to read it.** Even when the full plan is in the prompt, one forward cannot reliably write out a long itinerary. Errors concentrate late in the answer, and with 4 rounds the hint becomes almost sufficient. In unhinted all-MASK one-forward fills, 90% (Native600) and 86% (Uniform1200) of wrong tokens are correct text shifted by 1–6 positions; by chance this would be about 5%. Most errors are misalignment, not wrong content. Hinted prompts may be out of distribution. H1 alone *hurts* one-forward accuracy.

## 8. How strongly do predictions depend on each other?

**Data:** [`results/dependence_by_distance.csv`](../results/dependence_by_distance.csv), [`results/dependence_regression.json`](../results/dependence_regression.json). 24 problems, four models.

Committing many tokens in one round is safe only if those predictions don't depend strongly on one another. To measure this, we sampled a token at a "source" position, then measured how much the predicted distribution at every other masked "target" position changes: KL(after ‖ before), in nats, over the full vocabulary.

Mean change by source–target distance:

| State | Model | 1–4 | 5–16 | 17–64 | 65–255 |
|---|---|---:|---:|---:|---:|
| All-MASK | Native600 | 0.565 | 0.450 | 0.288 | 0.129 |
| All-MASK | Uniform1200 | 0.340 | 0.390 | 0.516 | 0.490 |
| 14 gold anchors (random) | Native600 | 0.005 | 0.001 | 0.002 | 0.000 |
| 14 gold anchors (random) | Uniform1200 | 0.006 | 0.003 | 0.002 | 0.001 |
| 14 gold anchors (scaffold) | both | ≈ 0 | ≈ 0 | ≈ 0 | ≈ 0 |

From an empty canvas, revealing one token changes predictions everywhere. For Native600 the effect decays with distance. For Uniform1200 it is *larger* at long range. **Any** 14 correct anchors, whether random, spaced or scaffold, reduce these interactions by two orders of magnitude or more, at all distances. This matches §5: correct anchors pin down the answer, and placement is secondary.

A regression with case fixed effects and controls for entropy and confidence gives the same picture. Coefficients for the random, spaced and scaffold anchor states are essentially equal (−0.084, −0.084, −0.082), and the pooled log-distance slope is small (−0.008). This is exploratory: 24 case clusters, two samples per source, no multiplicity adjustment.

## 9. Negative result: an early learned selector

Before the adapted models existed, we trained a small gating network (284 k parameters) on Native600 hidden states. It predicted which positions to commit, imitating 34 successful scaffold-construction trajectories. On the 150 validation problems it underperformed plain decoding:

| Method | Published correct | Mean forwards |
|---|---:|---:|
| Learned gate (3 seeds) | 45 / 48 / 49 | 2.1–2.7 |
| Standard decoding, 4 rounds | 70 | 4 |

With 34 training trajectories, imitation alone was not enough. A selector for the adapted models has not been trained.

## 10. Across models and tasks: Dream and MATH

**Data:** [`results/crossmodel_completion.csv`](../results/crossmodel_completion.csv), [`results/crossmodel_paired.csv`](../results/crossmodel_paired.csv), [`data/crossmodel/per_state.csv`](../data/crossmodel/per_state.csv).

**Question.** Does one-forward completion from a reused scaffold hold beyond Native600 on trip planning? This was measurement only: no training, no new scaffold search and no remasking.

**Setup.**
- **Problems:** 50 trip training problems (16/17/17 for 3/4/5 cities) and 50 MATH training problems (10 per level). Both are seeded samples with no outcome filtering.
- **MATH scaffolds** come from an earlier deletion search with Dream-v0-Instruct-7B + the VoidPadding adapter. The search kept 31 content tokens + EOS, and a deletion was accepted when every removed token kept gold probability ≥ 0.8 at temperature 0.5 and KL ≤ 0.05. The MATH sample includes only problems where that search reached a scaffold (1,215 of 2,000).
- **Models:** LLaDA-8B-Instruct base (no adapter) and Dream + VoidPadding on both tasks; Native600 on trip only.
- **Conditions:** one forward each, with raw argmax for every MASK before the visible EOS.
  - **A:** nothing revealed.
  - **B:** the scaffold + EOS.
  - **C1, C2:** the same number of gold tokens at seeded random answer positions + EOS.
- **Cross-tokenizer mapping:** a scaffold is the set of characters its tokens cover in the reference answer. In the other tokenizer, every token that overlaps those characters is revealed. The median extra-character ratio is 1.07 (trip → Dream) and 1.04 (MATH → LLaDA), with a maximum of 1.35.
- **Reproduction gates:**
  - Native600 condition B reproduced all 50 saved trip completions token for token.
  - Dream condition B reproduced the original search's saved gold probabilities on all 50 MATH problems, with a maximum |Δ| of 0.0046.

**Exact match, task correctness and paired differences.** Trip correctness uses the published grader (strict in brackets). MATH correctness compares the last `\boxed{}` answer with the target after whitespace, `\left`/`\right` and `\dfrac` normalization.

| Model · task | Exact A | Exact B | Exact C1 / C2 | Correct B | Correct C1 / C2 | B − A (95% CI) | B − mean C (95% CI) |
|---|---:|---:|---:|---:|---:|---|---|
| Native600 · trip | 3 | **50** | 39 / 43 | 50 [50] | 43 / 45 | +0.94 [0.86, 1.00] | +0.18 [0.10, 0.27] |
| LLaDA base · trip | 0 | **17** | 2 / 1 | 37 [32] | 21 / 15 | +0.34 [0.22, 0.48] | +0.31 [0.17, 0.45] |
| Dream · trip (mapped) | 0 | **28** | 13 / 14 | 33 [29] | 17 / 17 | +0.56 [0.42, 0.70] | +0.29 [0.17, 0.41] |
| Dream · MATH | 0 | **33** | 4 / 4 | 46 | 34 / 29 | +0.66 [0.52, 0.78] | +0.58 [0.44, 0.71] |
| LLaDA base · MATH (mapped) | 0 | **23** | 2 / 2 | 39 | 22 / 24 | +0.46 [0.32, 0.60] | +0.42 [0.29, 0.55] |

The differences are in exact-match rate, with 95% CIs from a paired problem bootstrap.

**By difficulty (exact B):**
- **Dream · trip:** 15/16, 11/17 and 2/17 for 3/4/5 cities.
- **LLaDA base · trip:** 9/16, 7/17 and 1/17.
- **Native600:** 16/16, 17/17 and 17/17.
- **MATH, Levels 1→5:** Dream 8, 7, 8, 5, 5 and LLaDA base 9, 7, 3, 1, 3 (out of 10 each).

**How to read it.**
- **Scaffold positions matter beyond answer content.** Revealing the same number of gold tokens at random positions does much worse for every model.
- **Native600 is the exception in how well random positions work** (39–43/50 on trip), consistent with §5.
- **Exact completion is model-specific.** Native600 completes every answer, but the same trip tokens give LLaDA base only 17/50. Dream completes only 33/50 from scaffolds its own search produced: the acceptance rule was probabilistic, so it never required every argmax to be gold.
- **Final answers survive when wording slips.** Task correctness is well above exact match on MATH (46 vs 33 for Dream), because many misses change wording but keep the final answer.
- **With nothing revealed, one forward fails everywhere.** 86–94% of wrong tokens in all-MASK trip fills are correct text shifted by 1–6 positions.

**Independent audit.** A second, independently written scorer ([`data/crossmodel/independent_audit.json`](../data/crossmodel/independent_audit.json)) agrees on every exact judgment (1,000/1,000) and on 199/200 MATH answers. The exception is one LLaDA base, C1 response whose last `\boxed` has no braces (`\boxed at least 42 words`), after an earlier `\boxed{425}`. The pre-registered rule takes the last `\boxed` and finds no answer, so 22/50 is reported. A fallback to the earlier box would give 23/50. Scaffold results are unaffected.
