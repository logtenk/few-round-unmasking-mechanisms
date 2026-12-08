# Limitations and scope

These results come from a focused research project. They are careful about what they measure, but they are not a finished method. Please read them with the following in mind.

## What the numbers count

- **Forwards, not wall-clock time.** Every budget is a count of model forwards. Generations ran on RTX 5090 GPUs, but not always on the same physical card, and timing was never compared in a controlled, paired way. We claim no speedup.
- **Fixed 256-token canvas.** Every forward processes the full canvas. Fewer rounds would only translate into a speedup if per-round cost stays the same.

## Data and evaluation

- **Synthetic, narrow task.** Trip planning with 3–5 cities and answers of 92–170 tokens. We haven't tested whether the findings carry over to longer or less structured outputs.
- **The validation panel is not a clean test set.** The 150 validation problems have no structure in common with the training problems. They were used repeatedly for checkpoint selection and analysis, though, so a fresh held-out set could give lower numbers.
- **The official NATURAL PLAN test set was not evaluated** in these experiments.
- **Two graders can disagree.** "Published" is the NATURAL PLAN evaluator; "strict" also checks dates against the reference. Both are always reported; strict is usually a few cases lower.
- **Small subsets.** Some studies (§5b, §6 and §8 in [results.md](results.md)) use 24 problems chosen to include known-hard cases. Treat them as directional.

## Scaffolds

- **Scaffolds are found using the answer.** Discovery and construction both use the reference. The 360/360 result is *conditional* on being given the right 15 tokens.
- **Scaffold problems are training problems.** The 360 scaffold cases come from the training split.
- **The visible EOS reveals the answer length,** which is extra information.
- **A discovered scaffold is one working scaffold,** not the best possible one and not an upper bound for any learned selector.
- **Selection bias.** The scaffold search kept only token sets that Native600 could complete. Its perfect score against random anchors is therefore partly built in.

## Training comparisons

- **One seed per arm.** Run-to-run variance is unknown.
- **The scaffold arms change several things at once compared with Native600:**
  - more updates;
  - 100% fully masked inputs;
  - a different token weighting;
  - no padding loss;
  - a different learning-rate schedule.

  The uniform control isolates token weighting only.
- **Continued training is not uniformly better.** Going from 600 to 1,200 updates lowered training loss but *raised* mean validation loss, while accuracy still improved slightly. That suggests some overfitting alongside useful learning.

## Cross-model check

- **Small and in-sample.** There are 50 training problems per task and one seed, so the intervals are descriptive.
- **Selected MATH problems.** MATH problems were drawn only where the Dream search reached a scaffold (1,215 of 2,000), which favours problems Dream finds tractable.
- **Mapped scaffolds reveal a little more text** than the source scaffold (median 4–7% more characters, at most 35%).
- **Untuned models.** Neither LLaDA base nor Dream + VoidPadding was adapted to trip planning.
- **Different densities.** MATH scaffolds cover about 30% of the answer; trip scaffolds cover about 12%.

## Interpretation

- **Oracle and gold-anchor results are diagnostics, not methods.** They show what a perfect selector *could* achieve; no real decoder has achieved it.
- **Dependence measurements are exploratory.** KL changes are estimated from two samples per source position on 24 problems. A low KL alone does not mean predictions are safe to commit together.
- **Confidence intervals are descriptive.** Most are paired case bootstraps without multiple-comparison adjustment. In the gold-anchor study, only seven pre-specified contrasts were confirmatory, with exact McNemar tests and a Holm adjustment.

## Not yet done

- A learned position selector for the adapted models. An earlier selector on Native600 underperformed plain decoding.
- A second training seed for the matched arms.
- Evaluation on longer outputs or other tasks. The cross-model check (results §10) is a small first step: 50 training problems per task, one seed.
