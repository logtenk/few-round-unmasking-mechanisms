# Scaffolds for few-step diffusion language generation

**Can a diffusion language model write a whole answer in one or two steps if it first gets a handful of the right tokens?**
We studied this mainly on a trip-planning task with [LLaDA-8B-Instruct](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct), then checked it on a second model ([Dream-7B](https://huggingface.co/Dream-org/Dream-v0-Instruct-7B)) and a second task (MATH).
In short: yes, if those tokens are correct. Getting them correct is the hard part.

<p align="center">
  <img src="figures/scaffold_demo.gif" width="760" alt="Animated replay: a reference answer is reduced to a 15-token scaffold, then completed in one forward pass">
</p>

<p align="center"><em>A saved replay: tokens are deleted from a known answer until only 14 content tokens and the end marker remain.
One model forward then rebuilds the exact answer. Open <a href="demo/scaffold_demo.html">demo/scaffold_demo.html</a> to step through it yourself.</em></p>

---

## Contents

- [Background](#background)
- [Key findings](#key-findings)
- [What this does *not* show](#what-this-does-not-show)
- [Outlook](#outlook)
- [Repository layout](#repository-layout)
- [Verify the numbers](#verify-the-numbers)
- [Further reading](#further-reading)
- [License](#license)

## Background

A masked diffusion language model starts from an answer made entirely of `[MASK]` tokens. In each **round** (one model forward), it predicts every masked position and commits some of them. Committing more tokens per round means fewer rounds, but committing them too early tends to produce wrong answers.

Our task is **trip planning** in the style of [NATURAL PLAN](https://github.com/google-deepmind/natural-plan): visit 3, 4 or 5 European cities with required stay lengths, fixed-date events and direct-flight constraints. Answers are 92–170 tokens on a 256-token canvas, and a grader checks them exactly.

The main idea is a **scaffold**, a small set of answer tokens that, once revealed, lets the model fill in everything else in parallel. We asked three questions:

1. Do such scaffolds exist?
2. Does training with scaffolds help ordinary few-round decoding?
3. What makes a set of revealed tokens work?

| Model | What it is |
|---|---|
| **Native600** | LLaDA-8B-Instruct + a rank-16 LoRA adapter, 600 updates of ordinary masked-diffusion fine-tuning on 1,500 synthetic trip problems. The baseline. |
| **Scaffold + content1200** | Native600 + 1,200 more updates on fully masked answers. Loss on the 14 scaffold tokens + EOS, plus 0.2 × loss on all other answer tokens. |
| **Scaffold-only1200** | Same, but loss on the scaffold tokens + EOS only. |
| **Uniform1200** | Matched control: the same examples, order and learning rate, but equal loss weight on every answer token. No scaffold information. |

Full recipes are in [docs/method.md](docs/method.md).

## Key findings

### 1. A 15-token scaffold is enough to rebuild the whole answer in one forward

An offline search used the known answer to delete tokens one batch at a time, while the model could still recover them. It shrank each of 360 training answers to **14 content tokens + EOS**. With only those tokens visible, Native600 rebuilt the **exact reference answer in a single forward on 360/360 cases**.

<p align="center"><img src="figures/one_round_completion.png" width="680" alt="360 of 360 exact one-forward completions; construction verified on 332 of 360"></p>

The catch: the model can only *build* the scaffold itself, starting from all masks, on 332/360 cases within five rounds, and the search that chose the positions had access to the answer. Finding the scaffold is the real problem.

### 2. The model already knows most of the answer. Choosing what to commit is the bottleneck

Suppose an oracle told the decoder which of the model's current predictions are correct, and it committed exactly those each round. The token values are still the model's own.

| Strict correct out of 150 | 2 forwards | 4 forwards | 8 forwards |
|---|---:|---:|---:|
| Native600 with the oracle | **115** | **143** | **144** |
| Native600, best real decoder | 19 | 69 | 87 |
| Uniform1200 with the oracle | **125** | **142** | **144** |
| Uniform1200, best real decoder | 69 | 88 | 102 |

The gap is largest at small budgets: 64 percentage points for Native600 at 2 forwards (95% CI 56–71). A decoder that could tell its correct predictions from its wrong ones would need very few rounds. Every later finding probes what that decoder would need to know.

### 3. Training on fully masked answers greatly improves few-round decoding

All three adapted models beat the baseline at every budget, using ordinary confidence-based decoding with no scaffold or oracle:

| Correct out of 150 | 2 rounds | 4 | 8 | 12 | 18 |
|---|---:|---:|---:|---:|---:|
| Native600 (baseline) | 25 | 70 | 91 | 94 | 100 |
| Scaffold + content1200 | 58 | 88 | **105** | **107** | **116** |
| Uniform1200 (control) | **68** | **90** | 103 | 104 | 111 |
| Scaffold-only1200 | 48 | **90** | **106** | 103 | 113 |

<p align="center"><img src="figures/four_models.png" width="680" alt="Accuracy versus decoding rounds for four models"></p>

**But the uniform control recovers most of the gain.** Most of the improvement comes from extra practice predicting answers from a fully masked start, not specifically from scaffold supervision. For scale: the scaffold + content model reaches 105/150 at 8 rounds, while the baseline needs 64 rounds to reach 104/150.

### 4. The commitment schedule matters as much as the model

**First14** is a decoding schedule: commit exactly 14 content tokens in round one (like a scaffold), then fill the rest. At 2 rounds it lifts every model by 13–27 cases. At 8 rounds, though, all three get worse.

<p align="center"><img src="figures/first14_schedule.png" width="760" alt="First14 versus content-first schedule at 2, 4 and 8 rounds"></p>

### 5. What you reveal matters more than exactly where

Do positions other than the scaffold also allow one-forward completion? We revealed *k* correct tokens chosen at random from three pools and ran one forward, scored with the strict grader:
- **Plan tokens:** city names and digits.
- **Template tokens:** the fixed wording.
- **Any itinerary token.**

<p align="center"><img src="figures/anchor_pools.png" width="760" alt="One-forward exact completion versus number of revealed tokens, by token pool and city count"></p>

- **14 random plan tokens** give a one-forward exact answer on **148/150** validation problems, close to the scaffold's 360/360 (on training problems, so not a like-for-like comparison).
- Template tokens fail on hard problems: 11/50 for 5 cities.
- Placement matters less than content: random and evenly spaced plan tokens score about the same.
- The 14 plan tokens that appear *first* in the answer reach only 77/150.
- Head-to-head on 24 cases (published grader), the discovered scaffold beat 14 random answer tokens 24 to 21.

### 6. …but the tokens have to be *right*

When the 14 revealed values are the model's own predictions instead of gold tokens, about 83% are correct, and one-forward success falls from **20–22/24 to 10–15/24**. The model's own top-14 most confident picks do no better: 4–13/24. A good scaffold needs the right positions *and* correct values. Predicting both is the open problem.

### 7. Plan hints show where the difficulty lies

Writing the dated itinerary into the prompt lets the models copy it out in one forward for most 3-city problems (44–46/50), but rarely for 5-city problems (0–7/50). With 4 rounds, the same hint reaches 146/150. So with the plan known, the remaining 5-city failures come from placing about 160 tokens in a single pass. Consistent with this, when the model fills an all-MASK answer in one forward, about 90% of its wrong tokens are correct text shifted by 1–6 positions.

### 8. Scaffolds carry over to another model and another task, but only partly

Is one-forward completion from a scaffold specific to this model and task? We took the saved scaffolds and tested them on two models and two tasks, 50 training problems each:
- **trip scaffolds:** the 14 + EOS tokens found with Native600;
- **MATH scaffolds:** 31 + EOS tokens found earlier with Dream-v0-Instruct-7B + a VoidPadding adapter, on problems from the MATH dataset.

When the other model uses a different tokenizer, the scaffold is mapped by its characters in the reference answer.

<p align="center"><img src="figures/crossmodel_completion.png" width="760" alt="Exact one-forward completion for five model and task combinations, comparing nothing revealed, random gold tokens and the scaffold"></p>

| Exact out of 50 | Nothing revealed | Random positions, same *k* | **Scaffold** |
|---|---:|---:|---:|
| Native600 · trip (own scaffold) | 3 | 39 / 43 | **50** |
| LLaDA base · trip | 0 | 2 / 1 | **17** |
| Dream · trip (mapped) | 0 | 13 / 14 | **28** |
| Dream · MATH (own scaffold) | 0 | 4 / 4 | **33** |
| LLaDA base · MATH (mapped) | 0 | 2 / 2 | **23** |

- **The scaffold beats random positions in every row.** Exact rates are +18 to +58 percentage points higher, and every 95% CI excludes zero.
- **Only Native600 completes every answer.** Dream completes 33/50 MATH answers exactly even from its own scaffolds. Its search kept a scaffold when the model was confident about each missing token, which did not guarantee that every top prediction was the gold token.
- **Final answers hold up better than exact text.** From the scaffold, Dream gets 46/50 MATH final answers right and LLaDA base gets 39/50.
- **Completion falls with problem size.** For Dream on trip it goes from 15/16 at 3 cities to 2/17 at 5.

More detail, including how the model's predictions depend on each other and every table, is in [docs/results.md](docs/results.md).

## What this does *not* show

- **Not a wall-clock speedup.** Budgets count model forwards. Timing was not measured in a controlled, paired way.
- **Not end-to-end one-step generation.** The 360/360 result is *conditional* on the correct 15 tokens, which the search found using the answer.
- **Not a final test.** The 150-problem validation panel was used repeatedly during development. The official benchmark set was not used here.
- **One training seed per arm.** Run-to-run variance is unknown.
- **The cross-model check is small.** It used 50 training problems per task and one seed. The MATH sample includes only problems where the Dream search found a scaffold.
- **No learned scaffold selector yet.** An earlier selector (on Native600) scored *below* plain 4-round decoding.

Full list: [docs/limitations.md](docs/limitations.md).

## Outlook

The results above separate two problems: *which* few tokens unlock parallel completion, and *how* to get a model to produce them without the answer. Both are open.

### Finding scaffolds efficiently

**For training.** Our deletion search needs the reference answer and many forwards per problem, which is fine offline but expensive to scale. Cheaper routes:
- **Use the structure we found.** Fourteen random *plan* tokens (city names and digits) work almost as well as a searched scaffold (148/150, finding 5), so task-aware heuristics may replace most of the search.
- **Amortize the search.** Train a scorer to predict a token's deletion value from one forward's confidences and gold probabilities, then delete in large batches.
- **Reveal adaptively during training.** In the spirit of the glancing language model [1], reveal the reference tokens the model currently gets wrong, so supervision concentrates on the tokens that matter.

**During decoding.** Here the answer is unknown. Our results show both the positions and the values must be right: with the model's own predictions as anchors, one-forward success falls from 20–22/24 to 10–15/24 (finding 6). Promising directions:
- **Learned planners and unmasking policies** that choose positions separately from the denoiser that fills them: P2 [2], DDPD [3], and RL-trained unmasking policies [4]. Choosing the order adaptively can lift a masked diffusion model from under 7% to about 90% on Sudoku [5].
- **Predict anchors explicitly.** The Anchored Diffusion LM [6] trains a network to predict important tokens first. Our plan-hint results (finding 7) suggest the anchors should be the *plan* (which city, how many days), produced first in a short phase and then expanded, much like Skeleton-of-Thought [7] does for autoregressive models.
- **Verify before committing.** Scaffold values that are wrong are the main failure, so a cheap check on the first few tokens (remasking as in ReMDM [8] or P2 [2], or an agreement test) may matter more than a better ordering.

### Adapting the model, schedule and selector to exploit early tokens

The goal: commit a few tokens early, then let everything else be filled in parallel.
- **Model.** Scaffold-weighted training helped, but a uniform all-MASK control recovered most of the gain (finding 3). Objectives that explicitly train "given a small, correct scaffold, complete everything in one pass" may do better if the scaffold is the model's *own* likely first commit rather than a gold one. Certainty-forcing distillation [9] pushes masked positions toward confident, parallel predictions, and could be targeted at the post-scaffold state.
- **Schedule.** Committing 14 tokens first helps at 2 rounds but hurts at 8 (finding 4). The schedule should adapt: commit a small, high-value set, then switch to aggressive parallel commitment once predictions become independent. Confidence-threshold decoding [10] and our dependence measurements ([results §8](docs/results.md#8-how-strongly-do-predictions-depend-on-each-other)) give a natural switch signal. Modelling inter-token dependence directly [11] is another route.
- **Selector.** An early imitation-learned gate underperformed plain decoding ([results §9](docs/results.md#9-negative-result-an-early-learned-selector)). A selector trained jointly with the model, or by RL against the final grader [4], is the obvious next attempt. The cross-model results (finding 8) suggest it should be trained per model, because a scaffold that one model completes perfectly is only partly useful to another.
- **Longer outputs.** Blockwise generation [12] may keep the scaffold idea practical when one canvas is too long to place in one pass; most remaining errors are alignment shifts (finding 7).

### References

1. Qian et al. *Glancing Transformer for Non-Autoregressive Neural Machine Translation.* ACL 2021. [arXiv:2008.07905](https://arxiv.org/abs/2008.07905)
2. Peng et al. *Path Planning for Masked Diffusion Model Sampling.* 2025. [arXiv:2502.03540](https://arxiv.org/abs/2502.03540)
3. Liu et al. *Think While You Generate: Discrete Diffusion with Planned Denoising.* ICLR 2025. [arXiv:2410.06264](https://arxiv.org/abs/2410.06264)
4. Jazbec, Olausson et al. *Learning Unmasking Policies for Diffusion Language Models.* 2025. [arXiv:2512.09106](https://arxiv.org/abs/2512.09106)
5. Kim et al. *Train for the Worst, Plan for the Best: Understanding Token Ordering in Masked Diffusions.* ICML 2025. [arXiv:2502.06768](https://arxiv.org/abs/2502.06768)
6. Rout, Caramanis, Shakkottai. *Anchored Diffusion Language Model.* NeurIPS 2025. [arXiv:2505.18456](https://arxiv.org/abs/2505.18456)
7. Ning et al. *Skeleton-of-Thought: Prompting LLMs for Efficient Parallel Generation.* ICLR 2024. [arXiv:2307.15337](https://arxiv.org/abs/2307.15337)
8. Wang et al. *Remasking Discrete Diffusion Models with Inference-Time Scaling.* NeurIPS 2025. [arXiv:2503.00307](https://arxiv.org/abs/2503.00307)
9. Chen et al. *dParallel: Learnable Parallel Decoding for dLLMs.* 2025. [arXiv:2509.26488](https://arxiv.org/abs/2509.26488)
10. Wu et al. *Fast-dLLM: Training-free Acceleration of Diffusion LLM by Enabling KV Cache and Parallel Decoding.* 2025. [arXiv:2505.22618](https://arxiv.org/abs/2505.22618)
11. Liu et al. *Discrete Copula Diffusion.* 2024. [arXiv:2410.01949](https://arxiv.org/abs/2410.01949)
12. Arriola et al. *Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models.* ICLR 2025. [arXiv:2503.09573](https://arxiv.org/abs/2503.09573)

Related background: Mask-Predict [(Ghazvininejad et al., 2019)](https://arxiv.org/abs/1904.09324) introduced iterative confidence-based parallel decoding for masked models.

## Repository layout

```
README.md              ← you are here
docs/
  method.md            task, model, training arms, decoders, scaffold search, graders
  results.md           every result in detail, with tables
  limitations.md       scope, caveats and negative results
  data.md              what every data and results file contains
demo/scaffold_demo.html  self-contained interactive replay (open in a browser)
figures/               PNG (and SVG) figures
results/               compact CSV tables behind every figure and claim
data/
  corpus/              synthetic train (1,500) and validation (150) problems
  one_round/           all 360 scaffold → one-forward completions, token by token
  budget/              all 1,800 few-round generations (native600 vs scaffold+content1200)
  demo_cases.json      full discovery traces for the three demo problems
  crossmodel/          1,000 per-state scores for the cross-model check + independent audit
src/                   exact copies of the research code (for reading, not a runnable package)
  scaffold/            discovery, construction, completion
  decoding/            confidence decoder and the first14 schedule
  training/            the scaffold+content and uniform objectives, LR schedules
  grading/             published NATURAL PLAN grader + stricter reference audit
configs/               training configurations for all four adapters
verify/verify_results.py  re-checks the headline claims from the saved records
MANIFEST.sha256        hashes of every file
LICENSE                MIT (third-party exceptions noted below)
```

Model weights are not included. The base model is [`GSAI-ML/LLaDA-8B-Instruct`](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct) at revision `08b83a6f`. Adapter SHA256 identities are listed in [docs/method.md](docs/method.md#models).

## Verify the numbers

No GPU or model is needed. Standard-library Python ≥ 3.9 is enough:

```bash
python verify/verify_results.py
```

It checks the following against the saved records:
- It replays all 360 one-forward completions token by token and confirms each equals the reference.
- It regrades all 1,800 few-round generations and recomputes the published totals.
- It checks the demo traces against the deletion rule.
- It confirms the headline numbers above match `results/`.
- It re-aggregates the 1,000 cross-model scores and checks them against the independent audit.
- It checks every file hash.

## Further reading

- [docs/method.md](docs/method.md): how the data, models, scaffolds and decoders work.
- [docs/results.md](docs/results.md): all results, including dependence measurements and oracle depth.
- [docs/limitations.md](docs/limitations.md): what to be careful about.
- [docs/data.md](docs/data.md): field-by-field description of the data and results files.

## Acknowledgements

- Base model: [LLaDA](https://github.com/ML-GSAI/LLaDA).
- Cross-model check: [Dream](https://github.com/HKUNLP/Dream) (`Dream-org/Dream-v0-Instruct-7B`) with the `akpon900/dream-instruct-void` VoidPadding adapter, and problems from the [MATH dataset](https://github.com/hendrycks/math) (Hendrycks et al., 2021).
- Task format, five-shot prompts and the published evaluator: [NATURAL PLAN](https://github.com/google-deepmind/natural-plan) (Google DeepMind). The grader in `src/grading/vendor/` reproduces its trip-planning evaluator.

## License

Code, data and figures in this repository are released under the [MIT License](LICENSE), except for third-party material:
- `src/grading/vendor/dream_trip_metric.py` reproduces the NATURAL PLAN trip-planning evaluator (Apache License 2.0; see [its notice](src/grading/vendor/NOTICE.md)).
- The five-shot NATURAL PLAN prompts are not included; rebuild them from the upstream release.
- Model weights are not included and remain under their own licenses.
