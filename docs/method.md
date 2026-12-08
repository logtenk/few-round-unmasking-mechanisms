# Method

This page covers how the task, models, scaffolds, decoders and graders work. Results are in [results.md](results.md).

- [Task and data](#task-and-data)
- [Diffusion decoding in brief](#diffusion-decoding-in-brief)
- [Models](#models)
- [Scaffold discovery](#scaffold-discovery)
- [Scaffold construction and one-forward completion](#scaffold-construction-and-one-forward-completion)
- [Decoding schedules](#decoding-schedules)
- [Graders](#graders)
- [Glossary](#glossary)

## Task and data

Each problem asks for a trip through 3, 4 or 5 European cities, subject to:
- a total number of days;
- a required stay length for each city;
- fixed-date events ("attend a wedding in Porto between day 11 and day 14");
- a list of direct flights.

Adjacent stays share the flight day. The answer is a day-by-day itinerary, 92–170 tokens long. The format follows the trip-planning task of [NATURAL PLAN](https://github.com/google-deepmind/natural-plan).

We generated a new **synthetic corpus** (`data/corpus/`) so that training and validation problems don't share structure:

| Split | 3 cities | 4 cities | 5 cities | Total |
|---|---:|---:|---:|---:|
| `train.jsonl` | 300 | 600 | 600 | 1,500 |
| `validation.jsonl` | 50 | 50 | 50 | 150 |

- Every problem is solver-checked. All but 13 (12 train, 1 validation) have a unique valid city order; those 13 have two.
- No problem structure appears in more than one split, or matches a NATURAL PLAN query or demonstration.
- Model inputs use the NATURAL PLAN five-shot prompt and the LLaDA chat template. The prompt text isn't redistributed here; rebuild it from the upstream release.

All results use the **150-problem validation panel** (50 per city count) unless stated otherwise. Scaffold results use **training** problems, because scaffold discovery needs the reference answer.

## Diffusion decoding in brief

- The answer is a fixed **256-token canvas** that starts as all `[MASK]`. The prompt is always fully visible.
- A **round** is one model forward over the canvas. The model predicts a token at every masked position (argmax), and the decoder **commits** some of them.
- The **budget** is the number of rounds. With a budget of *R*, the decoder commits about 256/*R* positions per round.
- After the final round, the response is everything before the first end-of-sequence token (EOS).

Fewer rounds means fewer forwards, which is the motivation. Every budget in this repository counts forwards; none is a measured wall-clock time.

## Models

All models are LoRA adapters (rank 16, α 32, dropout 0.05, seven projections per block, 41.9 M trainable parameters) on [`GSAI-ML/LLaDA-8B-Instruct`](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct) at revision `08b83a6feb34df1a6011b80c3c00c7563e963b07`.

| Model | Starting point | Training | Adapter SHA256 |
|---|---|---|---|
| **Native600** | base | 600 updates, effective batch 8, 1,500 train problems (4,800 presentations). Each input uses one of three masking modes: 70% ordinary random masking, 20% sparse visible context, 10% fully masked. Loss covers answer tokens, the end-of-sequence token (EOS) and EOS padding. | `1603c7c632dc6b37a0443c50c25dae03271dee0de04d2632515145c90a7c5827` |
| **Scaffold + content1200** | Native600 | +1,200 updates, batch 4, on 265 scaffold training problems (4,800 presentations). Every input is fully masked. Loss = mean CE on the 14 scaffold tokens + EOS, plus 0.2 × mean CE on all other answer tokens. | `88df729eec95c730b2e233b06cb741a402cba46f1dbabe9abe45809d79ade765` |
| **Scaffold-only1200** | Native600 | Same stream; loss on the 14 scaffold tokens + EOS only. | `b037829ac410eebbbf8fe63278ec844a780e833e22df239d3215578a4612cdbc` |
| **Uniform1200** | Native600 | **Matched control:** identical examples, order, learning rate and initialization. Loss = 1.2 × mean CE over all answer tokens + EOS, with uniform weights and no scaffold information. | `dc5b8af9248c84e146c2b3edbae287524046389724b4f1cd720d414d8e8acd17` |

Shared settings for the three 1,200-update arms:
- AdamW, weight decay 0.01, gradient clip 1.0.
- Learning rate warms from 1e-6 to 3e-6 over updates 1–30, then follows a cosine down to 1e-6 at update 600.
- It ramps back to 3e-6 over updates 601–620 and holds there through 1,200.

Configurations are in [`configs/`](../configs). Objectives are in [`src/training/`](../src/training).

## Scaffold discovery

This is an offline search that **uses the reference answer**. It finds out how far an answer can be thinned before the model can no longer fill it back in ([`src/scaffold/scaffold_discovery.py`](../src/scaffold/scaffold_discovery.py)).

1. Start from the full reference answer plus EOS.
2. For each still-visible token, mask it and ask whether the model would recover it. Two predictions are compared:
   - **global:** the full canvas is visible;
   - **local:** only the nearest 15 other visible answer tokens are visible, with absolute positions preserved. The prompt is always visible.
3. Accept a deletion if both predictions give the gold token probability ≥ 0.8 (temperature 0.5), and KL(global ‖ local) ≤ 0.05.
4. Delete a compatible batch of accepted tokens together, then re-verify the batch in its actual jointly masked state.
5. Repeat until exactly **14 content tokens + EOS** remain.

Accepted deletion sweeps are not model forwards at generation time. The three-city demo took 21 sweeps and about 6 minutes of search.

## Scaffold construction and one-forward completion

**Construction** ([`scaffold_construction.py`](../src/scaffold/scaffold_construction.py)) asks whether the model can *produce* the scaffold from an all-MASK canvas:
- It searches, with gold assistance, for batches of scaffold positions whose raw model predictions are all correct.
- It uses up to five rounds, with no remasking and no helper positions.
- Positions are chosen using the answer. Token values are the model's own predictions.

**Completion** then takes the 15-token scaffold state and runs **one** Native600 forward. Every masked position before the visible EOS is filled with its argmax token.

For the 332 problems with a construction witness, the replayed construction state is used. For the other 28, the gold scaffold is supplied directly. All 360 are counted.

## Decoding schedules

All schedules use the full 256-token canvas, raw argmax token values and unmodified softmax confidence. They don't ban tokens, remask, stop early or use gold positions or lengths.

| Schedule | Which positions are committed each round |
|---|---|
| **Standard** | The most confident unfilled positions; 256 slots split evenly across rounds. |
| **Content-first** | Content predictions before EOS/padding predictions. Stop tokens fill any spare quota. |
| **First14** | Round 1 commits exactly the 14 most confident *content* predictions (no EOS); the remaining 242 slots are split over later content-first rounds. Quotas: `[14, 242]`, `[14, 81, 81, 80]`, `[14, 35, 35, 35, 35, 34, 34, 34]`. |

Code: [`src/decoding/`](../src/decoding).

## Graders

Each response is scored two ways ([`src/grading/grader.py`](../src/grading/grader.py)):

- **Published:** the NATURAL PLAN trip-planning evaluator, reproduced exactly. It parses the city/day sequence and checks it against the required stays.
- **Strict** (also called the "reference audit"): the dated itinerary must be internally consistent and agree with the reference. Conflicting or duplicated evidence is rejected. Strict is usually a few cases lower than published.

Tables say which grader they use. Both are saved for every record.

## Glossary

| Term | Meaning |
|---|---|
| Round / forward | One model evaluation over the whole canvas. |
| Commit | Fix a predicted token so it stays visible in later rounds. |
| Scaffold | The 14 content tokens + EOS left after discovery. |
| Anchor | Any token revealed before completion, gold or predicted. |
| Plan token | An itinerary token overlapping a city name or a digit run (days/dates). |
| Template token | Any other itinerary token (fixed wording such as "**Day 1-4:** Arriving in"). |
| All-MASK | A canvas with no answer tokens visible. |
