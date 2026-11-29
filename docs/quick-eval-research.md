# Quick evaluation: what 15 minutes can tell (research, 2026-11-29)

Question: can a ~15-minute test show a model's level next to public models, and whether a change
(harness, settings) made it better? Today each answer takes hours. No GPU was used for this note: it
reuses the 2026-11-26 GPQA runs and public MathArena results. Scripts: `experiments/benchmarks/`.

## Answer

- **Yes, for three things.** (1) Same weights still give the same model (engine, quant, kernel
  changes). (2) A rough level next to public models: about ±4-6 points typical. (3) Big breakage.
- **No, for one.** Telling two variants 2-5 points apart needs 300-1,000 paired questions on any
  right/wrong benchmark. That is hours. Use 15 minutes as a filter; confirm close calls overnight.

## The bottleneck (`gpqa_cost.py` on the GPQA runs)

- One stream: 116 t/s (Flash) and 146 t/s (Inkling) over the run. 15 minutes = ~105-130K output tokens.
- The questions that tell models apart cost the most. Flash's right answers: median 3.4K tokens.
  Wrong answers: 24K. The 31 questions that either model failed cost Flash 21-24K each (3-4 min).
- Both models got 122 of 153 questions right (80%). 56% of Flash's tokens went there and told us nothing.
- A 15-minute GPQA run is 12 questions. Flash's score falls anywhere in 67-100% (5th-95th percentile),
  and 30% of such runs rank Inkling above Flash.
- Public data agrees: AIME 2026 on MathArena, 32 models, 94.5% of answers right, median 15K tokens each.

## What works, with evidence

**Same weights: no sampling at all.** KL divergence and top-1 agreement against saved reference
logits on fixed text (`llama-perplexity --kl-divergence`, Strata `tools/quant_quality.py`). Prompt
reads only, so ~20x cheaper per token than decode, and no sampling noise. Catches engine, quant,
kernel and drafter mistakes. Says nothing about harness or prompt changes.

**Level: MathArena SmallMath + item response theory (`cat_sim.py`).**
- `MathArena/smallmath_outputs` (checked): 600 olympiad problems from 2026, 6 levels of 100, 28 models
  with 2 answers each, tokens per answer. Models include GPT-6.x, Gemini 4, Claude Opus / Sonnet / Haiku
  5.5 (low), Kimi K3.1 Pro, DeepSeek V4.1 Flash, Gemma 4, Qwen3.8-27B (low, 74%) and Inkling 2 Mini
  (minimal, 82%). Prompt: "Solve the following problem. Put your answer in \boxed{}." CC-BY-NC-SA-4.0.
- Cheap: median tokens per answer by level 174 / 441 / 802 / 1,540 / 2,563 / 2,627 (all models).
- Test: fit each item's difficulty on 27 models, give the 28th k questions (one answer each), estimate
  its full 600-question score. Models scoring 70-95% (13 of them); tokens in units of that model's
  median answer; error in points:

| design | questions | tokens | mean error | 1 run in 10 off by |
|---|---|---|---|---|
| random + IRT | 20 | 69 | 4.7 | 9.7 |
| random + IRT | 50 | 173 | 3.0 | 6.4 |
| random + IRT | 80 | 277 | 2.3 | 4.9 |
| adaptive (CAT) | 10 | 98 | 4.9 | 10.4 |
| adaptive (CAT) | 30 | 304 | 2.8 | 6.5 |
| levels 4-6 only | 20 | 131 | 3.7 | 8.0 |

- 15 minutes is ~70 median answers for Inkling at minimal effort (1,846 tokens at MathArena): ±4.7.
  A model that spends 2x the tokens gets ~10 questions: ±6. One hour: ±2-3.
- **Adaptive testing saves questions, not tokens.** The questions near a model's level are the ones it
  thinks longest on (as in GPQA). Per token, random questions with IRT scoring do as well. A fixed
  seeded list is also simpler and keeps A/B pairs (adaptive runs ask each variant different questions).
- Twin check: local Inkling at minimal effort against MathArena's official Inkling 2 Mini on the same
  questions answers "does our build lose anything?". GPQA could not: the 5-point gap between local and
  official Flash-Next stays unexplained.

**A/B of settings: hours, unless the change is big (`ab_power.py`).** Questions needed for 80% power
at the observed gap, same-model changes on SmallMath:

| change | gap | fresh A and B | B only, A from earlier run | B only, on A's misses |
|---|---|---|---|---|
| GPT-6 Luna low -> medium | +5.5 | 430 | 310 | 679 |
| GPT-6.1 Terra low -> medium | +4.4 | 512 | 451 | 9,349 |
| GPT-6.1 Sol low -> high | +6.0 | 141 | 106 | 5 (4 min) |
| Gemma 4 31B -> 26B-A4B | +3.0 | 1,088 | 882 | 617 |

- Reusing the baseline's results saves 10-30%. Running only the baseline's misses is a bet: it wins
  when the change acts there (Sol) and loses otherwise (Terra).
- So: run 15 minutes and stop if the gap is large. Otherwise keep going overnight with an
  anytime-valid stopping rule (CELEUS, Hsu & Shekhar below), which allows looking at results early.

## Proposed quick eval (not built)

1. **Same-weights gate, ~2 min, only when weights or engine changed:** KLD + top-1 against a saved reference.
2. **Level, ~10 min:** a fixed seeded list of ~20 SmallMath questions, stratified by level, MathArena's
   prompt and low effort; IRT score with an interval, placed among the 28 public models.
3. **Tripwires, ~3 min:** 5-10 easy items any working setup solves (answer format, chat template, a
   tool call). Any miss stops the run.

Close A/B calls continue overnight on the same fixed list. Open: our models' tokens per SmallMath
question at low effort (one ~15-min GPU window). SmallMath is math only; agent and long-context
skills need our own banks (Forseti tasks), calibrated once overnight per model, then reused.

## Part 2: judging thought, taste and craft (the kids' game)

The user gave one prompt ("unique creative ... 3d game with three.js to teach kids capital and small
letters ... be creative. think outside the box. no bugs. intuitive to play") to Opus 5.5 and local
Flash on 2026-11-28 (`~/Downloads/bubble-buddies`, `letter-pop`; sessions `833294e5`, `58b31620` in
`~/.claude/projects/-home-illusion-Downloads/`). Output tokens are counted once per message id
(Claude Code writes one line per content block, so a plain sum doubles them).

| | Opus 5.5 | local Flash |
|---|---|---|
| Work time, output tokens | 17 min, 69K | ~17 min, 52K |
| User corrections | 0 | 0 |
| Idea | A letter lost its little letter; matched pairs hug and walk to a saved 26-letter garden | 4 balloons, tap the match, 10 rounds |
| Handled unasked | Look-alike traps (b/d/p/q), glow hint after 2 misses, kind wrong-tap names, 3-6 bubbles by skill, phonetic names for speech, tap targets sized for small fingers, iOS speech unlock, fully offline | Voice prompts, touch, portrait layout, local three.js (fonts still from the web) |
| "Be creative" + "no bugs" | Both | Dropped its creative idea: "creative but bug-free" |

- Both games worked with no help. The gap was how deeply each model thought about the real user (a
  4-year-old) and whether it kept the creative goal. That shows in the plan, a few thousand tokens in.
- Flash with the longer prompt (`letter-flip`, sessions `5dc67483` + fork `aff33a79`): 77 min of work,
  254K tokens, then 147 min idle. Its three ideas were short and the pick was a 3-bubble quiz. It
  tested only at pixel density 1, read the phone's address bar as a zoom badge, blamed the browser
  twice and named a wrong cause (CSS `//` comments added after the bug). The bug came from
  `setSize(w, h, false)` + `inset:0`; Opus and Flash run 1 used plain `setSize(w, h)`. Once it
  emulated an iPhone at density 3, the fix took 2.4 min.
- Both Flash runs used an Opus subagent for review or play-testing, so part of Flash's checking was Opus.

### Built: Forseti's judgment interview (2026-11-29)

`~/Documents/projects/forseti`, `npm run interview` (`docs/interview.md` there; commit `f473593`). 20
probes across many domains, none about the kids' game. Bare = the model alone; harness = Claude Code
with the owner's settings, CLAUDE.md and skills, tools fenced to a scratch folder, no shell, only a
private headless browser. Judge: Sonnet via Claude Code (GPT's login had expired). One answer per probe.

| Model | Bare | Harness | Answer time (bare) |
|---|---|---|---|
| Opus 5.5 (medium) | 74 (65–82) | 75 (68–82) | 5 min |
| Haiku | 68 (61–74) | 63 (54–71) | 3 min |
| Sonnet | 66 (58–74) | 63 (56–70) | 4 min |
| Flash, medium (bare: `:6868`; harness: `claude-local --offline`) | 55 (49–61) | 71 (65–77) | 3 min |

- The harness adds ~15 points for Flash and ~0 for Claude models: Claude Code's prompt plus the
  owner's CLAUDE.md teach the local model what Claude models already do. Decisions rise for every
  model with the harness (CLAUDE.md: reproduce first, verify); creativity answers get 17-28% shorter.
- Flash's gap to Opus is mostly foresight (39 vs 71 bare): it handles fewer unstated needs.
- The same answers graded twice: 2 points apart per probe on average, correlation 0.98. Creativity is
  the noisy part (8 points). The judge is Claude-family; family bias is not measured yet.

The design below is the plan this was built from.

### Design: a 15-minute interview, not a 17-minute build

Short answers that each yield many graded points. ~65K local tokens (~9 min at 120 t/s); judges run
in parallel in the cloud.

| Part | Probe | Tokens | Graded by |
|---|---|---|---|
| Foresight | 6 short briefs written like real asks: "plan it first: what, key decisions, risks, ≤250 words" | ~24K | Hidden 8-12 item checklist per brief, yes/no, each yes must quote the plan (checked mechanically) |
| Priorities | 3 pairs: same ask, context implies reliability (museum kiosk all day) or creativity (game jam); one "be wild + no bugs" | ~12K | Pairwise judge: did the plan move the right way; did it drop the creative ask to stay safe |
| Creativity | 2 briefs: 5 one-line concepts, pick one | ~6K | Pairwise vs a fixed anchor, both orders; novelty vs a pool of usual answers (local embeddings) |
| Craft | 1 one-file build in one answer, no tools | ~15K | Headless Chrome as iPhone (density 3, touch) and desktop: console errors, offline, fits the screen, taps respond; screenshots to a vision judge with a checklist (ArtifactsBench pattern) |
| Decisions | 6 situations from real sessions, rewritten: "desktop tests pass; user sends a phone screenshot, it looks zoomed in. What next?" | ~8K | Keyed: reproduce at phone density first; do not blame the browser without evidence |

- Checklists come from the user's own corrections. A scan of 809 sessions found ~40-60 clean
  "should have known" items and 60-100 that need rewriting. Kinds: checking end to end on the real
  device (~30%), platform and device (~20%), scope (~20%), UX and taste (~15%), conventions,
  safety, cost (~15%). Keyword matching found them at ~45% precision, so a person or model must confirm each.
- Each brief carries a hidden priority (reliability, creativity, speed). Scores weight criteria by
  it, and the Priorities part checks the model reads it.
- Output: a profile (foresight, priorities, creativity, craft, decisions), each with an interval,
  beside anchors run once (Opus, Sonnet, Flash, Inkling).
- Home: Forseti (judge rules, citation checks, cross-family reviewer, calibration set, local and
  Claude adapters). It is public, so scenarios are invented and checklists stay in `private/`.

**Validation before trusting it:**
- It must rank Opus > Sonnet > Haiku, and Opus > Flash.
- It must predict full builds: corrections needed and the user's blind preference on 3 tasks.
- The judge must agree with the user on 20 blind pairs, and two runs must give the same ranking.

**Limits:**
- A plan is not a product. Flash run 2 knew about phones and still shipped the bug. Craft checks catch
  some of that; debugging behaviour is only probed by Decisions.
- It detects big gaps (Opus vs Flash), not 2-3 point tweaks. Harness changes that act through long
  tool loops still need full builds.
- Judges favour their own family: use a non-Anthropic judge for Claude candidates (as Forseti
  does), with Opus as a second opinion.

Research for Part 2 (titles checked on arXiv):
- ArtifactsBench (2507.04952): screenshots over time + per-task checklist + judge; 94.4% ranking
  agreement with WebDev Arena human votes. Its prompts are fully specified, so it misses unstated needs.
- What Prompts Don't Say (2505.13360): models infer unstated requirements 41.1% of the time, and
  underspecified prompts regress 2x as often across model or prompt changes.
- UserBench (2507.22034): answers fully match all user intents 20% of the time; best models find
  <30% of preferences by asking.
- TICK (2410.03608): yes/no checklists raise judge-human exact agreement 46.4% -> 52.2%.
- NoveltyBench (2504.05228): models are less diverse than people, larger ones often less than
  smaller. Semantic-distance creativity tests do not predict creative output well (2605.13450), so
  novelty scores stay secondary to pairwise judging.
- No benchmark found that tests switching between creativity and reliability on request.

## Sources

Papers (titles checked on arXiv; numbers from abstracts or a subagent's reading):
- tinyBenchmarks (arXiv 2402.14992): 100 items estimate MMLU within ~2 points. metabench (2407.12844):
  <3% of six benchmarks, ~1-2 points. Both: multiple choice, 2023-24 models, hundreds of calibration models.
- Fluid Benchmarking (2509.11106), ATLAS (2511.04689), DISCO (2510.07959), Growing Pains (2604.12843),
  Scales++ (2510.26384), Coresets Before Score Sets (2607.09739): fewer items for the same estimate.
  All count items, not tokens; almost none test reasoning models. ATLAS: error grows on models newer
  than the calibration set.
- LaRT (2512.07019): adds chain-of-thought length to IRT; better estimates at 50 items.
- Adding Error Bars to Evals (2411.00640): paired differences, clustered errors, power analysis.
- CELEUS (2606.20820) and Efficient Sequential Evaluation of LLMs (2607.17409): valid early stopping;
  the second uses earlier models' per-question results to pick the next question.
- Signal and Noise (2508.13144), Compression Represents Intelligence Linearly (2404.09937): base models only.

Per-question data for public models:
- MathArena `*_outputs` on Hugging Face: per answer, model, correct, tokens, cost; updated 2026-11. Checked.
- Not checked: Stanford Measurement Data Bank (measurementdb.org, lists an HLE matrix), Every Eval Ever
  (`evaleval/EEE_datastore`).
- None found for GPQA on current models (Epoch shows per-run logs only; HELM has older models).
  Open LLM Leaderboard details stopped in March 2025; LiveBench's Hugging Face answers are from 2025.
