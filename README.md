# SSDP — Synthetic Speech Data Pipeline (Egyptian Arabic)

> **Case study submission for Olimi AI.** An *agentic* pipeline that produces
> training-ready synthetic Egyptian Arabic speech data for STT fine-tuning.

The bottleneck in Arabic-dialect STT is rarely the model — it's the data. Most
publicly available Arabic speech corpora are MSA or read-news style. This
pipeline produces synthetic clips that *sound like Cairo* (real Egyptian
phonology, code-switching, dialect particles) and surfaces quality signals
before the data ever reaches a trainer.

The goal of this pipeline is to be a *data factory* a small team can run
overnight to top up an Egyptian STT corpus with diverse, dialect-faithful
samples. We use LLM agents where judgment is needed (dialect quality, audio QA)
and deterministic code everywhere else (allocation, caching, manifests).

---

## TL;DR architecture

```
                ┌──────────────────────────────────────────┐
                │     Pipeline Orchestrator (deep agent)    │
                │  reads manifests, plans, coordinates      │
                └────────┬─────────────────────────────────┘
        ┌────────────────┼────────────────┬─────────────┐
        ▼                ▼                ▼             ▼
┌──────────────────┐  ┌────────┐  ┌─────────────┐  ┌──────────┐
│ Prompt Curator   │  │  TTS   │  │ QA Reviewer │  │ Exporter │
│ ┌──────────────┐ │  │ Azure  │  │ ┌─────────┐ │  │ JSONL +  │
│ │ Allocator    │ │  │ ar-EG  │  │ │ Whisper │ │  │ LJSpeech │
│ │ (det. code)  │ │  │ voices │  │ │ MSA-bias│ │  │ + HF     │
│ │ Generator    │ │  │  +     │  │ │ aware   │ │  │ datasets │
│ │ Critic       │ │  │ SSML   │  │ │ Judge   │ │  └──────────┘
│ │ Auditor      │ │  │ prosody│  │ │ (agent) │ │
│ └──────────────┘ │  │ jitter │  │ └─────────┘ │
└──────────────────┘  └────────┘  └─────────────┘
        │                │                │
        ▼                ▼                ▼
   prompts/         audio/           quality/
   manifest.jsonl   manifest.jsonl   manifest.jsonl
```

Every stage is **idempotent** and **resumable** — outputs are keyed by content
hashes, re-runs only do new work, and partial runs are safe to interrupt and
restart.

---

## Why I built it agentic (not just a script)

The case study mentioned this is "evaluating data engineering judgment,
attention to data quality, and practical Arabic/dialect awareness." The
specific quality signals I cared about don't fit a hand-written rule:

- **Is this prompt actually Egyptian, or has Modern Standard Arabic crept in?**
  Easy to spot by eye, painful to encode in regex. → **Dialect Critic agent.**
- **Is the corpus too narrow topically/structurally?** Requires looking at
  trigram frequencies + sample diversity together. → **Diversity Auditor agent.**
- **Did the TTS produce something usable, or did it slur the dialect into MSA?**
  Whisper's transcription is itself MSA-biased — naive WER thresholds reject
  *correctly preserved* Egyptian as "bad." → **Dialect-aware QA Judge agent.**

The orchestrator coordinates these agents and treats the JSONL manifests as
durable memory — agents don't pass big payloads to each other, they read curated
summaries.

### Context engineering principles applied

1. **Use an LLM only where judgment is needed.** Gap allocation is arithmetic;
   it's in `ssdp/tools/allocator.py` as 30 lines of deterministic code.
   Reaching for an LLM there would have been wrong.
2. **Each agent has a scoped system prompt as a markdown file** in
   `ssdp/agents/prompts/`. Versioned, easy to iterate, no string-concat hell.
3. **State lives in manifests, not in agent context.** When the Diversity
   Auditor needs corpus stats, it gets a summary (per-category counts, top-20
   trigrams, 5 sample prompts per category) — not the full corpus.
4. **Output is enforced via Pydantic schemas** that the LLM client wraps into
   `responseSchema` (Gemini) or `format=json` (Ollama) calls — no parsing prose.
5. **Tools (`ssdp/tools/`) are plain Python functions.** Agents call them via
   well-typed I/O, not through a tool-use loop, because each agent's task is
   bounded enough that ReAct is overkill.

---

## Egyptian Arabic — the landmines this pipeline takes seriously

Egyptian Arabic is the target dialect not because it's exotic, but because most
"Arabic" speech tooling silently routes through MSA, which corrupts dialectal
phonology and lexicon. Specific failure modes I designed against:

### 1. TTS providers default to MSA

Most multilingual TTS providers list "Arabic" as one language. Behind the
scenes, that's Modern Standard Arabic — they pronounce ج as /dʒ/, ق as /q/,
read every short vowel, and produce news-anchor cadence. We avoid this by
using **Azure's `ar-EG-SalmaNeural` and `ar-EG-ShakirNeural`** — voices trained
on Egyptian speakers, which pronounce ج as /g/, drop the glottal stop on ق,
and produce realistic Cairene prosody.

The SSML carries `xml:lang="ar-EG"` explicitly — using `ar` or `ar-SA` here
silently degrades pronunciation, even with an Egyptian voice selected.

### 2. The generator can MSA-ify silently

Most LLMs default to MSA when asked for "Arabic" — they were trained more
heavily on it. The `ssdp/agents/prompts/generator.md` system prompt
explicitly enumerates the substitutions (ليس → مش, لماذا → ليه, كيف → إزاي,
أيضاً → كمان, …) and bans diacritics, since diacritics are an MSA tell in
Egyptian-context text.

### 3. The Dialect Critic catches what slips through

The generator is fluent but not infallible. The Critic agent enforces
post-hoc, rejecting prompts with MSA function words, missing بـ prefix on
present-tense verbs, or formal-register phrasing. It runs every candidate
through structured verdicts: `accept` / `reject` / `borderline` with reason
tags. Calibrated to a 25–40% rejection rate target (too lenient → bad data
sneaks in; too harsh → wasted compute).

### 4. Whisper is *itself* MSA-biased

This is the subtle one. Even if the TTS perfectly produced Egyptian audio,
Whisper-large-v3 — the reference open ASR model — was trained predominantly
on MSA Arabic. When fed Egyptian:

- It often transcribes إيه as ماذا.
- It drops the بـ continuous prefix and the ما...ش negation circumfix.
- It "normalizes" code-switched English back to Arabic equivalents.

This means **a naive `accept_if WER < threshold` policy would reject the very
samples that successfully preserved Egyptian dialect**. The QA Judge agent
addresses this by reasoning over the *kind* of divergence:

- Low WER + clean audio → `accept`.
- High WER but ASR drift is **MSA-equivalent** of the original → `accept`
  (Egyptian preserved; ASR is wrong, not the audio).
- High WER + ASR is garbled / wrong meaning → `reject`.
- Low WER + silent/clipped audio → `reject` (degenerate audio).
- Otherwise → `borderline` for human review.

WER and CER are *signals*, not gates. The agent decides.

**Resilience note — LLM is advisory, not on the critical path**:

The QA stage was redesigned after observing that LLM rate-limits on free-tier
APIs can dwarf the actual audio processing time, and that *every clip needs
a verdict* regardless of whether the LLM is available.

Final design:

1. **Deterministic verdict computed for every clip** (calibrated for Egyptian
   on MSA-biased Whisper):
   - `WER < 0.30 + audio clean` → `accept` (the MSA-bias baseline is ~0.20)
   - `WER > 0.80 + audio clean` → `reject` (semantic mismatch / garbled TTS)
   - `silence_ratio > 0.65 OR RMS < 0.001 OR duration out of bounds OR clipped` → `reject`
   - `WER in [0.30, 0.80]` → `borderline` (deterministic, sent to human review)
2. **LLM enrichment runs only on borderline cases** and can upgrade the verdict
   to `accept` or `reject` with high confidence using dialect-aware reasoning.
3. **A circuit-breaker disables LLM enrichment after N consecutive failures**
   so a rate-limited or down LLM never blocks the pipeline. Deterministic
   verdicts stand.

The result: every audio clip always gets a verdict written to the manifest. LLM
quality enhancement degrades gracefully to zero — the pipeline never wedges.

This is the same "use an LLM only where judgement is needed" principle we
applied to the allocator, taken one step further: the LLM is *advisory*, not
required.

### 5. Code-switching is realistic, not noise

Egyptian speakers routinely mix English/French loanwords into casual speech —
"الـ password بتاع الإيميل", "حنعمل meeting بكرة". The `code_switched`
category is required, not optional. The Critic does NOT penalize Latin-script
loanwords inside an Egyptian sentence; it *requires* them in that category.

### 6. Numerals, names, places are pronunciation traps

Phone numbers in Egypt use Arabic-Indic digits (٠١٠/٠١١/٠١٢/٠١٥...). Cairo
landmarks have their own pronunciation conventions (الزمالك, مدينة نصر,
كوبري ٦ أكتوبر). The `numerals_dates` and `names_places` categories
deliberately stress these so the resulting corpus exercises them.

---

## How synthetic data can mislead a downstream model

Synthetic TTS data is cheap but lies in three ways. The pipeline addresses
each:

| Risk | How TTS lies | What this pipeline does about it |
|---|---|---|
| **Prosody distribution narrows** | TTS voices have a narrow range of expressiveness compared to real speakers. A model trained on TTS-only audio learns flat prosody and fails on real callers. | Two voices (M/F), per-clip rate jitter ±8%, per-clip pitch jitter ±1 semitone, sampled deterministically per prompt so re-runs are reproducible. Mitigates but does not solve — real data must be mixed in for production. |
| **Pronunciation errors get baked in** | If the TTS mispronounces a word, the model learns to align "wrong audio → correct text" → it can't transcribe the word right. | Whisper back-transcription + dialect-aware Judge surface mispronunciations; both auto verdicts and human review in the Streamlit UI can reject these before export. |
| **Lexical/topical narrowness** | LLM-generated prompts cluster around common scenarios (price haggling, food orders). A model trained on this has poor coverage of long-tail vocabulary. | Diversity Auditor runs after each batch and reports topic narrowness, trigram repetition, and length skews per category. Human can re-run with adjusted targets. |

**Strong recommendation in the README on purpose:** *this pipeline's output
should be mixed 1:N with real Egyptian audio at training time*, not used as a
sole source. Synthetic data is a force-multiplier, not a substitute.

---

## Pipeline stages and how to run them

### 0. Setup

```powershell
git clone <repo> ssdp && cd ssdp
uv venv && .venv\Scripts\activate
uv pip install -e .
uv pip install faster-whisper torch jiwer streamlit datasets pandas   # heavy extras
$env:GOOGLE_API_KEY = "..."        # Gemini key — https://aistudio.google.com/apikey
$env:AZURE_SPEECH_KEY = "..."      # Azure Speech key (Free F0 tier is enough)
$env:AZURE_SPEECH_REGION = "westeurope"
```

### 1. `ssdp prompts generate` — agentic prompt curation

Runs the Generator → Critic → Auditor loop until per-category targets are met.
Writes `data/prompts/manifest.jsonl`. Resumable — re-running picks up from
where it left off (content-hash IDs).

```powershell
ssdp prompts generate                   # full run (config: prompts.final_target)
ssdp prompts generate --target 20       # smoke test
ssdp prompts stats                      # inspect
ssdp prompts show --category code_switched --limit 5
```

### 2. `ssdp tts run` — Azure TTS synthesis

Reads accepted prompts, samples a voice per prompt (weighted), applies
deterministic prosody jitter, synthesizes to `data/audio/<category>/*.wav`,
appends to `data/audio/manifest.jsonl`. Idempotent.

```powershell
ssdp tts run                            # all pending
ssdp tts run --limit 5                  # smoke test
ssdp tts stats
```

### 3. `ssdp qa run` — Whisper transcription + dialect-aware judgement

Per synthesized clip: compute audio metrics, transcribe with Whisper-large-v3
(faster-whisper, GPU-accelerated), compute WER/CER, send to the Judge agent.
Writes `data/quality/manifest.jsonl`.

```powershell
ssdp qa run
ssdp qa stats
```

### 4. `ssdp review` — Streamlit review UI

Browser UI sorted "borderline first." Shows the Egyptian prompt, the audio
clip, the Whisper transcription (so reviewer can see *why* WER is high),
the Judge verdict, and accept/reject/borderline buttons. Writes
`data/reviewed/human_labels.jsonl`. Optional — exporter handles partial
or no human review.

```powershell
ssdp review
```

### 5. `ssdp export` — final dataset

```powershell
ssdp export
```

Produces three formats side-by-side in `data/exports/<run_name>/`:

- **`dataset.jsonl`** — canonical, every record carries the full provenance
  trail (prompt → ASR → WER → judge verdict → human verdict → audio path).
- **`metadata.csv` + `wavs/`** — LJSpeech-style, drops straight into Coqui
  / Tortoise / WhisperX training pipelines.
- **`hf_dataset/`** — HuggingFace `datasets` save-on-disk format with the
  `Audio()` feature populated; loadable with `datasets.load_from_disk()`.

**Acceptance rule** (in `ssdp/export/exporter.py`):

```
final = (judge_verdict == "accept" OR human_verdict == "accept")
        AND (human_verdict != "reject")
        AND (audio_job.status == "synthesized")
```

So humans can override the judge in either direction, and "no human review"
defaults to trusting the agent's judgement (which is the realistic operating
mode for a small team).

---

## Repo layout

```
ssdp/
├── agents/                  # Judgment-bound LLM agents
│   ├── base.py              # Agent[I, O] Protocol, structured-output runner
│   ├── orchestrator.py      # Deep agent: plans, monitors, resumes
│   ├── prompt_generator.py
│   ├── dialect_critic.py    # ⭐ MSA-leaning prompt filter
│   ├── diversity_auditor.py
│   ├── qa_judge.py          # ⭐ Dialect-aware WER interpreter
│   └── prompts/             # System prompts (versioned markdown)
│       ├── generator.md
│       ├── dialect_critic.md
│       ├── diversity_auditor.md
│       └── qa_judge.md
├── llm/                     # Provider-agnostic LLM clients
│   ├── base.py              # LLMClient Protocol
│   ├── ollama_client.py     # Local + Ollama Cloud
│   ├── gemini_client.py     # Google AI Studio (native responseSchema)
│   └── __init__.py          # Factory
├── tools/                   # Deterministic helpers
│   ├── allocator.py         # Gap-based batch planning (NOT an LLM)
│   ├── corpus.py            # Manifest read/write, stats, n-grams
│   ├── audio.py             # Duration, RMS, silence, clipping
│   └── transcribe.py        # faster-whisper wrapper
├── tts/                     # TTS providers
│   ├── base.py              # TTSProvider Protocol
│   └── azure.py             # ar-EG voices, SSML, prosody jitter
├── jobs/
│   ├── tts_runner.py        # Idempotent TTS pass
│   └── qa_runner.py         # Idempotent QA pass
├── review/
│   └── app.py               # Streamlit UI
├── export/
│   └── exporter.py          # JSONL + LJSpeech + HF
├── config.py                # Pydantic config models
└── cli.py                   # `ssdp` Click CLI

configs/default.yaml         # All knobs externalized
tests/                       # Critical-path tests
```

---

## Configuration

Everything lives in `configs/default.yaml`. The most-edited knobs:

```yaml
llm:
  provider: "gemini"                     # or "ollama" for local
  model: "gemini-2.5-flash-lite"         # works on free tier

prompts:
  final_target: 200
  categories:
    - { name: "daily_casual",  target: 40, description: "..." }
    - { name: "code_switched", target: 30, description: "EN/FR loanwords mid-sentence" }
    # ...

tts:
  provider: "azure"
  voices:
    - { id: "ar-EG-SalmaNeural",  weight: 0.5 }
    - { id: "ar-EG-ShakirNeural", weight: 0.5 }
  prosody:
    rate_jitter:   [0.92, 1.08]
    pitch_jitter_st: [-1.0, 1.0]

quality:
  whisper_model: "large-v3"
  whisper_lang: "ar"
```

Override per run: `ssdp --config configs/staging.yaml prompts generate`.

---

## Observability

- Every stage writes a JSONL manifest (`data/<stage>/manifest.jsonl`) — these
  are first-class artifacts, not debug logs. You can `cat`/grep/jq them.
- `ssdp <stage> stats` summarizes any stage's manifest.
- The TTS runner streams a Rich progress bar; long runs are inspectable in
  real time.
- The Diversity Auditor emits structured gap reports (count / length /
  repetition / register / topic).

---

## Trade-offs and limitations

Honest list of things I'd change given more time, money, or compute. I want
the reader to know I see what's not great about the current version.

### Constraints that shaped the current build

- **No paid LLM / TTS budget.** Built entirely on Gemini's free tier and
  Azure Speech F0. Within 72 hours I burned several hours on rate-limit
  workarounds, project-tier debugging, and `PROHIBITED_CONTENT` false
  positives on innocuous Arabic phrases. A $10 Gemini prepaid balance or
  ElevenLabs Starter ($5/mo) would have removed most of these.
- **Gemini free-tier wall.** My first AI Studio project came back with
  `limit: 0` on free-tier requests — apparently the project got flagged
  for prepaid-only without my asking. I had to create a fresh project to
  unblock anything. Worth noting because it isn't documented anywhere
  obvious and could trip up the next person reading this submission.
- **Single LLM provider.** Pipeline is provider-agnostic (`LLMClient`
  Protocol + Gemini and Ollama impls), but I only ran against Gemini
  end-to-end. A second provider (Anthropic, Groq, Ollama Cloud) would
  give us cross-model verdict agreement as a quality signal.

### TTS — the biggest quality lever I didn't pull

- **Audio prosody is robotic.** Azure ar-EG-Salma/Shakir are the strongest
  *commercially available* Egyptian TTS voices, but they still sound
  synthetic — flat affect, no emotion, no laughter, no hesitation. Real
  callers don't talk like this. A model trained only on this audio will
  learn flat prosody and stumble on emotional or fast speech.
- **What I would do with budget**: ElevenLabs voice cloning seeded with
  3-5 minutes of real Egyptian reference audio (one male, one female).
  ElevenLabs' multilingual model is the current SOTA for code-switched
  speech and prosody control. Estimated cost: <$10/month for the volumes
  in this case study.
- **What I would do with more time**: integrate a second open-source TTS
  provider (XTTS-v2 or Fish-Speech 1.5) running locally with reference
  clips. The `TTSProvider` Protocol is already in place; it's a 50-line
  addition. Cross-provider diversity is its own quality signal because no
  two TTS systems mispronounce the same words.
- **Gemini 2.5/3.1 native TTS** would have been ideal — the new Gemini TTS
  models produce remarkably natural speech with style control ("speak
  excitedly", "speak slowly"). I tested it but the safety pre-filter
  hard-blocks innocuous Egyptian Arabic phrases as "prohibited content"
  (a known false-positive issue with Arabic). The hard pre-filter ignores
  `safetySettings`, so it's not currently usable. If Google fixes this,
  swapping in Gemini TTS would be a 100-line change.

### Architecture — where I'd grow the agent layer

Right now we have four LLM agents (Generator, Dialect Critic, Diversity
Auditor, QA Judge) plus deterministic helpers. Given more time I would add:

- **An evaluator agent that fine-tunes and scores.** The case study
  explicitly says we don't need to train a model — but the next step in a
  real product would be: train Whisper-small on our synthetic corpus,
  evaluate WER against a held-out set of real Egyptian audio, and feed
  that score back to the orchestrator so it can adjust prompt categories
  and TTS prosody parameters. This closes the loop: the corpus optimises
  itself for what actually improves the downstream model.
- **A linguistics-aware critic agent.** The current Dialect Critic
  catches MSA bleed-in but doesn't reason about phonology. A more capable
  critic would catch prompts that *look* Egyptian but contain phoneme
  combinations Egyptian speakers don't actually produce, or prompts with
  consonant clusters Egyptian phonotactics resolve differently than other
  Arabic varieties.
- **A self-critique loop on the generator.** Right now generation is
  one-shot; the critic post-filters. A more capable setup would feed
  critic rejections back to the generator with the suggested-fix so the
  next batch is informed. We have the structured rejections (with
  `fix_suggestion` populated by the critic — see DEMO.md), they just
  aren't piped back into the generator's context.
- **A live-listening QA agent.** Whisper is text-based; it can't tell us
  if the audio "sounds right." A multimodal model (Gemini 2.5 Flash Live,
  GPT-4o audio) could listen to the clip directly and judge prosody,
  pace, breathiness, naturalness. This is the strongest replacement for
  human review at scale and the largest unbuilt piece.

### Scale and ops

- **Sequential synthesis.** Azure F0 tier is rate-limited so a thread
  pool gives no real wins. For 10K+ clips: move to Azure S0 + async batch,
  or use multiple TTS providers in parallel.
- **Whisper-large-v3 only.** Could ensemble with SeamlessM4T or
  Whisper-distil-v3 for second-opinion verdicts.
- **No fine-grained SSML.** Only rate/pitch jitter. SSML also supports
  emphasis, breaks, style tags, breathing sounds — all worth adding for
  a real product but not needed for proving the pipeline works.
- **Single human reviewer.** A team would have at least two reviewers on
  borderline cases for inter-rater agreement. The UI captures who reviewed
  via filesystem timestamps, but doesn't model multiple users.

### Generalisation

- **Egyptian-only.** Extending to Levantine, Gulf, or Maghrebi requires
  new `dialect_critic` markers and a different voice config — the
  scaffolding doesn't need to change. Each dialect would take ~half a day
  of linguistics-research-plus-prompt-engineering.

### What I would budget for a v2 — concrete

If Olimi gave me a $200/month tooling budget and two weeks:
- ElevenLabs Starter ($22/mo) for voice cloning with Egyptian reference clips
- Gemini paid tier (~$10/mo at our volumes) to remove rate limits
- 1 week building the evaluator-agent + closing the feedback loop
- 1 week adding multimodal QA agent and second TTS provider

End state: a self-tuning Egyptian Arabic synthetic-speech factory that
fine-tunes Whisper nightly and tells you exactly which prompt categories
need more samples next.

---

## Tests

`pytest tests/` covers the critical path:

- Deterministic allocator: cap, floor, sum invariants
- Manifest idempotency: re-running a stage doesn't duplicate
- WER/CER computation with Arabic text
- Pydantic schema validation against expected agent outputs

Agent quality (does the Critic actually reject MSA?) is checked qualitatively
via the manifests, not via unit tests — that's where the README narrative does
the work.

---

## What's in `data/exports/<run_name>/` as the submitted sample

I'm including ~30 reviewed clips spanning all 8 categories, with full
provenance (prompt → audio → ASR → judge verdict). See `dataset.jsonl` for
the canonical record. The `wavs/` directory contains the audio.

The `daily_casual` and `code_switched` samples are the most representative of
what makes Egyptian challenging — they exercise dialect particles, real Cairo
phonology, and English loanwords mid-sentence.
