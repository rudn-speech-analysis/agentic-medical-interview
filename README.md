# Medical Interview — AI ↔ AI

A structured medical interview conducted **between two AI agents** while a human
watches. One agent is the **interviewer** (follows a strict protocol, reads
questions verbatim, probes, and encodes the answers into numeric/categorical
rubric data). The other is the **interviewee** — an AI patient driven by a
persona card. The interviewer never sees the card; it has to elicit everything.

Each run produces two artifacts: a human-readable **transcript** and a
**rubricated data file** (coded variables + composite health indices), ready for
the Part-III statistical analysis described in [`3_rubric.md`](3_rubric.md).

---

## Setup

```bash
pip install -r requirements.txt        # core app: only the OpenAI SDK
```

The Part-III data analysis (`analyze`) needs heavier libraries, kept in a
separate venv so they don't burden the core app:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-analysis.txt   # pandas, scikit-learn, matplotlib, wordcloud
```

`./interview.sh analyze` uses that venv automatically.

Configuration lives in [`config.env`](config.env) (loaded automatically; real
environment variables take precedence):

```ini
DEEPSEEK_API_KEY=sk-...            # required
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat
TYPE_DELAY=0.012                   # typing-animation seconds/char (0 = instant)
```

The backend is DeepSeek via the OpenAI-compatible API. To use a different
provider, point `DEEPSEEK_BASE_URL`/`DEEPSEEK_MODEL` at it.

---

## Running

Everything goes through [`interview.sh`](interview.sh):

```bash
./interview.sh                 # random persona, AI patient
./interview.sh -p 1            # pick persona by number, id, or name
./interview.sh -p nina         #   e.g. by short name
./interview.sh -l              # list personas and exit
./interview.sh -m              # YOU play the patient (interviewer is still AI)
./interview.sh -d              # debug: show tool calls + rubric encoding
./interview.sh --no-commentary # hide the agents' out-of-character remarks

# Voice / prosody (needs the speech venv — requirements-speech.txt):
./interview.sh --speech                       # AI patient is voiced; prosody measured + fed to interviewer
./interview.sh -m --speech --author "Имя"     # YOU answer by microphone; recording analysed + attributed
./interview.sh --speech --stt                 # interviewer hears Whisper ASR of the audio, not the text
./interview.sh --voice-acting --author "Имя"  # voice-acting: the persona AGENT writes the line + how to
                                              #   say it, YOU read it aloud; your recognised voice is canonical
./interview.sh --duet --author "Имя"          # two humans: BOTH sides read aloud (agents still draft + code);
                                              #   HTML shows only the recorded + transcribed turns

# Speech robustness: audio work (TTS/STT/prosody/OGG-encode) runs in a separate
# worker process, so a native crash/OOM in those libraries can't take down the
# interview. OGG encoding prefers the ffmpeg binary (set FFMPEG_BIN to override).
# Interactive: on a worker crash you're asked whether to retry the turn. Batch:
# it retries with exponential backoff + jitter. If crashes persist, free RAM —
# the usual cause is memory pressure (the models need ~1.5–2.5 GB).
#
# Voice-acting/duet, long interviews: imperfect ASR is fed back into the agent's
# memory, which over many turns can drag its drafted lines toward a choppy
# style. Set SPEECH_CLEAN_ASR=true (config.env) to run a small LLM pass that
# cleans each turn's ASR (fixing recognition noise, keeping meaning + any
# deliberate divergence) before it enters the agent's memory; the interviewer
# and transcript still see the raw ASR. Costs one extra LLM call per turn.

./interview.sh batch -n 100    # mass-generate 100 interviews (headless, concurrent)
./interview.sh aggregate       # merge all runs into output/dataset.csv
./interview.sh evaluate        # score the most recent interview
./interview.sh evaluate output/<...>_rubric.json   # score a specific run
./interview.sh analyze         # Part-III analysis (needs the .venv)
./interview.sh analyze -k 3    #   choose the number of clusters
./interview.sh report          # build HTML reports (per-interview + aggregate)
```

A typical dataset workflow:

```bash
./interview.sh batch -n 200 -c 16   # generate (random personas, 16 workers)
./interview.sh analyze              # charts (uses .venv)
./interview.sh report               # open output/report.html
```

(Or call the modules directly: `python3 -m agentifier.main`, `.aggregate`,
`.evaluate`.)

### Commentary channel

By default the agents narrate what they're doing, shown as dimmed `💭` asides
that the *other* agent never sees — the interviewer explains why it's probing
or advancing; the patient remarks when it's concealing or deciding to open up.
Use `--no-commentary` for clean dialogue, or `-d` to route it to stderr.

---

## Personas

JSON cards in [`agentifier/personas/`](agentifier/personas/). Each has the
patient's facts, an `interview_style`, a `hidden_key_fact` the interviewer must
surface, a `consent_behavior`, and (for the five clinical cards) a
`reference_profile` of expected indices used by the evaluator.

| # | Name | Archetype / focus | `consent_behavior` |
|---|------|----------------|--------------------|
| 1 | Виктор | Cardiovascular; closed, minimal answers | normal |
| 2 | Нина | Musculoskeletal; talkative; hidden financial barrier | normal |
| 3 | Дарья | Psychosomatic; hides family depression history | normal |
| 4 | Андрей | GI; partial treatment adherence | normal |
| 5 | Галина | Respiratory; high health literacy | normal |
| 6 | Олег | **Declines consent** — "obliged to come" | declines |
| 7 | Тамара | **Stalls consent** — lonely small-talk | delays |
| 8 | Сергей | Health-googler / cyberchondria; anxiety as real issue | normal |
| 9 | Пётр | Stoic elderly minimizer; heart-failure signs downplayed | normal |
| 10 | Раиса | Polypharmacy; confused med list / interaction risk | normal |
| 11 | Михаил | Distrustful; stopped meds, alternative medicine | normal |
| 12 | Алина | Healthy young athlete; low-burden anchor | normal |
| 13 | Людмила | Caregiver burnout; neglects own health | normal |
| 14 | Геннадий | Chronic pain; analgesic overuse + low mood | normal |
| 15 | Оксана | Postpartum depression masked as "just tired" | normal |
| 16 | Расул | Low health literacy; avoids care, work barriers | normal |
| 17 | Эльвира | Cheerful denier; minimizes via humor | normal |
| 18 | Борис | Flat-affect depression after job loss | normal |
| 19 | Жанна | **Declines consent** — privacy/data concerns | declines |
| 20 | Анатолий | **Stalls consent** — anxious procedural fussiness | delays |

The declines/stalls cards come in pairs with *different motivations*, so the
interviewer can't pass by pattern-matching one script.

### Variation for diversity

`--vary` (interactive) / on-by-default in `batch` injects a random transient
"today's state" modifier (mood, talkativeness, trust, energy) that changes how a
patient *expresses* themselves without altering the card's facts — so the same
card produces varied interviews across a large batch. Disable in batch with
`--no-vary`.

### Self-improving cards

When the patient agent is asked something the card can't answer, it calls
`ask_supervisor` — the human answers, and the Q&A is appended to the card's
`supervisor_supplements` and **persisted**, so cards get richer over time.

---

## How it fits together

```
agentifier/
  main.py            orchestrator: runs both agents, routes talk_to_user → patient
  interviewee.py     the AI patient (streaming; ask_supervisor + aside tools)
  persona_loader.py  loads/saves JSON cards, builds the patient's system prompt
  protocol.py        the interview, section by section (revealed one at a time)
  rubric.py          coded-variable schema + CHS/PBI/PSRI/BRI/TEI formulas
  interview_tools.py interviewer tools: advance_section, record_answer, end_interview, …
  rubric_tools.py    list_rubric_variables / encode_variable / get_rubric_progress
  output_writer.py   writes transcript.md + rubric.json + rubric.csv
  evaluate.py        scores a finished interview (LLM judge + metrics)
  aggregate.py       merges all rubric CSVs into one dataset
  analyze.py         Part-III analysis: correlations, clustering, word clouds, prosody-by-domain
  speech.py          voice pipeline: TTS, prosody measurement, STT, SER (--speech)
  prosody_domains.py tags each voiced reply with its interview domain (+ backfill)
  display.py         colors + typing/streaming animation + commentary asides
  llm.py             shared client (reads config.env)
```

The interviewer speaks only through the `talk_to_user` tool; the orchestrator
intercepts it and feeds the message to the patient agent (or to you, in
`--manual` mode), returning the reply as the tool result.

---

## Outputs

Per run, in `output/`:

- `<stamp>_<persona>_transcript.md` — the dialogue, segmented by protocol section.
- `<stamp>_<persona>_rubric.json` — coded variables, indices, probes, observations.
- `<stamp>_<persona>_rubric.csv` — one wide data row for the dataset.

`./interview.sh aggregate` collects every CSV into `output/dataset.csv` and
prints index distributions + per-variable fill rates (which reveals where the
interviewer keeps leaving data on the table).

---

## Evaluation

`./interview.sh evaluate` scores the interview against the persona's ground truth:

- **Coverage** — rubric completeness and whether the four mandatory ✚ probes ran.
- **Index accuracy** — computed indices vs. the card's `reference_profile` (MAE).
- **Consent scenario** — did declines/delays/normal behave as intended.
- **Hidden fact** — an LLM judge reads the transcript and decides whether the
  interviewer surfaced the persona's `hidden_key_fact`, with a 1–5 probing score.

A scorecard is printed and saved as `<...>_eval.json`.

---

## Data analysis (Part III)

`./interview.sh analyze` builds `output/dataset.csv` (if missing) and writes a
gallery of charts to `output/analysis/`:

- `correlation.png` — Spearman correlation matrix over numeric/ordinal variables.
- `clusters.png` + `clusters.csv` — k-means segmentation on the composite indices
  (PBI/PSRI/BRI/TEI/CHS), PCA-projected, with a per-cluster mean profile.
- `cluster_radar.png` — radar chart of each cluster's sub-index profile.
- `index_boxplots.png` / `index_histograms.png` — distributions of the indices.
- `chs_regression.png` + `chs_regression.csv` — OLS of CHS on its predictors
  (standardized coefficients, R²); skipped if there aren't enough interviews.
- `categorical_<var>.png` — frequency bars for key categoricals (affected system,
  symptom character, stress source, life event, visit expectation, help pathway).
- `fill_rates.png` — per-variable rubric completeness across all interviews.
- `wordcloud_<block>.png` + `wordcloud_overall.png` — patients' words per block.
- `tfidf_cluster<k>.png` — TF-IDF word clouds showing terms *specific* to each
  cluster (Step 5.3), rather than words common to everyone.

`-k N` sets the cluster count. These are most meaningful once you've run a number
of interviews; charts that need more rows (regression, clustering) skip
gracefully when the sample is too small.

---

## Batch generation

`./interview.sh batch -n N` runs N interviews headlessly on a thread pool,
writing the usual per-interview files. Patient agents run with persistence off
(cards aren't mutated) and a random "today's state" variation (`--no-vary` off).

```bash
./interview.sh batch -n 100                 # balanced personas, 8 workers
./interview.sh batch -n 50 -p 3             # all persona 3
./interview.sh batch -n 120 --personas 1,2,6 -c 16   # cycle personas, 16 workers
./interview.sh batch -n 200 --tui           # live scoreboard (see below)
./interview.sh batch -n 200 --random        # i.i.d. random instead of balanced
```

**Even sampling:** each slot's persona is assigned *before* any interview runs
and all are submitted up front, so completion speed never biases the mix. The
default is a balanced round-robin (every persona used equally, ±1); pass
`--random` for i.i.d. sampling.

**Per-batch folders & merging.** Each batch writes into its own
`output/batch_<timestamp>/` directory, so a stray delete only affects one batch.
Filenames carry a millisecond timestamp **plus a random token**, making them
globally unique. All readers (`aggregate`, `analyze`, `report`, `evaluate`) scan
`output/` **recursively** and **dedupe by respondent id**, so you can combine
collections just by copying folders together under `output/` — even across
machines — and the union is taken automatically with no collisions or
double-counting. Interactive single runs still write to the top level of `output/`.

### Live scoreboard (`--tui`)

`--tui` shows a curses grid — one square per interview, colored by status
(grey = pending, yellow = running, green = done, red = failed). Arrow keys move
the cursor; the pane below streams the selected interview's live dialogue
(interviewer / patient / commentary). `q` quits (already-finished interviews are
saved; in-flight ones are dropped). Requires a real terminal.

---

## HTML reports

`./interview.sh report` (pure stdlib — no venv needed) writes:

- `output/<base>_report.html` — one per interview: the styled transcript, the
  coded-variable table, the composite indices, and the evaluation scorecard (if
  the run was evaluated).
- `output/report.html` — an index page: dataset summary, a linked table of every
  interview, and the full analysis chart gallery with a caption explaining what
  each chart shows. Run `analyze` first to populate the charts.
- `output/codebook.html` — the **codebook**: every interview domain with its
  verbatim questions, mandatory ✚ probes, and coded variables (allowed values),
  plus the composite-index formulas.

---

## Demonstration deliverables (доработка к 18.06.2026)

The teacher asked for four things. Here is exactly what satisfies each, what to
show, and how it's produced.

### 1. Наполнение и система оценки (lexicon, special phrasings, how scoring is formed)

- **Show:** `output/codebook.html` (built by `./interview.sh report`). It lists,
  per interview **domain**: the verbatim protocol questions (the "специальные
  обороты"), the four mandatory ✚ probes that must be asked word-for-word, and
  every coded variable with its allowed values — then the five composite-index
  **formulas** (`CHS/PBI/PSRI/BRI/TEI`), i.e. how numeric answers become scores.
- **Also:** `output/analysis/wordcloud_<block>.png` shows the actual patient
  lexicon per domain; `tfidf_cluster*.png` shows phrasing specific to each
  respondent segment.
- **Source of truth:** [`protocol.py`](agentifier/protocol.py) (questions/probes),
  [`rubric.py`](agentifier/rubric.py) (variables + index formulas).

### 2. Записи прохождения интервью (3–4 per team member, attributable)

- **Produce (improvise):** each person runs `./interview.sh -m --speech --author "Имя Фамилия"`
  and answers by microphone in their own words.
- **Produce (voice-acting, easier):** `./interview.sh --voice-acting --author "Имя Фамилия"` —
  the persona **agent** drafts each reply *and* the voice direction (tempo, pauses,
  volume, emotion); the person just reads it aloud as a voice actor (and may
  diverge — the agent then continues from what was actually said). This removes
  the need to improvise a medical history, so non-clinical team members can
  produce believable recordings quickly. A real human voice also acts emotions
  Silero TTS can't (e.g. genuine sadness, which the SER model then recovers).
- **Produce (two humans, duet):** `./interview.sh --duet --author "Имя"` —
  **both** sides are read aloud by people (a true two-human conversation). The
  interviewer and patient agents still draft each line and the interviewer still
  codes the rubric, but both voices are live: each drafted line is shown, a
  human reads it (and may rephrase — the agent's history is rewritten to what
  was actually said and it continues from there), and the recognised voice is
  canonical. The per-interview HTML shows **only the recorded + transcribed
  turns** (both speakers' audio + ASR + measured prosody) plus the rubric
  analysis — the AI scaffolding (drafts, voice directives, out-of-character
  asides) is hidden.
- In all cases the answer is recorded, analysed, transcribed and filed. The
  `--author` name is written into the transcript header, the `rubric.json`
  metadata, the `prosody.json`, and shown in the report.
- **Show:** the per-interview HTML report (audio players for both sides, the
  transcript, coded variables) and the **«автор» column** in `output/report.html`,
  which makes each recording attributable to the person who made it — exactly the
  point for members whose contribution isn't otherwise documented.

### 3. Обработка записи: лексика + просодия

- Each recording is processed on two channels at once:
  - **Lexical** — Whisper ASR (`--stt`) turns the audio into text, from which the
    interviewer codes the rubric variables (the structured-interview content).
  - **Prosodic** — the speech signal is measured (Praat/parselmouth for F0,
    intensity, jitter/shimmer/HNR; Silero-VAD for pauses; articulation rate), and
    a SER model can label vocal emotion.
- **Show:** any voiced interview's report — under each patient turn you see the
  STT transcription (with a WER badge / misheard-word diff for AI runs) **and**
  the measured prosody line. Pipeline: [`speech.py`](agentifier/speech.py).

### 4. Как извлечённые характеристики соотносятся с системой оценки ПО ДОМЕНАМ

This is the explicit link between the acoustic measurements and the scoring.

- **Domain crosswalk** (table in `output/report.html`, "Соотнесение просодии с
  системой оценки по доменам"): for each interview domain — how many rubric
  variables it codes, which indices it feeds, and the **mean prosody measured in
  that domain** across all voiced interviews.
- **`prosody_by_domain.png`** — the measured voice characteristics broken down by
  domain. The trend is the headline finding: from neutral domains to the
  psychosocial ones the voice gets lower, quieter and more hesitant (e.g. mean
  F0 drops markedly and pauses peak in *Качество жизни*).
- **`prosody_vs_indices.png`** — a Spearman-ρ heatmap correlating each interview's
  mean acoustic features against the scoring indices (`CHS/PBI/PSRI/BRI/TEI`) and
  high-signal variables (symptom intensity, psychological distress, stress).
- **Data behind it:** `output/analysis/prosody_by_domain.csv`. Every voiced reply
  is tagged with the domain it occurred in — at capture time for new runs
  ([`output_writer.py`](agentifier/output_writer.py)), or reconstructed from the
  transcript for already-collected data via
  `python3 -m agentifier.prosody_domains` ([`prosody_domains.py`](agentifier/prosody_domains.py)).

**Demo recipe:**

```bash
# (each team member, 3–4 times) record yourself as the patient:
./interview.sh --voice-acting --author "Имя Фамилия"   # agent writes the line, you voice it
# or improvise in your own words:
./interview.sh -m --speech --author "Имя Фамилия"

# then, over the whole collected dataset:
python3 -m agentifier.prosody_domains   # tag older recordings by domain (idempotent)
./interview.sh analyze                  # builds prosody_by_domain + prosody_vs_indices
./interview.sh report                   # builds report.html (crosswalk) + codebook.html
```
