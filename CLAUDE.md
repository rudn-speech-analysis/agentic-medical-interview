# CLAUDE.md — codebase overview

A class project: the **spectacle** of an AI interviewer conducting a *structured
medical interview* against an AI patient while a human watches — plus tooling to
mass-generate interviews, score them, analyse them, and (newer) run them with
real human voices and prosodic analysis.

For *how to run* things see [README.md](README.md). This file explains **what
each Python file does**. The three `*.md` design docs are the source material:
`1_theory.md` (background), `2_protocol.md` (the interview script),
`3_rubric.md` (the coded-variable scheme + Part-III analysis spec).

## Data flow

```
persona card ──▶ Interviewee (AI patient)
                      ▲   │ reply
              question│   ▼
        run_interview loop (session.py) ──▶ AI interviewer
                      │  (asks via talk_to_user, codes rubric via tools)
                      ▼
        GlobalState (transcript + coded vars)
                      ▼
        output_writer ──▶ output/<stamp>_<persona>_{transcript.md, rubric.json, rubric.csv}
                      ▼
   aggregate (dataset.csv) ──▶ analyze (charts) ──▶ report (HTML) ;  evaluate (scorecard)
```

In **speech mode** each spoken turn additionally goes through `speech.py`
(TTS / prosody measurement / STT / SER) and is archived as audio + a
`*_prosody.json`.

## Engine & agents

- **session.py** — the reusable `run_interview(patient_fn, …)` loop + the
  interviewer `SYSTEM_PROMPT` + `build_registry()`. Persona-agnostic: it only
  gets a `patient_fn` and display callbacks. Hooks: `annotate_reply` (decorate
  the patient reply, e.g. append prosody), `voice_act_interviewer` (duet: a
  human voices the drafted question; ASR is rewritten into the interviewer
  agent's history via `_rewrite_talk_arg`), `clean_interviewer_asr`.
- **interviewee.py** — the AI patient (`Interviewee`), driven by a persona card.
  Streams replies; tools: `ask_supervisor`, `aside`, `set_voice` (speech mode).
  `override_last_reply()` (voice-acting: rewrite memory to what the human said)
  and `cleaned_asr()` (delegates to `llm.clean_asr`).
- **global_state.py** — `GlobalState`: protocol cursor, consent, answers,
  probes, observations, coded `rubric` dict, and the running `transcript`
  (each entry tagged with its section).
- **llm.py** — shared OpenAI-compatible client (DeepSeek backend), reads
  `config.env`. Also `clean_asr()` — LLM pass that repairs ASR noise while
  preserving meaning (used by voice-acting/duet).

## Protocol, rubric & tools

- **protocol.py** — the interview as `ProtocolSection`s revealed one at a time
  (intro → V1…V10 → closing), with verbatim questions, probes, and mandatory
  `required_probes`. Domain helpers: `BLOCK_OF_SECTION`, `block_title()`.
- **rubric.py** — machine-readable form of `3_rubric.md`: the `VARIABLES`
  schema (type/allowed values/block) and the composite-index formulas
  (`compute_indices` → CHS/PBI/PSRI/BRI/TEI) + `chs_band`.
- **base_tool.py** — `BaseTool` ABC: a tool supplies its API definition and
  `execute`. **registry.py** — `ToolRegistry` (register / `get_api_definitions`
  / `dispatch`).
- **interview_tools.py** — interviewer tools: `talk_to_user`, `advance_section`,
  `record_consent`, `record_answer`, `log_probe`, `record_refusal`,
  `add_observation`, `get_interview_state`, `set_patient_name`, `end_interview`.
- **rubric_tools.py** — `list_rubric_variables`, `encode_variable`,
  `get_rubric_progress` (flags missing mandatory probes).
- **persona_loader.py** — load/list persona cards (JSON in `personas/`), build
  the patient system prompt, transient `random_variation()` mood modifiers.

## Speech / prosody (optional, needs the speech venv)

- **speech.py** — the whole voice pipeline. `VoiceDirective` (how a line should
  sound) → Silero TTS → prosody measurement (parselmouth F0/intensity/jitter,
  silero-VAD pauses, openSMILE) → STT (faster-whisper) → SER (wav2vec2/DUSHA) →
  OGG archive (**ffmpeg subprocess**, libsndfile fallback). `SpeechPipeline`
  orchestrates per interview; audio work runs in a crash-isolated worker
  **process pool** with a `crash_handler` retry policy. Prompt blocks for both
  agents (incl. `PATIENT_ACTING_PROMPT`, `INTERVIEWER_DUET_PROMPT`).
- **prosody_domains.py** — tag each voiced reply with the interview domain it
  occurred in (at write time, or backfill old data from the transcript):
  `python -m agentifier.prosody_domains`.

## Outputs, analysis & reporting

- **output_writer.py** — writes `transcript.md` + `rubric.json` + `rubric.csv`
  (+ `*_audio/` and `*_prosody.json` in speech mode), with globally-unique
  filenames; tags voiced replies with their domain; records `author`/`duet`.
- **aggregate.py** — merge every `*_rubric.csv` into `output/dataset.csv`
  (`collect_rows`/`write_dataset`) + print a summary.
- **analyze.py** — Part-III charts into `output/analysis/`: correlations,
  k-means clusters, index distributions, CHS regression, word clouds, and the
  prosody charts (`prosody_by_domain`, `prosody_vs_indices`, validation, WER,
  SER). Needs the analysis venv (pandas/sklearn/matplotlib/wordcloud).
- **report.py** — pure-stdlib HTML: per-interview pages (transcript + audio +
  coded vars + indices + eval), the aggregate `report.html` (summary + domain
  crosswalk + chart gallery), and `codebook.html`. Duet hides AI scaffolding.
- **evaluate.py** — score a finished interview: rubric coverage, mandatory
  probes, index accuracy vs the card's `reference_profile`, consent-scenario
  correctness, and an LLM judge for the hidden key fact.

## Entry points & UI

- **main.py** — interactive CLI. Watch AI↔AI, or `--manual` (you are the
  patient), `--speech` (voice the AI patient), `--voice-acting`/`--act` (agent
  drafts, you voice it), `--duet` (two humans voice both sides). Guarded by
  `if __name__ == "__main__"` so spawned speech workers don't re-run it.
- **batch.py** — headless mass generation on a thread pool
  (`execute_interview`), balanced persona sampling, `--speech`/`--stt`/`--tui`,
  exponential-backoff crash policy for the audio pool.
- **tui.py** — curses scoreboard for `batch --tui`: one square per interview,
  live dialogue pane, status colors.
- **display.py** — ANSI colors, `label()`, `aside()`, and the typing/streaming
  animation (`type_out`, `stream_printer`; `TYPE_DELAY` in config.env).

## Top-level

- **interview.sh** — launcher; routes subcommands and selects the right venv
  (analysis/speech) per command. **config.env** — `KEY=VALUE` settings (API key,
  `SPEECH_*` flags incl. `SPEECH_CLEAN_ASR`). **requirements*.txt** — core /
  analysis / speech deps. **personas/** — 20 JSON patient cards.

## Conventions / gotchas

- Never `rm -rf output/` — it holds the collected dataset. All readers recurse
  and **dedupe by `respondent_id`**, so batch folders combine safely.
- Speech is **RAM-bound** (~1.5–2.5 GB per worker); native audio libs are not
  thread-safe → they run in worker processes. A worker crash is usually OOM.
- `config.env` is loaded by `llm.py` on import; read `SPEECH_*` flags at runtime
  (e.g. via `speech._envflag`) where import order matters.
