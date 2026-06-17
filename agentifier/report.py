"""Generate self-contained HTML reports from interview outputs.

    python -m agentifier.report

Writes:
  * output/<base>_report.html  — one per interview (transcript + coded data + eval)
  * output/report.html         — an index: dataset summary, links to every
                                  interview, and the analysis chart gallery with
                                  explanatory captions.

Pure stdlib (reads the JSON/MD/PNG files already produced) so it runs without
the analysis venv.  Run `analyze` first if you want the charts populated.
"""

from __future__ import annotations

import difflib
import html
import json
import re
from pathlib import Path

from agentifier import rubric
from agentifier.protocol import SECTIONS, BLOCK_TITLES

OUTPUT_DIR = Path(__file__).parent.parent / "output"
ANALYSIS_DIR = OUTPUT_DIR / "analysis"

_CSS = """
body { font-family: -apple-system, Segoe UI, Roboto, sans-serif; max-width: 980px;
       margin: 0 auto; padding: 2rem 1.5rem; color: #1c2330; line-height: 1.5; }
h1, h2, h3 { color: #16324f; }
a { color: #1769aa; }
.meta { color: #5b6675; font-size: .9rem; }
.card { background: #f6f8fb; border: 1px solid #e2e8f0; border-radius: 10px;
        padding: 1rem 1.25rem; margin: 1rem 0; }
.bar-wrap { background: #e2e8f0; border-radius: 6px; height: 16px; width: 240px;
            display: inline-block; vertical-align: middle; overflow: hidden; }
.bar { height: 100%; background: linear-gradient(90deg,#3b82f6,#ef4444); }
table { border-collapse: collapse; width: 100%; font-size: .88rem; }
th, td { text-align: left; padding: 4px 8px; border-bottom: 1px solid #e8edf3; }
th { color: #16324f; }
.dialogue .turn { margin: .4rem 0; padding: .5rem .8rem; border-radius: 10px; max-width: 85%; }
.dialogue .interviewer { background: #e7f0fb; }
.dialogue .patient { background: #eafaf0; margin-left: auto; }
.dialogue .who { font-weight: 600; font-size: .78rem; color: #5b6675; }
.dialogue .aside { color: #94a3b8; font-style: italic; font-size: .82rem; margin: .25rem 0 .25rem .5rem; }
.dialogue .voice { margin: .15rem 0 .6rem auto; max-width: 85%; text-align: right; }
.dialogue .voice-interviewer { margin: .15rem auto .6rem 0; text-align: left; }
.dialogue .voice audio { width: 260px; height: 28px; vertical-align: middle; }
.dialogue .voice .prosody { color: #8a7a52; font-size: .75rem; display: block; }
.dialogue .voice .directive { color: #b0a584; font-size: .72rem; font-style: italic; display: block; }
.dialogue .voice .stt { color: #5b6675; font-size: .78rem; display: block; }
.dialogue .voice .stt mark { background: #fde68a; border-radius: 3px; padding: 0 2px; }
.dialogue .voice .stt .lost { color: #dc2626; text-decoration: line-through; opacity: .7; }
.wer-badge { display: inline-block; padding: 0 6px; border-radius: 999px;
             font-size: .7rem; background: #e2e8f0; color: #334155; }
.section-divider { color: #94a3b8; font-size: .8rem; text-transform: uppercase;
                   letter-spacing: .05em; margin: 1.2rem 0 .3rem; border-top: 1px dashed #cbd5e1; padding-top: .6rem; }
.ok { color: #16a34a; } .bad { color: #d97706; }
figure { margin: 1.5rem 0; }
figure img { max-width: 100%; border: 1px solid #e2e8f0; border-radius: 8px; }
figcaption { color: #5b6675; font-size: .9rem; margin-top: .4rem; }
.pill { display: inline-block; padding: 2px 10px; border-radius: 999px;
        background: #16324f; color: #fff; font-size: .8rem; }
"""


def _esc(s) -> str:
    return html.escape(str(s))


def _bar(value: float) -> str:
    pct = max(0, min(1, value)) * 100
    return f'<span class="bar-wrap"><span class="bar" style="width:{pct:.0f}%"></span></span> {value:.2f}'


def _page(title: str, body: str) -> str:
    return (f"<!doctype html><html lang='ru'><head><meta charset='utf-8'>"
            f"<meta name='viewport' content='width=device-width, initial-scale=1'>"
            f"<title>{_esc(title)}</title><style>{_CSS}</style></head>"
            f"<body>{body}</body></html>")


# ---------------------------------------------------------------------------
# Per-interview report
# ---------------------------------------------------------------------------

_TURN_RE = re.compile(r"\*\*(Интервьюер|Пациент):\*\*\s*(.+)")
_ASIDE_RE = re.compile(r"^\*(💭.+?)\*\s*$")
_SECTION_RE = re.compile(r"^###\s*\[(.+?)\]")
_PROSODY_LINE_RE = re.compile(r"^\*\*[🎙👂]")  # rendered from records instead


def _norm_word(w: str) -> str:
    return re.sub(r"[^а-яa-z0-9]", "", w.lower().replace("ё", "е"))


def _stt_diff_html(truth: str, heard: str) -> str:
    """The STT text with channel damage highlighted: mishearings/insertions
    are <mark>ed, words the recognizer dropped appear struck-through in red.
    Comparison ignores case/punctuation so only real differences light up."""
    t_words, h_words = truth.split(), heard.split()
    sm = difflib.SequenceMatcher(None, [_norm_word(w) for w in t_words],
                                 [_norm_word(w) for w in h_words], autojunk=False)
    out = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            out.append(_esc(" ".join(h_words[j1:j2])))
        elif op == "delete":
            out.append(f'<span class="lost">{_esc(" ".join(t_words[i1:i2]))}</span>')
        else:  # replace / insert — what the recognizer (mis)heard
            out.append(f"<mark>{_esc(' '.join(h_words[j1:j2]))}</mark>")
            if op == "replace":
                out.append(f'<span class="lost">{_esc(" ".join(t_words[i1:i2]))}</span>')
    return " ".join(p for p in out if p)


def _audio_tag(audio_href: str) -> str:
    return f'<audio controls preload="none" src="{_esc(audio_href)}"></audio>'


def _voice_html(rec: dict, audio_href: str, hide_ai: bool = False) -> str:
    """Audio player + measured prosody + SER + STT diff + (for AI patients)
    the directive ground truth, under a patient bubble. Robust to recorded
    (human) replies, which have no directive and no WER. `hide_ai` (duet mode)
    suppresses AI-authored scaffolding (the agent's voice directive and drafted
    line), keeping only what was human-recorded + measured."""
    f = rec.get("features", {})
    d = rec.get("directive")  # None for human recordings
    measured = (f"темп {f.get('articulation_rate_sps', '?')} слог/с · "
                f"паузы {f.get('pause_count', 0)} (Σ{f.get('pause_total_s', 0)} с) · "
                f"F0 {f.get('f0_mean_hz', 0):.0f} Гц · {f.get('intensity_mean_db', 0):.0f} дБ")
    ser = rec.get("ser")
    if ser:
        measured += f" · SER: {ser.get('label','?')} ({ser.get('score',0):.2f})"

    stt_line = ""
    if rec.get("stt_text"):
        if d is not None and rec.get("wer") is not None:
            # AI patient: compare ASR against the known ground-truth text
            stt_line = (f'<span class="stt">👂 услышано '
                        f'<span class="wer-badge">WER {rec["wer"]:.0%}</span> '
                        f'{_stt_diff_html(rec.get("text", ""), rec["stt_text"])}</span>')
        else:
            # human recording: no ground truth, just show the transcription
            stt_line = (f'<span class="stt">👂 распознано: '
                        f'{_esc(rec["stt_text"])}</span>')

    directive_line = ""
    if d is not None and not hide_ai:
        intent = ("намерение агента" if rec.get("acted") else "задано")
        directive_line = (f'<span class="directive">{intent}: {_esc(d.get("tempo","?"))} · '
                          f'паузы: {_esc(d.get("pauses","?"))} · {_esc(d.get("volume","?"))} · '
                          f'эмоция: {_esc(d.get("emotion","?"))}</span>')

    # Voice-acting: show what the agent drafted vs what the human actually said.
    acted_line = ""
    if rec.get("acted") and rec.get("agent_text") and not hide_ai:
        dv = rec.get("divergence")
        badge = (f'<span class="wer-badge">расхождение {dv:.0%}</span> '
                 if dv is not None else "")
        acted_line = (f'<span class="directive">🎭 сценарий агента: {badge}'
                      f'«{_esc(rec["agent_text"])}»</span>')
    return (f'<div class="voice">{_audio_tag(audio_href)}'
            f'{stt_line}'
            f'<span class="prosody">🎙 {_esc(measured)}</span>'
            f'{directive_line}{acted_line}</div>')


def _interviewer_audio_html(rec: dict, audio_href: str) -> str:
    return f'<div class="voice voice-interviewer">{_audio_tag(audio_href)}</div>'


def _transcript_html(md_text: str, speech: dict | None = None,
                     audio_rel: str = "", hide_ai: bool = False) -> str:
    """`speech` is the parsed *_prosody.json (or None for classic interviews);
    its patient replies and interviewer lines are matched to the respective
    turns by order, so both sides of the interview get an audio player.
    `hide_ai` (duet mode) drops AI-authored out-of-character asides and the
    per-reply directive/draft scaffolding, leaving only the human-recorded +
    transcribed conversation and its measured prosody."""
    replies = (speech or {}).get("replies", [])
    interviewer = (speech or {}).get("interviewer_lines", [])
    patient_idx = interviewer_idx = 0
    out = ['<div class="dialogue">']
    for line in md_text.splitlines():
        m_sec = _SECTION_RE.match(line)
        if m_sec:
            out.append(f'<div class="section-divider">{_esc(m_sec.group(1))}</div>')
            continue
        m_aside = _ASIDE_RE.match(line.strip())
        if m_aside:
            if not hide_ai:  # asides are AI-authored — hidden in duet mode
                out.append(f'<div class="aside">{_esc(m_aside.group(1))}</div>')
            continue
        if _PROSODY_LINE_RE.match(line.strip()):
            continue  # measurement line; shown via _voice_html instead
        m_turn = _TURN_RE.search(line)
        if m_turn:
            who, text = m_turn.group(1), m_turn.group(2)
            cls = "interviewer" if who == "Интервьюер" else "patient"
            out.append(f'<div class="turn {cls}"><div class="who">{_esc(who)}</div>{_esc(text)}</div>')
            if who == "Пациент" and patient_idx < len(replies):
                rec = replies[patient_idx]
                if rec.get("wav"):
                    out.append(_voice_html(rec, f"{audio_rel}/{rec['wav']}", hide_ai))
                patient_idx += 1
            elif who == "Интервьюер" and interviewer_idx < len(interviewer):
                rec = interviewer[interviewer_idx]
                if rec.get("wav"):
                    out.append(_interviewer_audio_html(rec, f"{audio_rel}/{rec['wav']}"))
                interviewer_idx += 1
    out.append("</div>")
    return "\n".join(out)


def _coded_table(coded: dict) -> str:
    rows = []
    for v in rubric.VARIABLES:
        if v.name in coded:
            rows.append(f"<tr><td>{_esc(v.name)}</td><td>{_esc(coded[v.name])}</td>"
                        f"<td class='meta'>{_esc(v.description)}</td></tr>")
    if not rows:
        return "<p class='meta'>Переменные не закодированы.</p>"
    return ("<table><tr><th>переменная</th><th>значение</th><th>описание</th></tr>"
            + "".join(rows) + "</table>")


def _indices_table(indices: dict) -> str:
    rows = [f"<tr><td>{k}</td><td>{_bar(v)}</td></tr>" for k, v in indices.items()]
    return "<table>" + "".join(rows) + "</table>"


def _eval_html(ev: dict) -> str:
    if not ev:
        return ""
    cov = ev.get("coverage", {})
    idx = ev.get("indices")
    hf = ev.get("hidden_fact", {})
    parts = ["<div class='card'><h3>Оценка интервью</h3>"]
    parts.append(f"<p>Покрытие рубрики: <b>{cov.get('encoded','?')}/{cov.get('total','?')}</b> "
                 f"· обязательные зонды: <b>{cov.get('required_probes_asked','?')}</b></p>")
    if idx:
        parts.append(f"<p>Точность индексов: MAE={idx.get('mean_abs_error','?')} "
                     f"(точность {idx.get('accuracy',0)*100:.0f}%)</p>")
    surfaced = hf.get("surfaced")
    cls = "ok" if surfaced else "bad"
    parts.append(f"<p>Скрытый факт раскрыт: <span class='{cls}'>{surfaced}</span>"
                 + (f" · качество зондирования {hf['probing_quality']}/5" if hf.get("probing_quality") else "")
                 + "</p>")
    if hf.get("notes"):
        parts.append(f"<p class='meta'>{_esc(hf['notes'])}</p>")
    parts.append("</div>")
    return "".join(parts)


def build_interview_report(json_path: Path) -> tuple[Path, dict]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    base = json_path.name.replace("_rubric.json", "")
    # transcript / eval / prosody live next to the json (possibly in a per-batch subdir)
    transcript = json_path.parent / f"{base}_transcript.md"
    eval_path = json_path.parent / f"{base}_eval.json"
    prosody_path = json_path.parent / f"{base}_prosody.json"
    md_text = transcript.read_text(encoding="utf-8") if transcript.exists() else ""
    ev = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}
    speech = (json.loads(prosody_path.read_text(encoding="utf-8"))
              if prosody_path.exists() else None)
    # reports are written into output/ root; audio may sit in a batch subdir
    audio_rel = str((json_path.parent / f"{base}_audio").relative_to(OUTPUT_DIR))
    hide_ai = bool(speech and speech.get("duet"))
    data["_speech"] = ({"expose": speech.get("expose", "features"),
                        "speaker": speech.get("speaker", "?"),
                        "stt": any(r.get("stt_text") for r in speech.get("replies", [])),
                        "duet": bool(speech.get("duet")),
                        "n_replies": len(speech.get("replies", []))}
                       if speech else None)

    indices = data.get("indices", {})
    chs = indices.get("CHS", 0)
    voice_meta = ""
    if speech and hide_ai:
        voice_meta = " · 🎭 дуэт: обе стороны озвучены людьми (запись разговора)"
    elif speech:
        voice_meta = (f" · 🎙 голос: {_esc(data['_speech']['speaker'])}, "
                      f"интервьюеру видно: <b>{_esc(data['_speech']['expose'])}</b>"
                      + (" · 👂 интервьюер слышал через STT" if data["_speech"]["stt"] else ""))
    body = [
        f"<p><a href='report.html'>← к сводному отчёту</a></p>",
        f"<h1>{_esc(data.get('respondent_id', base))}</h1>",
        *( [f"<p class='meta'>Провёл/записал: <b>{_esc(data['author'])}</b></p>"]
           if data.get("author") else [] ),
        f"<p class='meta'>Персонаж: {_esc(data.get('persona_id',''))} · "
        f"согласие: {_esc(data.get('consent_given'))} · "
        f"CHS={chs} ({_esc(rubric.chs_band(chs) if isinstance(chs,(int,float)) else '')})"
        f"{voice_meta}</p>",
        _eval_html(ev),
        "<div class='card'><h3>Составные индексы</h3>" + _indices_table(indices) + "</div>",
        "<h3>Диалог</h3>", _transcript_html(md_text, speech, audio_rel, hide_ai),
        "<h3>Закодированные переменные</h3>", _coded_table(data.get("coded_variables", {})),
    ]
    out_path = OUTPUT_DIR / f"{base}_report.html"
    out_path.write_text(_page(data.get("respondent_id", base), "\n".join(body)), encoding="utf-8")
    return out_path, data


# ---------------------------------------------------------------------------
# Aggregate report (index page)
# ---------------------------------------------------------------------------

# (filename or glob, title, explanatory caption)
_GALLERY = [
    ("correlation.png", "Корреляционная матрица",
     "Spearman ρ между числовыми и порядковыми переменными. Тёплые тона — "
     "положительная связь, холодные — отрицательная. Например, ожидается связь "
     "stress_level ↔ psychological_distress."),
    ("clusters.png", "Кластеры респондентов",
     "Сегментация методом k-средних по составным индексам, спроецированная в 2D "
     "через PCA. Точки одного цвета — похожие профили нагрузки заболеваемости."),
    ("cluster_radar.png", "Профили кластеров",
     "Средние значения четырёх суб-индексов (PBI/PSRI/BRI/TEI) для каждого "
     "кластера. Чем дальше контур от центра — тем выше нагрузка по этой оси."),
    ("index_boxplots.png", "Распределение индексов",
     "Медиана, квартили и выбросы по пяти индексам в выборке."),
    ("index_histograms.png", "Гистограммы индексов",
     "Частотные распределения каждого индекса от 0 до 1."),
    ("chs_regression.png", "Предикторы общего индекса CHS",
     "Стандартизованные коэффициенты OLS-регрессии CHS на факторы образа жизни и "
     "анамнеза. Красные столбцы повышают нагрузку, синие — снижают; длина = сила влияния."),
    ("fill_rates.png", "Заполненность рубрики",
     "Доля интервью, в которых каждая переменная была закодирована. Короткие "
     "столбцы показывают, где интервьюер систематически недополучает данные."),
    ("categorical_*.png", "Категориальные частоты",
     "Распределение ключевых категориальных переменных по выборке."),
    ("wordcloud_overall.png", "Облако слов — весь корпус",
     "Слова из ответов пациентов; размер ∝ частоте (стоп-слова удалены)."),
    ("wordcloud_block*.png", "Облака слов по блокам",
     "Отдельное облако для каждого тематического блока интервью."),
    ("tfidf_cluster*.png", "TF-IDF по кластерам",
     "Слова, характерные ИМЕННО для каждого кластера (а не общие для всех) — "
     "по TF-IDF. Полезно для интерпретации, чем отличается каждый сегмент."),
    ("prosody_validation.png", "Просодия: директива → измерение",
     "Замкнутый контур речевого канала: пациент-агент задаёт, КАК он говорит "
     "(темп/паузы/высота/громкость), TTS синтезирует речь, а акустический "
     "анализ (Praat, VAD) измеряет, что реально оказалось в сигнале. "
     "Раздельные распределения по группам = заданная просодия переживает "
     "синтез и восстановима из звука."),
    ("prosody_emotions.png", "Акустический профиль эмоций",
     "Измеренные просодические характеристики, сгруппированные по эмоции, "
     "которую пациент-агент заявлял для своего голоса. Например, «тревога» "
     "ожидаемо медленнее, тише и с бо́льшим числом пауз, чем «спокойствие»."),
    ("prosody_by_domain.png", "Просодия по доменам интервью",
     "Измеренные акустические характеристики голоса пациента, разбитые по "
     "доменам структурированного интервью (блоки протокола: жалоба, анамнез, "
     "симптоматика, образ жизни, лечение, качество жизни, завершение). "
     "Показывает, КАК извлечённые характеристики меняются по доменам — например, "
     "в психосоциальных блоках речь обычно медленнее, тише, с бо́льшим числом пауз "
     "и худшим качеством голоса (HNR)."),
    ("prosody_vs_indices.png", "Просодия ↔ система оценки",
     "Корреляция (Spearman ρ) средних просодических характеристик каждого "
     "интервью с составными индексами системы оценки (CHS/PBI/PSRI/BRI/TEI) и "
     "ключевыми кодируемыми переменными (интенсивность симптома, психологический "
     "дистресс, уровень стресса). Прямой ответ на вопрос, как значения "
     "извлечённых акустических характеристик соотносятся с системой оценки."),
    ("prosody_wer.png", "Ошибка распознавания речи по просодии",
     "Word Error Rate Whisper-распознавания в зависимости от заданной манеры "
     "речи. Рост WER на тихой/медленной речи с паузами означает, что "
     "колеблющаяся речь буквально передаёт меньше информации через "
     "акустический канал."),
    ("prosody_ser_confusion.png", "Эмоции: заявлено vs распознано",
     "Матрица соответствия между эмоцией, которую пациент-агент закладывал в "
     "голос, и меткой SER-классификатора (wav2vec2, обучен на датасете DUSHA). "
     "Диагональное доминирование = эмоция переживает синтез и распознаётся."),
]


def _gallery_html() -> str:
    if not ANALYSIS_DIR.exists():
        return ("<p class='meta'>Графики ещё не построены. Запустите "
                "<code>./interview.sh analyze</code>, затем обновите отчёт.</p>")
    parts = []
    for pattern, title, caption in _GALLERY:
        files = sorted(ANALYSIS_DIR.glob(pattern)) if "*" in pattern else (
            [ANALYSIS_DIR / pattern] if (ANALYSIS_DIR / pattern).exists() else [])
        files = [f for f in files if f.exists()]
        if not files:
            continue
        parts.append(f"<h3>{_esc(title)}</h3><p class='meta'>{_esc(caption)}</p>")
        for f in files:
            parts.append(f"<figure><img src='analysis/{_esc(f.name)}' alt='{_esc(f.name)}'>"
                         f"<figcaption>{_esc(f.name)}</figcaption></figure>")
    return "\n".join(parts) if parts else "<p class='meta'>Нет графиков в output/analysis/.</p>"


def _summary_html(interviews: list[dict]) -> str:
    n = len(interviews)
    if not n:
        return "<p>Нет интервью.</p>"
    consented = sum(1 for d in interviews if d.get("consent_given"))
    chs_vals = [d.get("indices", {}).get("CHS", 0) for d in interviews]
    mean_chs = sum(chs_vals) / n
    encoded = [d.get("metadata", {}).get("encoded_count", 0) for d in interviews]
    mean_enc = sum(encoded) / n
    by_persona: dict[str, int] = {}
    for d in interviews:
        by_persona[d.get("persona_id", "?")] = by_persona.get(d.get("persona_id", "?"), 0) + 1
    persona_str = ", ".join(f"{k}×{v}" for k, v in sorted(by_persona.items()))

    # Mixed dataset: classic (text-only) interviews + voiced ones, the latter
    # split by what the interviewer was shown (expose mode).
    by_expose: dict[str, int] = {}
    for d in interviews:
        sp = d.get("_speech")
        if sp:
            by_expose[sp["expose"]] = by_expose.get(sp["expose"], 0) + 1
    voiced = sum(by_expose.values())
    voice_str = ""
    if voiced:
        detail = ", ".join(f"{k}: {v}" for k, v in sorted(by_expose.items()))
        voice_str = (f"<p>🎙 Озвученных интервью: <b>{voiced}</b> из {n} "
                     f"(видимость просодии интервьюеру — {_esc(detail)}); "
                     f"остальные {n - voiced} — классические, без голосового канала.</p>")
    return (
        "<div class='card'>"
        f"<p><span class='pill'>{n} интервью</span></p>"
        f"<p>Согласие дано: <b>{consented}/{n}</b> ({consented/n*100:.0f}%) · "
        f"средний CHS: <b>{mean_chs:.2f}</b> · "
        f"среднее число закодированных переменных: <b>{mean_enc:.0f}</b>/{len(rubric.VARIABLES)}</p>"
        f"{voice_str}"
        f"<p class='meta'>Персонажи: {_esc(persona_str)}</p>"
        "</div>"
    )


def _interview_links(items: list[tuple[Path, dict]]) -> str:
    rows = []
    for path, d in items:
        chs = d.get("indices", {}).get("CHS", 0)
        sp = d.get("_speech")
        voice = (f"🎙 {sp['expose']}" + (" +STT" if sp.get("stt") else "")) if sp else "—"
        rows.append(f"<tr><td><a href='{_esc(path.name)}'>{_esc(d.get('respondent_id', path.stem))}</a></td>"
                    f"<td>{_esc(d.get('author') or '—')}</td>"
                    f"<td>{_esc(d.get('persona_id',''))}</td>"
                    f"<td>{_esc(d.get('consent_given'))}</td>"
                    f"<td>{chs}</td>"
                    f"<td>{d.get('metadata',{}).get('encoded_count','?')}</td>"
                    f"<td>{_esc(voice)}</td></tr>")
    return ("<table><tr><th>интервью</th><th>автор</th><th>персонаж</th><th>согласие</th>"
            "<th>CHS</th><th>закодировано</th><th>голос</th></tr>" + "".join(rows) + "</table>")


# ---------------------------------------------------------------------------
# Codebook page (req #1: наполнение + как формируется система оценки)
# ---------------------------------------------------------------------------

# How the composite indices are formed (mirrors rubric.compute_indices weights),
# stated in words so the demo can show «как формируется система оценки».
_INDEX_FORMULAS = [
    ("CHS", "Composite Health Severity — общая нагрузка заболеваемости",
     "0.20·интенсивность симптома + 0.15·длительность·хронические + "
     "0.15·влияние на день + 0.15·(1−качество жизни) + 0.10·психол. дистресс + "
     "0.05·(курение, гиподинамия, стресс …)"),
    ("PBI", "Physical Burden Index — физическая нагрузка",
     "0.30·интенсивность + 0.25·число хронических + 0.20·длительность + "
     "0.15·госпитализация + 0.10·частота симптома"),
    ("PSRI", "Psychosocial Risk Index — психосоциальный риск",
     "0.30·психол. дистресс + 0.25·уровень стресса + 0.20·(нет поддержки) + "
     "0.15·жизненное событие + 0.10·изоляция"),
    ("BRI", "Behavioural Risk Index — поведенческий риск",
     "0.25·курение + 0.20·алкоголь + 0.20·гиподинамия + 0.20·отклонение сна + "
     "0.15·(плохое питание)"),
    ("TEI", "Treatment Engagement Index — вовлечённость в лечение",
     "0.25·принимает лекарства + 0.20·(не бросал курс) + 0.20·самоконтроль + "
     "0.20·визиты к врачу + 0.15·доверие медикам"),
]


def _codebook_html() -> str:
    """One page that shows the interview's content and how the scoring is built:
    per domain — the verbatim questions (special phrasings), the mandatory
    probes, and the coded variables with their allowed values — plus the
    composite-index formulas. This is the «продемонстрировать наполнение и
    систему оценки» deliverable."""
    by_block: dict[int, list] = {}
    for s in SECTIONS:
        by_block.setdefault(s.block_num, []).append(s)

    parts = ["<p><a href='report.html'>← к сводному отчёту</a></p>",
             "<h1>Кодовая книга структурированного интервью</h1>",
             "<p class='meta'>Содержание интервью по доменам (блокам протокола): "
             "дословные вопросы и обязательные зонды (✚), а также переменные "
             "рубрики, которые из ответов кодируются, с допустимыми значениями. "
             "Ниже — формулы составных индексов системы оценки.</p>"]

    for block in sorted(b for b in by_block if b != 0):
        parts.append(f"<h2>Домен {block}. {_esc(BLOCK_TITLES.get(block, ''))}</h2>")
        # protocol questions / special phrasings for this domain
        parts.append("<div class='card'><h3>Вопросы (дословно)</h3><ul>")
        for s in by_block[block]:
            parts.append(f"<li><b>{_esc(s.id)}.</b> «{_esc(s.main_text)}»")
            if s.required_probes:
                parts.append("<ul>" + "".join(
                    f"<li>✚ обязательный зонд: «{_esc(p)}»</li>" for p in s.required_probes
                ) + "</ul>")
            parts.append("</li>")
        parts.append("</ul></div>")
        # coded variables for this domain
        rows = []
        for v in rubric.variables_for_block(block):
            req = " ✚" if v.name in rubric.REQUIRED_PROBE_VARS else ""
            rows.append(f"<tr><td><code>{_esc(v.name)}{req}</code></td>"
                        f"<td>{_esc(v.description)}</td>"
                        f"<td>{_esc(v.spec())}</td></tr>")
        if rows:
            parts.append("<table><tr><th>переменная</th><th>описание</th>"
                         "<th>допустимые значения</th></tr>" + "".join(rows) + "</table>")

    parts.append("<h2>Система оценки — составные индексы</h2>")
    parts.append("<p class='meta'>Каждый индекс — взвешенная сумма кодированных "
                 "переменных, нормированная в диапазон 0…1. Так числовые ответы "
                 "превращаются в баллы по доменам оценки.</p>")
    irows = "".join(f"<tr><td><b>{_esc(k)}</b></td><td>{_esc(name)}</td>"
                    f"<td class='meta'>{_esc(f)}</td></tr>"
                    for k, name, f in _INDEX_FORMULAS)
    parts.append("<table><tr><th>индекс</th><th>смысл</th><th>формула</th></tr>"
                 + irows + "</table>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Domain crosswalk (req #4: extracted prosody ↔ scoring, by domain)
# ---------------------------------------------------------------------------

# Which scoring indices each interview domain primarily feeds (for the crosswalk).
_DOMAIN_INDEX_HINT = {
    1: "CHS, PBI", 2: "PBI, TEI", 3: "PBI, CHS", 4: "BRI",
    5: "TEI", 6: "PSRI, CHS", 7: "—",
}
_PROSODY_KEYS = [
    ("articulation_rate_sps", "темп, слог/с"),
    ("pause_total_s", "паузы, с"),
    ("f0_mean_hz", "F0, Гц"),
    ("intensity_mean_db", "громк., дБ"),
    ("hnr_db", "HNR, дБ"),
]


def _aggregate_prosody_by_domain() -> dict[int, dict]:
    """Mean prosodic features per protocol domain across all voiced interviews
    (deduped by respondent_id). Pure stdlib so the report needs no analysis
    venv. Returns {block: {n_replies, mean_<feat>...}}."""
    sums: dict[int, dict] = {}
    seen: set[str] = set()
    for pj in sorted(OUTPUT_DIR.rglob("*_prosody.json")):
        try:
            data = json.loads(pj.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        rid = data.get("respondent_id", pj.stem)
        if rid in seen:
            continue
        seen.add(rid)
        for r in data.get("replies", []):
            block = r.get("block")
            if block is None:
                continue
            feats = r.get("features", {})
            acc = sums.setdefault(block, {"n": 0, **{k: 0.0 for k, _ in _PROSODY_KEYS}})
            acc["n"] += 1
            for k, _ in _PROSODY_KEYS:
                acc[k] += float(feats.get(k) or 0.0)
    out = {}
    for block, acc in sums.items():
        n = acc["n"] or 1
        out[block] = {"n_replies": acc["n"],
                      **{k: acc[k] / n for k, _ in _PROSODY_KEYS}}
    return out


def _domain_crosswalk_html() -> str:
    prosody = _aggregate_prosody_by_domain()
    if not prosody:
        return ""
    head = ("<tr><th>домен</th><th>перем. рубрики</th><th>индексы</th>"
            "<th>реплик</th>" + "".join(f"<th>{_esc(lbl)}</th>" for _, lbl in _PROSODY_KEYS)
            + "</tr>")
    rows = []
    for block in sorted(prosody):
        if block == 0:
            continue
        p = prosody[block]
        n_vars = len(rubric.variables_for_block(block))
        cells = "".join(f"<td>{p[k]:.1f}</td>" if k != "articulation_rate_sps"
                        else f"<td>{p[k]:.2f}</td>" for k, _ in _PROSODY_KEYS)
        rows.append(f"<tr><td><b>{block}. {_esc(BLOCK_TITLES.get(block,''))}</b></td>"
                    f"<td>{n_vars}</td><td>{_esc(_DOMAIN_INDEX_HINT.get(block,'—'))}</td>"
                    f"<td>{p['n_replies']}</td>{cells}</tr>")
    return (
        "<h2>Соотнесение просодии с системой оценки по доменам</h2>"
        "<p class='meta'>Для каждого домена структурированного интервью: сколько "
        "переменных рубрики он кодирует, в какие индексы оценки он вносит вклад, и "
        "усреднённые акустические характеристики речи пациента именно в этом "
        "домене (по всем озвученным интервью). Видно, как меняется голос от "
        "нейтральных доменов к психосоциальным — прямое сопоставление извлечённых "
        "характеристик с доменами оценки.</p>"
        "<table>" + head + "".join(rows) + "</table>")


def main() -> None:
    if not OUTPUT_DIR.exists():
        print("Папка output/ пуста — сначала проведите интервью.")
        return
    json_files = sorted(OUTPUT_DIR.rglob("*_rubric.json"))  # recurse into batch dirs
    if not json_files:
        print("Не найдено *_rubric.json.")
        return

    items, seen_ids = [], set()
    for p in json_files:
        rid = json.loads(p.read_text(encoding="utf-8")).get("respondent_id", p.stem)
        if rid in seen_ids:  # same interview copied into two dirs → once
            continue
        seen_ids.add(rid)
        items.append(build_interview_report(p))
    interviews = [d for _, d in items]

    body = [
        "<h1>Сводный отчёт по интервью</h1>",
        "<p class='meta'>Структурированные медицинские интервью, проведённые между "
        "AI-интервьюером и AI-пациентами. Ниже — сводка выборки, ссылки на отдельные "
        "интервью и аналитические графики с пояснениями.</p>",
        _summary_html(interviews),
        "<p class='meta'>📘 <a href='codebook.html'>Кодовая книга</a> — "
        "содержание интервью и как формируется система оценки.</p>",
        "<h2>Интервью</h2>", _interview_links(items),
        _domain_crosswalk_html(),
        "<h2>Аналитика</h2>",
        "<p class='meta'>Графики строятся командой <code>./interview.sh analyze</code> "
        "и агрегируют все интервью в выборке.</p>",
        _gallery_html(),
    ]
    index_path = OUTPUT_DIR / "report.html"
    index_path.write_text(_page("Сводный отчёт по интервью", "\n".join(body)), encoding="utf-8")

    codebook_path = OUTPUT_DIR / "codebook.html"
    codebook_path.write_text(
        _page("Кодовая книга интервью", _codebook_html()), encoding="utf-8")

    print(f"Готово: {len(items)} отчётов по интервью + сводный отчёт + кодовая книга")
    print(f"  → {index_path}")
    print(f"  → {codebook_path}")


if __name__ == "__main__":
    main()
