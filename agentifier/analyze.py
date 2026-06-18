"""Part-III analysis over the interview dataset.

Turns the collected rubric data + transcripts into the deliverables from
`3_rubric.md` (Steps 4–6): correlations, respondent clustering, composite-index
distributions, a CHS regression, categorical frequencies, rubric fill-rates and
per-block / per-cluster (TF-IDF) word clouds.

    python -m agentifier.analyze            # uses output/dataset.csv (builds it if missing)
    python -m agentifier.analyze -k 3       # number of clusters

Requires the analysis extras (pandas, scikit-learn, matplotlib, wordcloud);
install them into .venv via requirements-analysis.txt and run with that venv —
`./interview.sh analyze` does this automatically.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless: write PNGs, never open a window
import matplotlib.pyplot as plt
from matplotlib import font_manager

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from wordcloud import WordCloud

from agentifier import aggregate

OUTPUT_DIR = Path(__file__).parent.parent / "output"
ANALYSIS_DIR = OUTPUT_DIR / "analysis"
INDEX_COLS = ["PBI", "PSRI", "BRI", "TEI", "CHS"]
SUBINDEX_COLS = ["PBI", "PSRI", "BRI", "TEI"]
_CYRILLIC_FONT = font_manager.findfont("DejaVu Sans")  # has Cyrillic glyphs

# Predictors for the CHS regression (rubric Step 6.4), used where present.
CHS_PREDICTORS = [
    "smoking", "alcohol", "stress_level", "exercise_regular", "social_support",
    "n_chronic_conditions", "recent_life_event", "locus_of_control", "TEI",
]
# A few high-signal categorical variables to chart frequencies for.
CATEGORICAL_VARS = [
    "system_affected_primary", "symptom_character", "stress_source",
    "life_event_type", "visit_expectation", "help_seeking_pathway",
]

# Minimal Russian stop-word list (rubric Step 5.1 — союзы, предлоги, местоимения).
STOPWORDS = set("""
и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по
только ее мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли
если уже или ни быть был него до вас нибудь опять уж вам ведь там потом себя
ничего ей может они тут где есть надо ней для мы тебя их чем была сам чтоб без
будто чего раз тоже себе под будет ж тогда кто этот того потому этого какой
совсем ним здесь этом один почти мой тем чтобы нее сейчас были куда зачем всех
никогда можно при наконец два об другой хоть после над больше тот через эти нас
про всего них какая много разве три эту моя впрочем хорошо свою этой перед иногда
лучше чуть том нельзя такой им более всегда конечно всю между это меня мне нас
вообще просто очень какие ещё де бывает иногда вот это свою надо никогда
всё
наверное могу вроде раньше знаете честно пью живу бывают влияет чувствую
нормально говорю знаю понимаю кажется правда сама оно особенно года назад тьфу
вечеру каждый день
александр сергеевич назад давайте алексей иванович здравствуйте извините несколько именно давайте
простите пришёл мои сказали хочу думаю задумывется сказала порядку думала думаешь чаще
сразу хотя общем жизнь сказал пока говорила неё серьёзного лет считаю
спасибо поэтому надеюсь ладно такое пару лет считаю
""".split())


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _ensure_dataset() -> pd.DataFrame:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    dataset = OUTPUT_DIR / "dataset.csv"
    if not dataset.exists():
        fieldnames, rows = aggregate.collect_rows()
        if not rows:
            raise SystemExit("Нет данных: проведите интервью, затем повторите.")
        aggregate.write_dataset(dataset, fieldnames, rows)
    return pd.read_csv(dataset)


def _save(fig, name: str) -> Path:
    path = ANALYSIS_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 1. Correlation matrix
# ---------------------------------------------------------------------------

def _seriate(corr: pd.DataFrame) -> list[int]:
    """Order variables so the most-correlated sit next to each other, via
    average-linkage hierarchical clustering on correlation distance (1−ρ).
    Returns positional indices into corr's columns; falls back to identity if
    scipy is unavailable or the matrix is degenerate."""
    n = len(corr)
    if n < 3:
        return list(range(n))
    try:
        from scipy.cluster.hierarchy import leaves_list, linkage
        from scipy.spatial.distance import squareform
    except ImportError:
        return list(range(n))
    dist = (1.0 - corr.fillna(0.0).values).clip(0.0, 2.0)
    np.fill_diagonal(dist, 0.0)
    dist = (dist + dist.T) / 2.0  # enforce symmetry for squareform
    order = leaves_list(linkage(squareform(dist, checks=False), method="average"))
    return [int(i) for i in order]


def correlation_matrix(df: pd.DataFrame) -> Path | None:
    num = df.apply(pd.to_numeric, errors="coerce")
    num = num.loc[:, num.notna().sum() >= 2]
    num = num.loc[:, num.nunique(dropna=True) > 1]
    if num.shape[1] < 2:
        return None
    corr = num.corr(method="spearman")
    # Reorder by similarity so correlated blocks sit together (both the PNG and
    # the interactive HTML use this "clustered" order by default).
    order = _seriate(corr)
    corr = corr.iloc[order, order]
    fig, ax = plt.subplots(figsize=(max(6, 0.4 * len(corr)), max(5, 0.4 * len(corr))))
    im = ax.imshow(corr, cmap="bwr", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr))); ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=90, fontsize=6)
    ax.set_yticklabels(corr.columns, fontsize=6)
    fig.colorbar(im, ax=ax, shrink=0.7, label="Spearman ρ")
    ax.set_title("Корреляционная матрица (порядок по схожести)")
    png = _save(fig, "correlation.png")

    # Data for the interactive HTML heatmap (hover + per-group show/hide +
    # order toggle). The matrix is emitted in clustered order; report.py adds
    # the variable→block grouping and a grouped ordering on top. NaNs → null.
    matrix = [[None if (v is None or np.isnan(v)) else round(float(v), 3)
               for v in row] for row in corr.values.tolist()]
    (ANALYSIS_DIR / "correlation.json").write_text(
        json.dumps({"vars": list(corr.columns), "matrix": matrix},
                   ensure_ascii=False), encoding="utf-8")
    return png


# ---------------------------------------------------------------------------
# 2. Clustering (returns labels attached to df)
# ---------------------------------------------------------------------------

def cluster(df: pd.DataFrame, k: int) -> tuple[pd.DataFrame, list[Path]]:
    cols = [c for c in INDEX_COLS if c in df.columns]
    feats = df[cols].apply(pd.to_numeric, errors="coerce")
    feats = feats.fillna(feats.mean()).fillna(0.0)
    n = len(feats)
    paths: list[Path] = []
    if n < 2:
        df = df.copy(); df["cluster"] = 0
        return df, paths
    k = max(2, min(k, n))

    X = StandardScaler().fit_transform(feats)
    labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)
    df = df.copy(); df["cluster"] = labels

    summary = df.groupby("cluster")[cols].mean().round(3)
    summary.insert(0, "n", df.groupby("cluster").size())
    summary.to_csv(ANALYSIS_DIR / "clusters.csv")
    paths.append(ANALYSIS_DIR / "clusters.csv")

    coords = PCA(n_components=2).fit_transform(X)
    ids = df.get("respondent_id", pd.Series(range(n))).astype(str)
    chs = pd.to_numeric(df.get("CHS"), errors="coerce") if "CHS" in df.columns else None

    # PNG fallback: discrete per-cluster colours + a categorical legend (not a
    # continuous colorbar) and no per-point labels — identity lives in the
    # interactive HTML version (clusters.json → hover tooltips in the report).
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(7, 6))
    for cl in range(k):
        m = labels == cl
        ax.scatter(coords[m, 0], coords[m, 1], color=cmap(cl % 10), s=60,
                   alpha=0.8, edgecolor="white", linewidth=0.5,
                   label=f"кластер {cl} (n={int(m.sum())})")
    ax.set_title(f"Кластеры респондентов (k={k}, PCA-проекция)")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.legend(fontsize=8, framealpha=0.9)
    paths.append(_save(fig, "clusters.png"))

    # Interactive data for the HTML report: one record per respondent.
    points = [
        {"x": round(float(coords[i, 0]), 4), "y": round(float(coords[i, 1]), 4),
         "cluster": int(labels[i]),
         "label": rid.split("_")[1] if rid.count("_") >= 1 else rid,
         "id": rid,
         "chs": (None if chs is None or pd.isna(chs.iloc[i]) else round(float(chs.iloc[i]), 2))}
        for i, rid in enumerate(ids)
    ]
    cluster_json = ANALYSIS_DIR / "clusters_points.json"
    cluster_json.write_text(json.dumps(
        {"k": k, "n_per_cluster": df.groupby("cluster").size().to_dict(), "points": points},
        ensure_ascii=False), encoding="utf-8")
    paths.append(cluster_json)
    return df, paths


def cluster_radar(df: pd.DataFrame) -> Path | None:
    cols = [c for c in SUBINDEX_COLS if c in df.columns]
    if "cluster" not in df.columns or len(cols) < 3:
        return None
    means = df.groupby("cluster")[cols].mean()
    angles = np.linspace(0, 2 * np.pi, len(cols), endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw={"polar": True})
    for cl, row in means.iterrows():
        vals = row.tolist() + row.tolist()[:1]
        ax.plot(angles, vals, label=f"кластер {cl}")
        ax.fill(angles, vals, alpha=0.1)
    ax.set_xticks(angles[:-1]); ax.set_xticklabels(cols)
    ax.set_ylim(0, 1)
    ax.set_title("Профили кластеров по суб-индексам")
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=8)
    return _save(fig, "cluster_radar.png")


# ---------------------------------------------------------------------------
# 3. Index distributions
# ---------------------------------------------------------------------------

def index_distributions(df: pd.DataFrame) -> list[Path]:
    cols = [c for c in INDEX_COLS if c in df.columns]
    data = [pd.to_numeric(df[c], errors="coerce").dropna() for c in cols]
    if not any(len(d) for d in data):
        return []
    paths = []
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.boxplot(data, tick_labels=cols, showmeans=True)
    ax.set_ylim(0, 1); ax.set_ylabel("значение индекса")
    ax.set_title("Распределение составных индексов")
    paths.append(_save(fig, "index_boxplots.png"))

    fig, axes = plt.subplots(1, len(cols), figsize=(3 * len(cols), 3), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, col, d in zip(axes, cols, data):
        ax.hist(d, bins=8, range=(0, 1), color="steelblue", edgecolor="white")
        ax.set_title(col); ax.set_xlim(0, 1)
    fig.suptitle("Гистограммы индексов")
    paths.append(_save(fig, "index_histograms.png"))
    return paths


# ---------------------------------------------------------------------------
# 4. CHS regression
# ---------------------------------------------------------------------------

def chs_regression(df: pd.DataFrame) -> Path | None:
    if "CHS" not in df.columns:
        return None
    preds = [c for c in CHS_PREDICTORS if c in df.columns]
    X = df[preds].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(df["CHS"], errors="coerce")
    keep = X.notna().all(axis=1) & y.notna()
    X, y = X[keep], y[keep]
    X = X.loc[:, X.nunique() > 1]  # drop constant predictors
    if X.shape[1] < 1 or len(X) < X.shape[1] + 2:
        print("  (недостаточно данных для регрессии CHS)")
        return None

    Xs = StandardScaler().fit_transform(X)
    model = LinearRegression().fit(Xs, y)
    coefs = pd.Series(model.coef_, index=X.columns).sort_values()
    r2 = model.score(Xs, y)
    coefs.to_csv(ANALYSIS_DIR / "chs_regression.csv", header=["std_coef"])

    fig, ax = plt.subplots(figsize=(7, max(3, 0.4 * len(coefs))))
    colors = ["firebrick" if v > 0 else "steelblue" for v in coefs]
    ax.barh(coefs.index, coefs.values, color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("стандартизованный коэффициент")
    ax.set_title(f"Предикторы CHS (OLS, R²={r2:.2f}, n={len(X)})")
    return _save(fig, "chs_regression.png")


# ---------------------------------------------------------------------------
# 5. Categorical frequencies + rubric fill-rates
# ---------------------------------------------------------------------------

def categorical_frequencies(df: pd.DataFrame) -> list[Path]:
    paths = []
    for var in CATEGORICAL_VARS:
        if var not in df.columns:
            continue
        vals = df[var].dropna().astype(str)
        vals = vals[vals.str.strip() != ""]
        if vals.empty:
            continue
        counts = vals.value_counts()
        fig, ax = plt.subplots(figsize=(6, max(2.5, 0.4 * len(counts))))
        ax.barh(counts.index[::-1], counts.values[::-1], color="seagreen")
        ax.set_title(f"Частоты: {var}")
        ax.set_xlabel("число респондентов")
        paths.append(_save(fig, f"categorical_{var}.png"))
    return paths


def fill_rates(df: pd.DataFrame) -> Path | None:
    from agentifier import rubric
    names = [v.name for v in rubric.VARIABLES if v.name in df.columns]
    if not names:
        return None
    n = len(df)
    rates = {name: df[name].apply(lambda x: str(x).strip() not in ("", "nan")).sum() / n
             for name in names}
    s = pd.Series(rates).sort_values()
    # Colour by coverage so gaps pop out: red <60%, amber 60–80%, green >80%.
    colors = ["#d62728" if v < 0.6 else "#f59e0b" if v < 0.8 else "#16a34a"
              for v in s.values]
    fig, ax = plt.subplots(figsize=(8, max(6, 0.18 * len(s))))
    ax.barh(s.index, s.values, color=colors)
    ax.axvline(s.mean(), color="#334155", lw=1, ls="--",
               label=f"среднее = {s.mean():.0%}")
    ax.set_xlim(0, 1); ax.set_xlabel("доля интервью с заполненным значением")
    ax.set_title("Заполненность переменных рубрики")
    ax.tick_params(axis="y", labelsize=5)
    ax.legend(loc="lower right", fontsize=8)
    return _save(fig, "fill_rates.png")


# ---------------------------------------------------------------------------
# 6. Word clouds (per block) + TF-IDF per cluster
# ---------------------------------------------------------------------------

_SECTION_BLOCK = {
    "V1": "block1", "V2": "block1", "V3": "block2", "V4": "block2",
    "V5": "block3", "V6": "block3", "V7": "block4", "V8": "block4",
    "V9": "block5", "V10": "block6", "closing": "closing",
}
_TURN_RE = re.compile(r"\*\*Пациент:\*\*\s*(.+)")
_SECTION_RE = re.compile(r"^###\s*\[(.+?)\]")
_RID_RE = re.compile(r"^#\s*Транскрипт интервью — (\S+)")


def _tokenize(text: str) -> str:
    words = re.findall(r"[а-яёa-z]+", text.lower())
    return " ".join(w for w in words if len(w) > 2 and w not in STOPWORDS)


def _parse_transcripts():
    """Return (blocks: block->list[str], per_respondent: rid->full text)."""
    from agentifier.protocol import SECTIONS
    title_to_id = {s.title: s.id for s in SECTIONS}
    blocks: dict[str, list[str]] = defaultdict(list)
    per_respondent: dict[str, list[str]] = defaultdict(list)
    seen_ids: set[str] = set()
    for md in sorted(OUTPUT_DIR.rglob("*_transcript.md")):  # recurse into batch dirs
        text = md.read_text(encoding="utf-8")
        first = text.splitlines()[0] if text else ""
        m = _RID_RE.match(first)
        rid = m.group(1) if m else md.stem
        if rid in seen_ids:  # same transcript copied into two dirs → once
            continue
        seen_ids.add(rid)
        current = "block1"
        for line in text.splitlines():
            if _RID_RE.match(line):
                continue
            m_sec = _SECTION_RE.match(line)
            if m_sec:
                current = _SECTION_BLOCK.get(title_to_id.get(m_sec.group(1), ""), current)
                continue
            m_turn = _TURN_RE.search(line)
            if m_turn:
                blocks[current].append(m_turn.group(1))
                per_respondent[rid].append(m_turn.group(1))
    return blocks, per_respondent


def _cloud(text: str, name: str, max_words: int) -> Path | None:
    if len(text.split()) < 3:
        return None
    wc = WordCloud(width=1100, height=550, background_color="white",
                   font_path=_CYRILLIC_FONT, max_words=max_words).generate(text)
    path = ANALYSIS_DIR / name
    wc.to_file(str(path))
    return path


def wordclouds_by_block() -> list[Path]:
    blocks, _ = _parse_transcripts()
    if not blocks:
        return []
    made, all_text = [], []
    for block, chunks in sorted(blocks.items()):
        text = _tokenize(" ".join(chunks))
        all_text.append(text)
        p = _cloud(text, f"wordcloud_{block}.png", 80)
        if p:
            made.append(p)
    p = _cloud(_tokenize(" ".join(all_text)), "wordcloud_overall.png", 120)
    if p:
        made.append(p)
    return made


def tfidf_clouds_by_cluster(df: pd.DataFrame) -> list[Path]:
    """Per-cluster TF-IDF word clouds — terms specific to each cluster (Step 5.3)."""
    if "cluster" not in df.columns or "respondent_id" not in df.columns:
        return []
    _, per_respondent = _parse_transcripts()
    docs, rids = [], []
    for rid, chunks in per_respondent.items():
        tok = _tokenize(" ".join(chunks))
        if tok:
            docs.append(tok); rids.append(rid)
    if len(docs) < 2:
        return []
    vec = TfidfVectorizer(max_features=300)
    tfidf = vec.fit_transform(docs).toarray()
    terms = vec.get_feature_names_out()
    cluster_of = dict(zip(df["respondent_id"].astype(str), df["cluster"]))

    by_cluster: dict[int, list[int]] = defaultdict(list)
    for i, rid in enumerate(rids):
        if rid in cluster_of:
            by_cluster[int(cluster_of[rid])].append(i)

    made = []
    for cl, idxs in sorted(by_cluster.items()):
        weights = tfidf[idxs].mean(axis=0)
        freqs = {terms[j]: float(weights[j]) for j in np.argsort(weights)[::-1][:60]
                 if weights[j] > 0}
        if len(freqs) < 3:
            continue
        wc = WordCloud(width=1000, height=500, background_color="white",
                       font_path=_CYRILLIC_FONT, max_words=60).generate_from_frequencies(freqs)
        path = ANALYSIS_DIR / f"tfidf_cluster{cl}.png"
        wc.to_file(str(path))
        made.append(path)
    return made


# ---------------------------------------------------------------------------
# 7. Prosody (speech-mode interviews only; mixed datasets are fine — old
#    interviews simply have no *_prosody.json and are skipped here)
# ---------------------------------------------------------------------------

def _load_prosody() -> pd.DataFrame:
    """One row per voiced patient reply across all *_prosody.json (recursive,
    deduped by respondent_id like every other reader)."""
    rows = []
    seen: set[str] = set()
    for pj in sorted(OUTPUT_DIR.rglob("*_prosody.json")):
        data = json.loads(pj.read_text(encoding="utf-8"))
        rid = data.get("respondent_id", pj.stem)
        if rid in seen:
            continue
        seen.add(rid)
        for r in data.get("replies", []):
            ser = r.get("ser") or {}
            rows.append({
                "respondent_id": rid,
                "expose": data.get("expose", "features"),
                "turn": r["turn"],
                "block": r.get("block"),
                "block_title": r.get("block_title"),
                "wer": r.get("wer"),
                "ser_label": ser.get("label"),
                "ser_score": ser.get("score"),
                **{f"dir_{k}": v for k, v in (r["directive"] or {}).items()},
                **r["features"],
            })
    return pd.DataFrame(rows)


def _grouped_box(ax, df, by, value, order, title, ylabel):
    groups = [pd.to_numeric(df.loc[df[by] == g, value], errors="coerce").dropna()
              for g in order]
    present = [(g, d) for g, d in zip(order, groups) if len(d)]
    if not present:
        ax.set_visible(False)
        return
    ax.boxplot([d for _, d in present],
               tick_labels=[f"{g}\n(n={len(d)})" for g, d in present], showmeans=True)
    ax.set_title(title, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=8)


def prosody_validation(pdf: pd.DataFrame) -> Path | None:
    """Directive (ground truth) vs measured acoustics: did the intended
    prosody survive TTS and come back out of the analyzers?"""
    if pdf.empty:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    _grouped_box(axes[0, 0], pdf, "dir_tempo", "articulation_rate_sps",
                 ["медленный", "обычный", "быстрый"],
                 "Темп: заданный → измеренный", "слогов/с")
    _grouped_box(axes[0, 1], pdf, "dir_pauses", "pause_total_s",
                 ["нет", "короткие", "длинные"],
                 "Паузы: заданные → суммарная длительность", "с")
    _grouped_box(axes[1, 0], pdf, "dir_pitch", "f0_mean_hz",
                 ["низкий", "обычный", "высокий"],
                 "Высота: заданная → средний F0", "Гц")
    _grouped_box(axes[1, 1], pdf, "dir_volume", "intensity_mean_db",
                 ["тихо", "обычно", "громко"],
                 "Громкость: заданная → интенсивность", "дБ")
    fig.suptitle("Просодия: директива пациента vs акустическое измерение")
    return _save(fig, "prosody_validation.png")


def prosody_by_emotion(pdf: pd.DataFrame) -> Path | None:
    """Measured prosodic profile of the patient's self-declared emotions."""
    if pdf.empty or "dir_emotion" not in pdf.columns:
        return None
    top = pdf["dir_emotion"].value_counts().head(6).index.tolist()
    if len(top) < 2:
        return None
    metrics = [("articulation_rate_sps", "темп, слогов/с"),
               ("pause_total_s", "паузы, с"),
               ("f0_mean_hz", "F0, Гц"),
               ("intensity_mean_db", "громкость, дБ")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    for ax, (col, label) in zip(axes, metrics):
        _grouped_box(ax, pdf, "dir_emotion", col, top, label, "")
        ax.tick_params(axis="x", labelsize=7, rotation=30)
    fig.suptitle("Акустический профиль заявленных эмоций пациента")
    return _save(fig, "prosody_emotions.png")


def prosody_wer(pdf: pd.DataFrame) -> Path | None:
    """STT word error rate by directive: does hesitant delivery literally
    transmit less information through the acoustic channel?"""
    if "wer" not in pdf.columns or pdf["wer"].dropna().empty:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    _grouped_box(axes[0], pdf, "dir_tempo", "wer",
                 ["медленный", "обычный", "быстрый"], "WER по темпу", "WER")
    _grouped_box(axes[1], pdf, "dir_pauses", "wer",
                 ["нет", "короткие", "длинные"], "WER по паузам", "")
    _grouped_box(axes[2], pdf, "dir_volume", "wer",
                 ["тихо", "обычно", "громко"], "WER по громкости", "")
    fig.suptitle("Ошибка распознавания (Whisper) в зависимости от заданной просодии")
    return _save(fig, "prosody_wer.png")


def prosody_ser_confusion(pdf: pd.DataFrame) -> Path | None:
    """Directive emotion (ground truth) vs SER label (black-box recovery)."""
    if "ser_label" not in pdf.columns or pdf["ser_label"].dropna().empty:
        return None
    sub = pdf.dropna(subset=["ser_label", "dir_emotion"])
    top = sub["dir_emotion"].value_counts().head(8).index.tolist()
    sub = sub[sub["dir_emotion"].isin(top)]
    if sub.empty:
        return None
    ct = pd.crosstab(sub["dir_emotion"], sub["ser_label"])
    fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(ct.columns) + 3), 0.6 * len(ct) + 2))
    im = ax.imshow(ct.values, cmap="Blues")
    ax.set_xticks(range(len(ct.columns)), ct.columns, rotation=30, fontsize=8)
    ax.set_yticks(range(len(ct.index)), ct.index, fontsize=8)
    for i in range(len(ct.index)):
        for j in range(len(ct.columns)):
            ax.text(j, i, ct.values[i, j], ha="center", va="center", fontsize=8,
                    color="white" if ct.values[i, j] > ct.values.max() / 2 else "black")
    ax.set_xlabel("распознано (SER)"); ax.set_ylabel("заявлено пациентом")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle("Эмоция: директива пациента vs SER")
    return _save(fig, "prosody_ser_confusion.png")


# Protocol domains (blocks) in order, with short labels for the x-axis.
_DOMAIN_ORDER = [1, 2, 3, 4, 5, 6, 7]
_DOMAIN_LABELS = {
    1: "Жалоба", 2: "Анамнез", 3: "Симптом.", 4: "Образ жизни",
    5: "Лечение", 6: "Кач-во жизни", 7: "Завершение",
}


def prosody_by_domain(pdf: pd.DataFrame) -> Path | None:
    """How the patient's measured voice characteristics vary ACROSS the
    structured-interview domains (protocol blocks). This is the link the rubric
    asks for: extracted acoustic values, broken down by interview domain — e.g.
    are replies in the «качество жизни» / psychosocial block slower, quieter and
    more hesitant than in the neutral «образ жизни» block?"""
    if pdf.empty or "block" not in pdf.columns or pdf["block"].dropna().empty:
        return None
    present = [b for b in _DOMAIN_ORDER if (pdf["block"] == b).any()]
    if len(present) < 2:
        return None
    labels = [f"{_DOMAIN_LABELS[b]}" for b in present]
    metrics = [("articulation_rate_sps", "темп, слогов/с"),
               ("pause_total_s", "паузы, с (сумма)"),
               ("f0_mean_hz", "высота F0, Гц"),
               ("intensity_mean_db", "громкость, дБ"),
               ("jitter", "джиттер"),
               ("hnr_db", "HNR, дБ")]
    metrics = [(c, l) for c, l in metrics if c in pdf.columns]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (col, label) in zip(axes.flat, metrics):
        _grouped_box(ax, pdf, "block", col, present, label, "")
        ax.set_xticklabels(labels, rotation=25, fontsize=7, ha="right")
    for ax in axes.flat[len(metrics):]:
        ax.set_visible(False)
    fig.suptitle("Просодические характеристики по доменам структурированного интервью")
    return _save(fig, "prosody_by_domain.png")


def prosody_vs_indices(pdf: pd.DataFrame, df: pd.DataFrame) -> Path | None:
    """Relate per-interview prosody to the SCORING system: correlate each
    interview's mean acoustic features against its composite indices
    (CHS/PBI/PSRI/BRI/TEI) and a few high-signal coded variables. A heatmap of
    Spearman ρ — the explicit «как извлечённые характеристики соотносятся с
    системой оценки» deliverable."""
    if pdf.empty or "block" not in pdf.columns:
        return None
    feats = [("articulation_rate_sps", "темп"), ("pause_total_s", "паузы"),
             ("pause_count", "кол-во пауз"), ("f0_mean_hz", "F0"),
             ("f0_sd_hz", "вариация F0"), ("intensity_mean_db", "громкость"),
             ("jitter", "джиттер"), ("shimmer_db", "шиммер"), ("hnr_db", "HNR")]
    feats = [(c, l) for c, l in feats if c in pdf.columns]
    per_int = pdf.groupby("respondent_id")[[c for c, _ in feats]].mean()

    score_cols = [c for c in (INDEX_COLS + ["symptom_intensity",
                  "psychological_distress", "stress_level", "daily_impact"])
                  if c in df.columns]
    scores = df.set_index("respondent_id")[score_cols].apply(pd.to_numeric, errors="coerce")
    joined = per_int.join(scores, how="inner").dropna(how="all")
    if len(joined) < 4 or not score_cols:
        return None

    # ρ matrix: rows = acoustic features, cols = scoring variables
    corr = pd.DataFrame(index=[c for c, _ in feats], columns=score_cols, dtype=float)
    for f, _ in feats:
        for s in score_cols:
            pair = joined[[f, s]].dropna()
            corr.loc[f, s] = pair[f].corr(pair[s], method="spearman") if len(pair) >= 4 else np.nan

    fig, ax = plt.subplots(figsize=(max(7, 1.0 * len(score_cols) + 3), 0.6 * len(feats) + 2))
    im = ax.imshow(corr.values.astype(float), cmap="bwr", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(score_cols)), score_cols, rotation=40, fontsize=8, ha="right")
    ax.set_yticks(range(len(feats)), [l for _, l in feats], fontsize=9)
    for i in range(len(feats)):
        for j in range(len(score_cols)):
            v = corr.values[i, j]
            if pd.notna(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(v) > 0.55 else "black")
    fig.colorbar(im, ax=ax, shrink=0.7, label="Spearman ρ")
    ax.set_title(f"Просодия ↔ система оценки (n={len(joined)} интервью)")
    return _save(fig, "prosody_vs_indices.png")


def prosody_domain_summary(pdf: pd.DataFrame) -> Path | None:
    """Per-domain acoustic means → prosody_by_domain.csv (feeds the report's
    domain crosswalk and is human-readable for the demo)."""
    if pdf.empty or "block" not in pdf.columns or pdf["block"].dropna().empty:
        return None
    cols = [c for c in ("articulation_rate_sps", "pause_total_s", "pause_count",
            "f0_mean_hz", "intensity_mean_db", "jitter", "hnr_db")
            if c in pdf.columns]
    agg = pdf.dropna(subset=["block"]).groupby("block").agg(
        domain=("block_title", "first"), n_replies=("turn", "count"),
        **{f"mean_{c}": (c, "mean") for c in cols},
    ).round(3)
    path = ANALYSIS_DIR / "prosody_by_domain.csv"
    agg.to_csv(path)
    return path


def prosody_summary(pdf: pd.DataFrame) -> Path | None:
    """Per-interview prosody means + expose mode → prosody_summary.csv
    (joinable to dataset.csv by respondent_id for mixed-dataset analysis)."""
    if pdf.empty:
        return None
    num_cols = ["articulation_rate_sps", "pause_count", "pause_total_s",
                "f0_mean_hz", "f0_sd_hz", "intensity_mean_db", "jitter",
                "wer", "voiced_ratio", "talk_mean_s", "spectral_centroid_hz",
                "f1_mean_hz", "f2_mean_hz"]
    num_cols = [c for c in num_cols if c in pdf.columns]
    agg = pdf.groupby("respondent_id").agg(
        expose=("expose", "first"), n_replies=("turn", "count"),
        **{f"mean_{c}": (c, "mean") for c in num_cols},
    ).round(3)
    path = ANALYSIS_DIR / "prosody_summary.csv"
    agg.to_csv(path)
    return path


def prosody_charts(df: pd.DataFrame) -> list[Path]:
    pdf = _load_prosody()
    if pdf.empty:
        print("  (озвученных интервью нет — просодия пропущена)")
        return []
    n_int = pdf["respondent_id"].nunique()
    tagged = int(pdf["block"].notna().sum()) if "block" in pdf.columns else 0
    print(f"  озвученных интервью: {n_int} ({len(pdf)} реплик, размечено по доменам: {tagged})")
    return [p for p in (prosody_validation(pdf), prosody_by_emotion(pdf),
                        prosody_by_domain(pdf), prosody_vs_indices(pdf, df),
                        prosody_wer(pdf), prosody_ser_confusion(pdf),
                        prosody_domain_summary(pdf), prosody_summary(pdf)) if p]


# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Анализ датасета интервью")
    parser.add_argument("-k", "--clusters", type=int, default=4, help="число кластеров (по умолчанию 4)")
    a = parser.parse_args()

    df = _ensure_dataset()
    print(f"Загружено интервью: {len(df)}")
    made: list[Path] = []

    def step(label, result):
        items = result if isinstance(result, list) else ([result] if result else [])
        print(f"  {label}: {len(items)} файл(ов)")
        made.extend(items)

    print("\nСтрою графики…")
    step("корреляции", correlation_matrix(df))
    df, cluster_paths = cluster(df, a.clusters)
    step("кластеры", cluster_paths)
    step("радар кластеров", cluster_radar(df))
    step("распределения индексов", index_distributions(df))
    step("регрессия CHS", chs_regression(df))
    step("категориальные частоты", categorical_frequencies(df))
    step("заполненность рубрики", fill_rates(df))
    step("облака слов по блокам", wordclouds_by_block())
    step("TF-IDF облака по кластерам", tfidf_clouds_by_cluster(df))
    step("просодия (озвученные интервью)", prosody_charts(df))

    print(f"\nГотово: {len(made)} файл(ов) в {ANALYSIS_DIR}")


if __name__ == "__main__":
    main()
