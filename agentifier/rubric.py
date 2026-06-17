"""Rubric schema and composite-index computation.

This is the machine-readable form of `3_rubric.md` (ЧАСТЬ III).  Every
coded variable the interviewer is expected to extract is declared here with
its type, allowed values and the protocol block it belongs to.  The
interviewer fills these in through the rubric tools; at the end of the
interview the encoded values are dumped to a `.json`/`.csv` and the
composite indices (CHS, PBI, PSRI, BRI, TEI) are computed.

Variable `block` matches `ProtocolSection.block_num`:
    1..6 = question blocks, 7 = closing.  This lets the interviewer ask for
    "everything still pending in the block I just finished".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Variable schema
# ---------------------------------------------------------------------------

VAR_BIN = "binary"          # 0 / 1
VAR_INT = "integer"         # whole number >= 0
VAR_NUM = "numeric"         # real number, possibly bounded
VAR_ORD = "ordinal"         # bounded integer scale
VAR_CAT = "categorical"     # one of `categories`
VAR_MULTI = "categorical_multi"  # subset of `categories`


@dataclass(frozen=True)
class RubricVar:
    name: str
    block: int
    vtype: str
    description: str
    categories: tuple[str, ...] = ()
    minimum: Optional[float] = None
    maximum: Optional[float] = None

    def validate(self, value: Any) -> tuple[bool, str, Any]:
        """Return (ok, message, coerced_value)."""
        if self.vtype == VAR_BIN:
            if value in (0, 1, True, False, "0", "1"):
                return True, "", int(value in (1, True, "1"))
            return False, "ожидается 0 или 1", value
        if self.vtype in (VAR_INT, VAR_ORD, VAR_NUM):
            try:
                num = float(value)
            except (TypeError, ValueError):
                return False, "ожидается число", value
            if self.vtype in (VAR_INT, VAR_ORD):
                if num != int(num):
                    return False, "ожидается целое число", value
                num = int(num)
            if self.minimum is not None and num < self.minimum:
                return False, f"значение < допустимого минимума {self.minimum}", value
            if self.maximum is not None and num > self.maximum:
                return False, f"значение > допустимого максимума {self.maximum}", value
            return True, "", num
        if self.vtype == VAR_CAT:
            if value in self.categories:
                return True, "", value
            return False, f"ожидается одно из: {', '.join(self.categories)}", value
        if self.vtype == VAR_MULTI:
            vals = value if isinstance(value, list) else [value]
            bad = [v for v in vals if v not in self.categories]
            if bad:
                return False, f"недопустимо: {bad}. Допустимо: {', '.join(self.categories)}", value
            return True, "", vals
        return False, f"неизвестный тип переменной {self.vtype}", value

    def spec(self) -> str:
        """Human-readable allowed-values spec for the model."""
        if self.vtype == VAR_BIN:
            return "бинарная 0/1"
        if self.vtype == VAR_INT:
            lo = "" if self.minimum is None else f" ≥ {int(self.minimum)}"
            return f"целое{lo}"
        if self.vtype == VAR_NUM:
            return f"число {self.minimum}–{self.maximum}"
        if self.vtype == VAR_ORD:
            return f"порядковая {int(self.minimum)}–{int(self.maximum)}"
        if self.vtype in (VAR_CAT, VAR_MULTI):
            multi = " (можно несколько)" if self.vtype == VAR_MULTI else ""
            return f"категория{multi}: {', '.join(self.categories)}"
        return self.vtype


# ---------------------------------------------------------------------------
# The full variable list (Step 2 of the rubric)
# ---------------------------------------------------------------------------

_C_SYSTEM = ("CV", "RESP", "GI", "MSK", "NEURO", "PSY", "SKIN", "OTHER", "MULTI")

VARIABLES: tuple[RubricVar, ...] = (
    # ---- Block 1: основная жалоба (V1–V2) ----
    RubricVar("complaint_present", 1, VAR_BIN, "Есть ли хоть один симптом"),
    RubricVar("complaint_count", 1, VAR_INT, "Число отдельных симптомов (В1+В2)", minimum=0),
    RubricVar("system_affected_primary", 1, VAR_CAT, "Главная затронутая система", _C_SYSTEM),
    RubricVar("system_affected_secondary", 1, VAR_CAT, "Вторая система или NONE", _C_SYSTEM + ("NONE",)),
    RubricVar("complaint_duration", 1, VAR_ORD, "1=<1нед 2=1–4нед 3=1–3мес 4=3–12мес 5=>1года", minimum=1, maximum=5),
    RubricVar("symptom_onset_type", 1, VAR_BIN, "0=постепенное 1=внезапное"),
    RubricVar("symptom_character", 1, VAR_CAT, "Характер симптома",
              ("PAIN", "FATIGUE", "RESPIRATORY", "DIGESTIVE", "NEUROLOGICAL", "SKIN", "EMOTIONAL", "OTHER")),
    RubricVar("body_location", 1, VAR_CAT, "Локализация",
              ("HEAD", "CHEST", "ABDOMEN", "BACK", "LIMBS", "GENERALIZED", "NONE")),
    RubricVar("complaint_trend", 1, VAR_ORD, "-1=ухудшение 0=стабильно 1=улучшение", minimum=-1, maximum=1),
    RubricVar("daily_impact", 1, VAR_ORD, "0=нет 1=незначит 2=умеренно 3=существенно", minimum=0, maximum=3),
    RubricVar("complaints_linked", 1, VAR_BIN, "Респондент сам связал жалобы В1 и В2"),

    # ---- Block 2: анамнез (V3–V4) ----
    RubricVar("chronic_disease", 2, VAR_BIN, "Есть хроническое заболевание"),
    RubricVar("n_chronic_conditions", 2, VAR_INT, "Число хронических заболеваний", minimum=0),
    RubricVar("chronic_disease_duration", 2, VAR_ORD, "1=<1г 2=1–5л 3=>5л", minimum=1, maximum=3),
    RubricVar("healthcare_visits_12m", 2, VAR_ORD, "0=ни разу 1=1–2 2=3–5 3=6+", minimum=0, maximum=3),
    RubricVar("specialist_care", 2, VAR_BIN, "Наблюдается у специалиста"),
    RubricVar("hospitalized_12m", 2, VAR_BIN, "Госпитализация за 12 мес"),
    RubricVar("surgery_history", 2, VAR_BIN, "Были операции"),
    RubricVar("trauma_history", 2, VAR_BIN, "Были травмы"),
    RubricVar("recovery_complete", 2, VAR_BIN, "0=неполное 1=полное восстановление"),
    RubricVar("family_history", 2, VAR_BIN, "Наследственные заболевания"),
    RubricVar("family_history_type", 2, VAR_CAT, "Тип наследственности",
              ("CV", "CANCER", "METABOLIC", "PSYCH", "OTHER", "NONE")),
    RubricVar("self_rated_health", 2, VAR_ORD, "1=очень плохое … 5=отличное", minimum=1, maximum=5),
    RubricVar("disease_self_management", 2, VAR_BIN, "Самостоятельный контроль болезни"),

    # ---- Block 3: симптоматика и динамика (V5–V6) ----
    RubricVar("symptom_frequency", 3, VAR_ORD, "1=редко 2=еженедельно 3=ежедневно 4=постоянно", minimum=1, maximum=4),
    RubricVar("episode_duration", 3, VAR_ORD, "1=сек–мин 2=часы 3=дни 4=постоянно", minimum=1, maximum=4),
    RubricVar("symptom_intensity", 3, VAR_NUM, "Интенсивность 0–10", minimum=0, maximum=10),
    RubricVar("symptom_pattern", 3, VAR_CAT, "Паттерн появления",
              ("NOCTURNAL", "EXERTIONAL", "POSTPRANDIAL", "POSITIONAL", "STRESS-LINKED", "RANDOM")),
    RubricVar("trigger_identified", 3, VAR_BIN, "Есть провоцирующий фактор"),
    RubricVar("trigger_type", 3, VAR_CAT, "Тип триггера",
              ("PHYSICAL", "EMOTIONAL", "DIETARY", "ENVIRONMENTAL", "UNKNOWN")),
    RubricVar("relieving_factor", 3, VAR_BIN, "Есть облегчающий фактор"),
    RubricVar("relieving_factor_type", 3, VAR_CAT, "Тип облегчающего фактора",
              ("MEDICATION", "REST", "MOVEMENT", "FOOD", "POSTURE", "OTHER", "NONE")),
    RubricVar("symptom_free_periods", 3, VAR_BIN, "Были периоды без симптомов"),
    RubricVar("illness_attribution", 3, VAR_CAT, "Чему приписывает болезнь",
              ("LIFESTYLE", "GENETIC", "ENVIRONMENTAL", "STRESS", "UNKNOWN")),
    RubricVar("change_event_linked", 3, VAR_BIN, "Связывает ухудшение с жизненным событием"),

    # ---- Block 4: образ жизни (V7–V8) ----
    RubricVar("exercise_regular", 4, VAR_BIN, "Физактивность ≥2/нед"),
    RubricVar("exercise_type", 4, VAR_CAT, "Вид активности",
              ("AEROBIC", "STRENGTH", "FLEXIBILITY", "MIXED", "NONE")),
    RubricVar("diet_quality", 4, VAR_ORD, "1=плохое 2=умеренное 3=хорошее", minimum=1, maximum=3),
    RubricVar("meal_frequency", 4, VAR_INT, "Приёмов пищи в день 1–6", minimum=1, maximum=6),
    RubricVar("diet_restriction_present", 4, VAR_BIN, "Намеренные ограничения в еде"),
    RubricVar("sleep_hours", 4, VAR_NUM, "Часов сна 4–12", minimum=4, maximum=12),
    RubricVar("sleep_quality", 4, VAR_ORD, "1=очень плохое 2=нарушено 3=нормальное", minimum=1, maximum=3),
    RubricVar("sleep_problem_type", 4, VAR_CAT, "Тип нарушения сна",
              ("ONSET", "MAINTENANCE", "EARLY_WAKING", "UNREFRESHED", "NONE")),
    RubricVar("stress_level", 4, VAR_ORD, "1=минимальный … 5=очень высокий", minimum=1, maximum=5),
    RubricVar("stress_source", 4, VAR_CAT, "Источник стресса",
              ("WORK", "FAMILY", "FINANCIAL", "HEALTH", "MULTIPLE", "NONE")),
    RubricVar("smoking", 4, VAR_BIN, "Курит"),
    RubricVar("alcohol", 4, VAR_BIN, "Употребляет алкоголь"),
    RubricVar("recent_life_event", 4, VAR_BIN, "Значимое жизненное событие"),
    RubricVar("life_event_type", 4, VAR_CAT, "Тип события",
              ("BEREAVEMENT", "JOB", "RELOCATION", "RELATIONSHIP", "FINANCIAL", "HEALTH_RELATED", "OTHER")),
    RubricVar("coping_strategy_mentioned", 4, VAR_BIN, "Упомянул способ справляться"),
    RubricVar("locus_of_control", 4, VAR_BIN, "0=внешний 1=внутренний"),

    # ---- Block 5: лечение (V9) ----
    RubricVar("on_medication", 5, VAR_BIN, "Принимает лекарства"),
    RubricVar("n_medications", 5, VAR_INT, "Число препаратов", minimum=0),
    RubricVar("medication_class", 5, VAR_MULTI, "Классы препаратов",
              ("CV", "PAIN", "PSYCH", "METABOLIC", "RESPIRATORY", "GI", "OTHER")),
    RubricVar("rx_source", 5, VAR_CAT, "Кто назначил", ("GP", "SPECIALIST", "SELF")),
    RubricVar("time_on_medication", 5, VAR_ORD, "1=<1мес 2=1–6мес 3=6–12мес 4=>1года", minimum=1, maximum=4),
    RubricVar("treatment_effectiveness", 5, VAR_ORD, "1=не помогает … 5=очень эффективно", minimum=1, maximum=5),
    RubricVar("side_effects", 5, VAR_BIN, "Есть побочные эффекты"),
    RubricVar("side_effect_type", 5, VAR_CAT, "Тип побочки",
              ("GI", "NEUROLOGICAL", "ALLERGIC", "FATIGUE", "OTHER", "NONE")),
    RubricVar("self_medication", 5, VAR_BIN, "Самолечение (БАД/травы/ОТС)"),
    RubricVar("known_allergy", 5, VAR_BIN, "Известная аллергия"),
    RubricVar("discontinued_rx", 5, VAR_BIN, "Прерывал назначенный курс"),
    RubricVar("discontinuation_reason", 5, VAR_CAT, "Причина прекращения",
              ("SIDE_EFFECTS", "FELT_BETTER", "COST", "FORGOT", "DISTRUST", "OTHER")),
    RubricVar("health_professional_trust", 5, VAR_ORD, "1=низкое … 3=высокое", minimum=1, maximum=3),

    # ---- Block 6: качество жизни (V10) ----
    RubricVar("functional_limitation", 6, VAR_BIN, "Утрата привычной активности"),
    RubricVar("limitation_type", 6, VAR_CAT, "Область ограничения",
              ("WORK", "SOCIAL", "PHYSICAL", "SELF_CARE", "MULTIPLE", "NONE")),
    RubricVar("social_support", 6, VAR_BIN, "Есть поддержка"),
    RubricVar("social_support_source", 6, VAR_CAT, "Источник поддержки",
              ("FAMILY", "FRIENDS", "PROFESSIONAL", "NONE")),
    RubricVar("social_isolation", 6, VAR_BIN, "Одиночество / изоляция"),
    RubricVar("caregiver_role", 6, VAR_BIN, "Ухаживает за кем-то"),
    RubricVar("work_impact", 6, VAR_BIN, "Влияние на работу/учёбу"),
    RubricVar("financial_health_impact", 6, VAR_BIN, "Финансовый барьер к лечению"),
    RubricVar("qol_self_rated", 6, VAR_ORD, "1=очень низкое … 5=высокое", minimum=1, maximum=5),
    RubricVar("psychological_distress", 6, VAR_BIN, "Тревога/подавленность/беспомощность"),
    RubricVar("psychological_distress_type", 6, VAR_CAT, "Тип дистресса",
              ("ANXIETY", "DEPRESSION", "HELPLESSNESS", "MULTIPLE", "NONE")),

    # ---- Closing ----
    RubricVar("visit_expectation", 7, VAR_CAT, "Ожидание от визита",
              ("CURE", "DIAGNOSIS", "INFORMATION", "EMOTIONAL_SUPPORT", "REFERRAL", "NONE")),
    RubricVar("help_seeking_pathway", 7, VAR_CAT, "Первый источник помощи",
              ("SELF", "FAMILY", "INTERNET", "PHARMACIST", "GP", "SPECIALIST")),
    RubricVar("unasked_topic_volunteered", 7, VAR_BIN, "Добавил существенную информацию в финале"),
)

BY_NAME: dict[str, RubricVar] = {v.name: v for v in VARIABLES}

# Variables obtainable ONLY by asking the rubric's mandatory ✚ probes.
# name -> the verbatim probe that must be asked.
REQUIRED_PROBE_VARS: dict[str, str] = {
    "symptom_character": "Как бы вы описали сам характер симптома — это боль, усталость, затруднённое дыхание или что-то другое?",
    "coping_strategy_mentioned": "Есть ли у вас какие-то способы справляться с этим — что помогает вам в трудные периоды?",
    "medication_class": "К какой группе относится этот препарат — от давления, от боли, от нервов?",
    "help_seeking_pathway": "К кому или чему вы обратились первым, когда заметили эти симптомы?",
}


def variables_for_block(block: int) -> list[RubricVar]:
    return [v for v in VARIABLES if v.block == block]


def missing_required_probes(values: dict[str, Any]) -> list[str]:
    """Names of mandatory-probe variables not yet encoded."""
    return [name for name in REQUIRED_PROBE_VARS if name not in values]


# ---------------------------------------------------------------------------
# Composite indices (Step 4 of the rubric)
# ---------------------------------------------------------------------------

def _g(values: dict[str, Any], name: str, default: float = 0.0) -> float:
    """Fetch a numeric coded value, tolerating missing entries."""
    v = values.get(name)
    if v is None:
        return default
    if isinstance(v, bool):
        return float(v)
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _sleep_deviation(values: dict[str, Any]) -> float:
    """0 at 7–8h, growing toward 1 as sleep deviates.  See rubric note on BRI."""
    if "sleep_hours" not in values:
        return 0.0
    h = _g(values, "sleep_hours", 7.5)
    if 7.0 <= h <= 8.0:
        return 0.0
    dev = (7.0 - h) if h < 7.0 else (h - 8.0)
    return min(abs(dev) / 3.5, 1.0)


def compute_indices(values: dict[str, Any]) -> dict[str, float]:
    """Compute CHS and the four sub-indices.  Missing vars are treated as 0
    (the neutral / low-burden end), so partial interviews still yield numbers."""
    chs = (
        0.20 * (_g(values, "symptom_intensity") / 10)
        + 0.10 * (_g(values, "complaint_duration") / 5)
        + 0.15 * min(_g(values, "n_chronic_conditions") / 5, 1.0)
        + 0.15 * (_g(values, "daily_impact") / 3)
        + 0.15 * (1 - _g(values, "qol_self_rated", 5) / 5)
        + 0.10 * _g(values, "psychological_distress")
        + 0.05 * (1 - _g(values, "exercise_regular"))
        + 0.05 * _g(values, "smoking")
        + 0.05 * (_g(values, "stress_level") / 5)
    )
    pbi = (
        0.30 * (_g(values, "symptom_intensity") / 10)
        + 0.25 * min(_g(values, "n_chronic_conditions") / 5, 1.0)
        + 0.20 * (_g(values, "complaint_duration") / 5)
        + 0.15 * _g(values, "hospitalized_12m")
        + 0.10 * (_g(values, "symptom_frequency") / 4)
    )
    psri = (
        0.30 * _g(values, "psychological_distress")
        + 0.25 * (_g(values, "stress_level") / 5)
        + 0.20 * (1 - _g(values, "social_support"))
        + 0.15 * _g(values, "recent_life_event")
        + 0.10 * _g(values, "social_isolation")
    )
    bri = (
        0.25 * _g(values, "smoking")
        + 0.20 * _g(values, "alcohol")
        + 0.20 * (1 - _g(values, "exercise_regular"))
        + 0.20 * _sleep_deviation(values)
        + 0.15 * (1 - _g(values, "diet_quality") / 3)
    )
    tei = (
        0.25 * _g(values, "on_medication")
        + 0.20 * (1 - _g(values, "discontinued_rx"))
        + 0.20 * _g(values, "disease_self_management")
        + 0.20 * (_g(values, "healthcare_visits_12m") / 3)
        + 0.15 * (_g(values, "health_professional_trust") / 3)
    )
    return {
        "CHS": round(chs, 3),
        "PBI": round(pbi, 3),
        "PSRI": round(psri, 3),
        "BRI": round(bri, 3),
        "TEI": round(tei, 3),
    }


def chs_band(chs: float) -> str:
    if chs <= 0.25:
        return "низкая нагрузка"
    if chs <= 0.50:
        return "умеренная нагрузка"
    if chs <= 0.75:
        return "высокая нагрузка"
    return "критическая нагрузка"
