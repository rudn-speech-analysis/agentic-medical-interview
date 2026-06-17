from dataclasses import dataclass, field


@dataclass
class GlobalState:
    """Mutable state shared across all interview tools.

    Tracks where we are in the protocol, what the patient has said,
    which probes were used, interviewer observations, the encoded rubric
    values, and the full running transcript.
    """

    # --- Patient identity ---
    patient_name: str = ""

    # --- Protocol progress ---
    interview_started: bool = False
    consent_given: bool = False
    consent_recorded: bool = False  # whether record_consent has fired at all
    finished: bool = False          # set by end_interview / consent refusal
    interrupted: bool = False       # runtime-only: True if Ctrl+C ended the run
                                    # (a pause to resume — not a natural finish)
    section_index: int = 0  # cursor into SECTIONS; 0 means "nothing revealed yet"
    current_question_id: str = ""  # e.g. "intro", "V1", "V2", …, "V10", "closing"

    # --- Response storage ---
    # question_id → list of answer segments (grows as probing elicits more detail)
    answers: dict = field(default_factory=dict)

    # --- Probe tracking (feeds n_probes_used in the rubric) ---
    probes_used: list = field(default_factory=list)
    # Each entry: {"question_id": str, "probe_text": str}

    # --- Refusals ---
    refusals: list = field(default_factory=list)  # list of question_id

    # --- Interviewer notes (free-form, feed the «Общие наблюдения» section) ---
    observations: list = field(default_factory=list)

    # --- Encoded rubric variables (name → coerced value) ---
    rubric: dict = field(default_factory=dict)

    # --- Full transcript: list of {"speaker": str, "text": str, "section": str} ---
    transcript: list = field(default_factory=list)

    # --- Metadata ---
    interview_start_time: str = ""  # ISO timestamp set at consent

    def log(self, speaker: str, text: str) -> None:
        self.transcript.append(
            {
                "speaker": speaker,
                "text": text,
                "section": self.current_question_id,
            }
        )
