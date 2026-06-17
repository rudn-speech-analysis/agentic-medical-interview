#!/bin/bash
# Launcher for the AI ↔ AI medical interview.
#
#   ./interview.sh                  random persona, AI patient
#   ./interview.sh -p 1             pick persona by number/id/name (see -l)
#   ./interview.sh -p nina -d       named persona, debug view (thoughts+tools)
#   ./interview.sh -l               list personas and exit
#   ./interview.sh -m               you play the patient
#   ./interview.sh aggregate        merge all output/*_rubric.csv into a dataset
#   ./interview.sh evaluate [json]  score an interview (newest, or a given file)
#   ./interview.sh analyze [-k N]   Part-III analysis (correlations/clusters/wordclouds)
#   ./interview.sh batch -n N       mass-generate N interviews headlessly
#   ./interview.sh report           build HTML reports (per-interview + aggregate)
#   ./interview.sh --speech [...]   voice the patient (Silero TTS) and feed the
#                                   interviewer prosodic measurements; also
#                                   works for batch: ./interview.sh batch --speech
#
# Any flags are passed straight through to the Python entrypoint.

set -euo pipefail
cd "$(dirname "$0")"

# Speech mode needs the heavy deps (torch/Silero/parselmouth) that live in
# .venv, so --speech routes the run through the venv interpreter.
PY=python3
if [[ " $* " == *" --speech "* ]]; then
    if [[ ! -x .venv/bin/python ]]; then
        echo "Режим --speech требует venv с зависимостями. Создайте его:" >&2
        echo "  python3 -m venv .venv" >&2
        echo "  .venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch torchaudio" >&2
        echo "  .venv/bin/pip install -r requirements-speech.txt -r requirements.txt" >&2
        exit 1
    fi
    PY=.venv/bin/python
fi

case "${1:-}" in
    aggregate) shift; exec python3 -m agentifier.aggregate "$@" ;;
    evaluate)  shift; exec python3 -m agentifier.evaluate "$@" ;;
    batch)     shift; exec $PY -m agentifier.batch "$@" ;;
    report)    shift; exec python3 -m agentifier.report "$@" ;;
    analyze)
        shift
        if [[ ! -x .venv/bin/python ]]; then
            echo "Анализ требует venv с зависимостями. Создайте его:" >&2
            echo "  python3 -m venv .venv && .venv/bin/pip install -r requirements-analysis.txt" >&2
            exit 1
        fi
        exec .venv/bin/python -m agentifier.analyze "$@"
        ;;
    *)         exec $PY -m agentifier.main "$@" ;;
esac
