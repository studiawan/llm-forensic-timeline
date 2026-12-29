"""Tests against the real ModernBERT model and the real OpenAI API.

They are slow and the API test costs money, so a plain ``pytest`` leaves them
out. Run them with ``pytest -m integration``. A test is skipped when its model
package, API key, or timeline is not available.
"""

import json
from pathlib import Path

import pytest

from llm_forensic_timeline.metrics import BertScoreMetric
from llm_forensic_timeline.runner import build_client, load_prompt, run_timeline

ROOT = Path(__file__).resolve().parent.parent
TASK = "event-summarization"

pytestmark = pytest.mark.integration


def test_bertscore_ranks_texts_by_their_meaning():
    pytest.importorskip("modern_bert_score")
    metric = BertScoreMetric()
    reference = ["The computer was shut down by the user."]

    def score(text):
        return metric.compute([text], reference)["bertscore_f1"]

    same = score(reference[0])
    paraphrase = score("The user turned the machine off.")
    unrelated = score("Bananas are rich in potassium.")

    assert same == pytest.approx(1.0, abs=0.01)
    assert same > paraphrase > unrelated


def test_run_timeline_gets_an_answer_from_the_openai_api(tmp_path):
    pytest.importorskip("openai")
    env_path = ROOT / "src" / ".env"
    csv_path = ROOT / "dataset" / TASK / "14-shutdown.csv"
    for path in (env_path, csv_path):
        if not path.exists():
            pytest.skip(f"{path.relative_to(ROOT)} is not available")
    prompt = load_prompt(str(ROOT / "prompt" / TASK / "no-knowledge-single-event.json"))

    run_timeline(
        build_client(str(env_path)),
        prompt,
        str(csv_path),
        prompt["goals"][csv_path.name],
        str(tmp_path),
    )

    # The answer changes from run to run, so only its presence is checked.
    assert json.loads((tmp_path / "14-shutdown.json").read_text(encoding="utf-8"))
