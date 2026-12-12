"""Live tests against a local Ollama server (pytest -m live). Skipped when the server is unreachable."""
import base64
import json
import subprocess
import urllib.request
from pathlib import Path

import pytest

from ewaste_rag import config, generate
from ewaste_rag.mapping import map_label
from ewaste_rag.ollama_client import OllamaClient

pytestmark = pytest.mark.live
EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "request_phone.json"


@pytest.fixture(scope="module")
def client():
    try:
        urllib.request.urlopen(config.OLLAMA_URL + "/api/version", timeout=3).read()
    except OSError:
        pytest.skip("Ollama is not running")
    yield OllamaClient()
    subprocess.run(["ollama", "stop", config.VLM_MODEL], check=False, capture_output=True)  # free memory


@pytest.fixture(scope="module")
def images():
    request = json.loads(EXAMPLE.read_text())
    return [base64.b64decode(request["image"]["full"]), base64.b64decode(request["image"]["annotated"])]


def test_live_label_mapping_returns_an_allowed_id(client, images):
    result = map_label("obj-1", "handheld gadget", None, {}, config.DEFAULT_DESCRIPTIONS, client, images)
    assert result.model_unavailable is False
    assert result.method in ("vlm", "unmapped")
    assert result.category in config.CATEGORY_IDS


def test_live_label_mapping_maps_a_clear_label_correctly(client, images):
    """"unmapped" is allowed above, so this checks the model really maps: a clear phone label, no synonyms."""
    result = map_label("obj-1", "cellular handset", None, {}, config.DEFAULT_DESCRIPTIONS, client, images)
    assert result.model_unavailable is False
    assert (result.method, result.category) == ("vlm", "phone_tablet")


def test_live_explanation_matches_its_schema(client, images):
    passages = [{"id": "passage.test", "text": "Fixture text: stop using a swollen battery and call the household "
                                               "hazardous waste program."}]
    # explain() sends the production prompt and returns None unless the reply passes every check.
    sentences = generate.explain(client, images, "obj-1", "phone_tablet", "apple", "recycle", passages)
    assert sentences is not None
    assert all(s["passage_ids"] == ["passage.test"] for s in sentences)


def test_live_example_request_gets_an_explanation_that_passes_the_checks(client, tmp_path):
    """End to end with the real images and the real seed data: the explanation must survive check_explanation."""
    from datetime import date
    from ewaste_rag import store
    from ewaste_rag.api import Deps, assess
    db = tmp_path / "live.db"
    store.build(Path(__file__).resolve().parent.parent / "data", db, date.today())
    out = assess(json.loads(EXAMPLE.read_text()), Deps(model=client, db_path=db, today=date.today()))
    result = out["results"][0]
    assert result["status"] == "guidance"
    assert result["explanation"], "the explanation was dropped by check_explanation"
    assert all(len(s["text"]) <= config.MAX_SENTENCE_CHARS for s in result["explanation"])
