import os

os.environ["SKIP_DB"] = "1"

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


client = TestClient(app)


def test_approaches_lists_only_the_resolution_assistant():
    response = client.get("/approaches")
    assert response.status_code == 200
    body = response.json()
    assert body["default"] == "llm"
    assert [item["id"] for item in body["approaches"]] == ["llm"]
    item = body["approaches"][0]
    assert item["implemented"] is True
    assert item["label"] == "Resolution assistant"
    assert item["default_min_score"] == 0.7


def test_scenarios_include_expected_and_fragile_groups():
    response = client.get("/scenarios")
    assert response.status_code == 200
    groups = {item["group"] for item in response.json()["scenarios"]}
    assert groups == {"expected", "fragile"}


def test_search_without_a_database_is_unavailable():
    response = client.post("/search", json={"subject": "login", "approach": "tfidf"})
    assert response.status_code == 503


def test_llm_without_a_database_is_unavailable():
    response = client.post(
        "/search",
        json={"subject": "Snowflake export failed", "approach": "llm"},
    )
    assert response.status_code == 503


def test_cross_encoder_without_a_database_is_unavailable():
    response = client.post(
        "/search",
        json={"subject": "Snowflake export failed", "approach": "cross_encoder"},
    )
    assert response.status_code == 503


def test_hybrid_without_a_database_is_unavailable():
    response = client.post(
        "/search",
        json={"subject": "Snowflake export failed", "approach": "hybrid"},
    )
    assert response.status_code == 503
