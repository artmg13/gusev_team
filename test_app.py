import pytest
from fastapi.testclient import TestClient

from app import LABELS, app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


SAMPLE_TEXT = "Не могу оплатить заказ, помогите решить проблему"
TASKS = ("sentiment", "topic", "type", "urgency")
CATEGORY_COUNTS = {"sentiment": 3, "topic": 5, "type": 4, "urgency": 3}


def assert_probability_distribution(task, prediction):
    assert prediction["confidence_percent"] == round(prediction["confidence"] * 100, 2)

    probabilities = prediction["probabilities"]
    assert len(probabilities) == CATEGORY_COUNTS[task]

    categories = [item["category"] for item in probabilities]
    percentages = [item["probability_percent"] for item in probabilities]
    assert len(categories) == len(set(categories))
    assert set(categories) == set(LABELS[task])
    assert percentages == sorted(percentages, reverse=True)
    assert all(0 <= percentage <= 100 for percentage in percentages)
    assert sum(percentages) == pytest.approx(100, abs=0.02 * CATEGORY_COUNTS[task])

    for item in probabilities:
        assert item["label"] == LABELS[task][item["category"]]


def test_classify_returns_all_predictions(client):
    response = client.post("/classify", json={"text": SAMPLE_TEXT})

    assert response.status_code == 200
    result = response.json()
    assert set(result) == set(TASKS)
    for task, prediction in result.items():
        assert prediction["category"] in LABELS[task]
        assert prediction["label"] == LABELS[task][prediction["category"]]
        assert 0 <= prediction["confidence"] <= 1
        assert_probability_distribution(task, prediction)


def test_selected_categories_use_maximum_unrounded_probabilities(client):
    result = client.post("/classify", json={"text": SAMPLE_TEXT}).json()

    for task in TASKS:
        model = app.state.models[task]
        probabilities = model.predict_proba([SAMPLE_TEXT])[0]
        maximum_index = probabilities.argmax()
        prediction = result[task]

        assert prediction["category"] == int(model.classes_[maximum_index])
        assert prediction["confidence"] == pytest.approx(float(probabilities[maximum_index]))


def test_classify_matches_individual_endpoints(client):
    combined = client.post("/classify", json={"text": SAMPLE_TEXT}).json()

    for task in TASKS:
        response = client.post(f"/{task}", json={"text": SAMPLE_TEXT})
        assert response.status_code == 200
        assert combined[task] == response.json()


@pytest.mark.parametrize(
    "payload",
    [
        {"text": ""},
        {"text": "   "},
        {},
        {"text": 123},
        {"text": "x" * 10001},
    ],
)
def test_classify_rejects_invalid_messages(client, payload):
    assert client.post("/classify", json=payload).status_code == 422


def test_categories_returns_every_label(client):
    response = client.get("/categories")

    assert response.status_code == 200
    result = response.json()
    assert set(result) == set(TASKS)
    assert sum(len(labels) for labels in result.values()) == 15
    for task, labels in result.items():
        assert labels == [
            {"category": category, "label": label}
            for category, label in LABELS[task].items()
        ]


def test_existing_label_endpoints(client):
    for task in TASKS:
        response = client.get(f"/{task}/labels")
        assert response.status_code == 200
        assert response.json() == [
            {"category": category, "label": label}
            for category, label in LABELS[task].items()
        ]


def test_prediction_error_is_logged_and_hidden(client, monkeypatch, caplog):
    class BrokenModel:
        def predict_proba(self, texts):
            raise RuntimeError("private model path: C:/secret/model.joblib")

    monkeypatch.setitem(app.state.models, "topic", BrokenModel())

    with caplog.at_level("ERROR"):
        response = client.post("/classify", json={"text": SAMPLE_TEXT})

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal prediction error"}
    assert "C:/secret/model.joblib" not in response.text
    assert "Prediction failed for task topic" in caplog.text


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
