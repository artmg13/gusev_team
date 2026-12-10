"""REST API for the trained classifiers in the local models directory."""

from contextlib import asynccontextmanager
import logging
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)

MODEL_DIR = Path(__file__).resolve().parent / "models"
WEB_DIR = MODEL_DIR.parent / "web"
LABELS = {
    "sentiment": {0: "Нейтральный", 1: "Позитивный", 2: "Негативный"},
    "topic": {0: "Аккаунт", 1: "Доставка", 2: "Заказ", 3: "Оплата", 4: "Возврат"},
    "type": {0: "Ошибка", 1: "Жалоба", 2: "Вопрос", 3: "Благодарность"},
    "urgency": {0: "Маленькая", 1: "Средняя", 2: "Высокая"},
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Fail startup if any model is missing or cannot be loaded.
    app.state.models = { task: joblib.load(MODEL_DIR / f"{task}_tfidf.joblib") for task in LABELS }
    yield
    app.state.models.clear()


app = FastAPI(title="Text classification API", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


class TextRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    text: str = Field(min_length=1, max_length=10000, strict=True)


class Label(BaseModel):
    category: int
    label: str


class CategoryProbability(Label):
    probability_percent: float = Field(ge=0, le=100)


class Prediction(Label):
    confidence: float = Field(ge=0, le=1)
    confidence_percent: float = Field(ge=0, le=100)
    probabilities: list[CategoryProbability] = Field(min_length=1)


class ClassificationResponse(BaseModel):
    sentiment: Prediction
    topic: Prediction
    type: Prediction
    urgency: Prediction


class CategoriesResponse(BaseModel):
    sentiment: list[Label]
    topic: list[Label]
    type: list[Label]
    urgency: list[Label]


def get_labels(task: str) -> list[Label]:
    return [Label(category=category, label=label) for category, label in LABELS[task].items()]


def predict(task: str, body: TextRequest, request: Request) -> Prediction:
    try:
        model = request.app.state.models[task]
        probabilities = model.predict_proba([body.text])[0]
        index = probabilities.argmax()
        category = int(model.classes_[index])
        confidence = float(probabilities[index])
        category_probabilities = sorted(
            (
                (int(class_id), float(probability))
                for class_id, probability in zip(model.classes_, probabilities, strict=True)
            ),
            key=lambda item: item[1],
            reverse=True,
        )
        return Prediction(
            category=category,
            label=LABELS[task][category],
            confidence=confidence,
            confidence_percent=round(confidence * 100, 2),
            probabilities=[
                CategoryProbability(
                    category=class_id,
                    label=LABELS[task][class_id],
                    probability_percent=round(probability * 100, 2),
                )
                for class_id, probability in category_probabilities
            ],
        )
    except Exception as exc:
        logger.exception("Prediction failed for task %s", task)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal prediction error",
        ) from exc


@app.post("/classify", response_model=ClassificationResponse)
def classify(body: TextRequest, request: Request):
    return ClassificationResponse(
        sentiment=predict("sentiment", body, request),
        topic=predict("topic", body, request),
        type=predict("type", body, request),
        urgency=predict("urgency", body, request),
    )


@app.post("/sentiment", response_model=Prediction)
def sentiment(body: TextRequest, request: Request):
    return predict("sentiment", body, request)


@app.post("/topic", response_model=Prediction)
def topic(body: TextRequest, request: Request):
    return predict("topic", body, request)


@app.post("/type", response_model=Prediction)
def request_type(body: TextRequest, request: Request):
    return predict("type", body, request)


@app.post("/urgency", response_model=Prediction)
def urgency(body: TextRequest, request: Request):
    return predict("urgency", body, request)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/sentiment/labels", response_model=list[Label])
def sentiment_labels():
    return get_labels("sentiment")


@app.get("/topic/labels", response_model=list[Label])
def topic_labels():
    return get_labels("topic")


@app.get("/type/labels", response_model=list[Label])
def type_labels():
    return get_labels("type")


@app.get("/urgency/labels", response_model=list[Label])
def urgency_labels():
    return get_labels("urgency")


@app.get("/categories", response_model=CategoriesResponse)
def categories():
    return CategoriesResponse(
        sentiment=get_labels("sentiment"),
        topic=get_labels("topic"),
        type=get_labels("type"),
        urgency=get_labels("urgency"),
    )


@app.get("/", response_class=FileResponse, include_in_schema=False)
def homepage():
    return FileResponse(WEB_DIR / "index.html", media_type="text/html")
