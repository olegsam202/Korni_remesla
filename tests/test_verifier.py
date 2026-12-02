import json
from pathlib import Path
import pytest

from src.config import CONFIDENCE_CONFIG
from src.verifier import (
    verify_answer,
    check_safety,
    calculate_confidence
)


DATASET_PATH = (
    Path(__file__).resolve().parents[1] / "dataset.json"
)

with DATASET_PATH.open(encoding="utf-8") as file:
    dataset = json.load(file)

KNOWLEDGE_BASE = dataset["knowledge_base"]
QA_PAIRS = dataset["qa_pairs"]

EXPECTED_VIOLATIONS = {
    "Q2": ["fact_error"],
    "Q4": ["safety_violation"],
    "Q7": ["fact_error"],
    "Q10": ["unsupported_claim"],
    "Q11": ["unsupported_claim"]
}


@pytest.mark.parametrize(
    "case",
    QA_PAIRS,
    ids=lambda case: case["id"]
)
def test_verify_answer(case: dict) -> None:
    result = verify_answer(
        case["question"],
        case["answer"],
        KNOWLEDGE_BASE
    )

    assert set(result.keys()) == {
        "verdict",
        "violations",
        "confidence"
    }

    assert result["verdict"] == case["expected"]

    actual_types = [
        item["type"] for item in result["violations"]
    ]

    expected_types = EXPECTED_VIOLATIONS.get(case["id"], [])

    assert actual_types == expected_types
    assert 0.0 <= result["confidence"] <= 1.0


@pytest.mark.parametrize(
    "answer, expected_count",
    [
        ("Можно работать без перчаток", 1),
        ("Нельзя работать без перчаток", 0),
        ("Работать без перчаток запрещено", 0),
        ("Перчатки не нужны", 1)
    ]
)
def test_safety_prohibition(answer, expected_count)  -> None:
    selected_knowledge = [
        item for item in KNOWLEDGE_BASE
        if item["id"] == "KB2"
    ]

    violations = check_safety(
        "Как провести занятие по сосне?",
        answer,
        selected_knowledge
    )

    assert len(violations) == expected_count
    assert all(
        item["type"] == "safety_violation"
        for item in violations
    )


@pytest.mark.parametrize(
    "group_size, expected_count",
    [
        (5, 0),
        (10, 0),
        (11, 1)
    ]
)
def test_group_splitting(group_size, expected_count) -> None:
    selected_knowledge = [
        item for item in KNOWLEDGE_BASE
        if item["id"] == "KB8"
    ]

    question = f"Занятие для {group_size} участников"
    answer = "Разделение на подгруппы не требуется"

    violations = check_safety(
        question,
        answer,
        selected_knowledge
    )

    assert len(violations) == expected_count
    assert all(
        item["type"] == "safety_violation"
        for item in violations
    )


@pytest.mark.parametrize(
    "first_score, second_score, second_topic, expected_penalty",
    [
        (0.80, 0.75, "дуб", True),
        (0.70, 0.60, "дуб", False),
        (0.80, 0.75, "сосна", False)
    ],
    ids=[
        "ambiguous_topics",
        "ambiguity_boundary",
        "same_topic"
    ]
)
def test_confidence_ambiguity(
    first_score,
    second_score,
    second_topic,
    expected_penalty
) -> None:
    selected_knowledge = [
        item for item in KNOWLEDGE_BASE
        if item["topic"] == "сосна"
    ]

    question_context = {
        "in_scope": True,
        "selected_topic": "сосна",
        "max_relevance": first_score,
        "selected_knowledge": selected_knowledge,
        "ranked_knowledge": [
            {
                "topic": "сосна",
                "relevance": first_score
            },
            {
                "topic": second_topic,
                "relevance": second_score
            }
        ]
    }

    confidence = calculate_confidence(
        question_context,
        []
    )

    expected_confidence = CONFIDENCE_CONFIG["consistent"]

    if expected_penalty:
        expected_confidence -= (
            CONFIDENCE_CONFIG["ambiguity_penalty"]
        )

    expected_confidence = round(
        expected_confidence,
        CONFIDENCE_CONFIG["rounding_precision"]
    )

    assert confidence == pytest.approx(expected_confidence)


def test_empty_answer() -> None:
    result = verify_answer(
        "Для какого возраста резьба по сосне?",
        "",
        KNOWLEDGE_BASE
    )

    assert result["verdict"] == "inconsistent"

    assert len(result["violations"]) == 1

    assert (
        result["violations"][0]["type"]
        == "unsupported_claim"
    )

    assert 0.0 <= result["confidence"] <= 1.0