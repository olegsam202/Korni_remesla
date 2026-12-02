import json
from pathlib import Path
from unittest.mock import patch

from src import verifier, recommender
from src.config import CONFIDENCE_CONFIG


BASE_DIR = Path(__file__).resolve().parents[1]

CATALOG_PATH = BASE_DIR / "catalog.json"
DATASET_PATH = BASE_DIR / "dataset.json"

GRID_STEPS = 20

GRID_VALUES = [
    i / GRID_STEPS
    for i in range(GRID_STEPS + 1)
]


def verification_accuracy(
    qa_pairs: list[dict],
    knowledge_base: list[dict],
) -> float:
    """
    Рассчитывает точность классификации ответов.
    """
    correct = 0

    for item in qa_pairs:
        result = verifier.verify_answer(
            item["question"],
            item["answer"],
            knowledge_base
        )

        if result["verdict"] == item["expected"]:
            correct += 1

    return correct / len(qa_pairs)


def recommendation_accuracy(
    recommendation_cases: list[dict],
    programs: list[dict],
) -> float:
    """
    Рассчитывает точность рекомендаций Top-1.
    """
    correct = 0

    for item in recommendation_cases:
        recommendations = recommender.recommend_program(
            item["params"],
            programs
        )

        actual_top = (
            recommendations[0]["program_id"]
            if recommendations
            else None
        )

        if actual_top == item["expected_top"]:
            correct += 1

    return correct / len(recommendation_cases)


def evaluate_verifier_thresholds(
    qa_pairs: list[dict],
    knowledge_base: list[dict],
) -> None:
    """
    Исследует влияние порогов релевантности
    и лексического покрытия на точность верификации.
    """
    print("\n" + "=" * 60)
    print("1. GRID SEARCH: ПОРОГИ ВЕРИФИКАТОРА")
    print("=" * 60)

    baseline_accuracy = verification_accuracy(
        qa_pairs,
        knowledge_base
    )

    results = []

    for relevance in GRID_VALUES:
        for coverage in GRID_VALUES:

            with (
                patch.object(
                    verifier,
                    "MIN_RELEVANCE",
                    relevance
                ),
                patch.object(
                    verifier,
                    "MIN_COVERAGE",
                    coverage
                )
            ):
                accuracy = verification_accuracy(
                    qa_pairs,
                    knowledge_base
                )

            results.append({
                "min_relevance": relevance,
                "min_coverage": coverage,
                "accuracy": accuracy
            })

    best_accuracy = max(
        item["accuracy"]
        for item in results
    )

    best_results = [
        item for item in results
        if item["accuracy"] == best_accuracy
    ]

    print(f"Проверено комбинаций: {len(results)}")
    print(f"Исходная Accuracy: {baseline_accuracy:.2%}")
    print(f"Максимальная Accuracy: {best_accuracy:.2%}")

    print(
        f"Оптимальных комбинаций: "
        f"{len(best_results)}"
    )

    print("\nИсходные параметры:")
    print(f"MIN_RELEVANCE: {verifier.MIN_RELEVANCE}")
    print(f"MIN_COVERAGE: {verifier.MIN_COVERAGE}")

    print("\nКомбинации с максимальной точностью:")

    for relevance in GRID_VALUES:
        coverage_values = [
            item["min_coverage"]
            for item in best_results
            if item["min_relevance"] == relevance
        ]

        if coverage_values:
            formatted = ", ".join(
                f"{value:.2f}"
                for value in coverage_values
            )

            print(
                f"MIN_RELEVANCE = {relevance:.2f} | "
                f"MIN_COVERAGE: {formatted}"
            )


def evaluate_recommender_weights(
    recommendation_cases: list[dict],
    programs: list[dict],
) -> None:
    """
    Исследует влияние весов рекомендательной системы
    на точность рекомендаций Top-1.
    """
    print("\n" + "=" * 60)
    print("2. GRID SEARCH: ВЕСА РЕКОМЕНДАЦИЙ")
    print("=" * 60)

    baseline_accuracy = recommendation_accuracy(
        recommendation_cases,
        programs
    )

    results = []

    for age in range(GRID_STEPS + 1):
        for duration in range(GRID_STEPS - age + 1):

            tools = GRID_STEPS - age - duration

            age_weight = age / GRID_STEPS
            duration_weight = duration / GRID_STEPS
            tools_weight = tools / GRID_STEPS

            with (
                patch.object(
                    recommender,
                    "AGE_WEIGHT",
                    age_weight
                ),
                patch.object(
                    recommender,
                    "DURATION_WEIGHT",
                    duration_weight
                ),
                patch.object(
                    recommender,
                    "TOOLS_WEIGHT",
                    tools_weight
                )
            ):
                accuracy = recommendation_accuracy(
                    recommendation_cases,
                    programs
                )

            results.append({
                "age_weight": age_weight,
                "duration_weight": duration_weight,
                "tools_weight": tools_weight,
                "accuracy": accuracy
            })

    best_accuracy = max(
        item["accuracy"]
        for item in results
    )

    best_results = [
        item for item in results
        if item["accuracy"] == best_accuracy
    ]

    print(f"Проверено комбинаций: {len(results)}")

    print(
        f"Исходная Top-1 Accuracy: "
        f"{baseline_accuracy:.2%}"
    )

    print(
        f"Максимальная Top-1 Accuracy: "
        f"{best_accuracy:.2%}"
    )

    print(
        f"Оптимальных комбинаций: "
        f"{len(best_results)}"
    )

    print("\nИсходные веса:")
    print(f"AGE_WEIGHT: {recommender.AGE_WEIGHT}")
    print(f"DURATION_WEIGHT: {recommender.DURATION_WEIGHT}")
    print(f"TOOLS_WEIGHT: {recommender.TOOLS_WEIGHT}")

    print("\nКомбинации с максимальной точностью:")
    print("Возраст | Продолжительность | Инструменты")

    for item in best_results:
        print(
            f"{item['age_weight']:.2f}    | "
            f"{item['duration_weight']:.2f}              | "
            f"{item['tools_weight']:.2f}"
        )


def evaluate_confidence(
    qa_pairs: list[dict],
    knowledge_base: list[dict],
) -> None:
    """
    Анализирует чувствительность confidence к порогу
    неоднозначности и порогу ручной проверки.
    """
    print("\n" + "=" * 60)
    print("3. АНАЛИЗ ПОРОГА НЕОДНОЗНАЧНОСТИ")
    print("=" * 60)

    review_threshold = CONFIDENCE_CONFIG[
        "manual_review_threshold"
    ]

    baseline_confidences = {}

    for threshold in GRID_VALUES[:11]:

        with patch.dict(
            CONFIDENCE_CONFIG,
            {"ambiguity_threshold": threshold}
        ):
            confidences = {}

            for item in qa_pairs:
                result = verifier.verify_answer(
                    item["question"],
                    item["answer"],
                    knowledge_base
                )

                confidences[item["id"]] = result["confidence"]

        if threshold == 0:
            baseline_confidences = confidences.copy()

        affected_cases = [
            case_id
            for case_id, confidence in confidences.items()
            if confidence < baseline_confidences[case_id]
        ]

        manual_review_cases = [
            case_id
            for case_id, confidence in confidences.items()
            if confidence < review_threshold
        ]

        print(f"\nAmbiguity threshold: {threshold:.2f}")
        print(f"Снижена уверенность: {affected_cases}")
        print(f"Ручная проверка: {manual_review_cases}")

    print("\n" + "=" * 60)
    print("4. АНАЛИЗ ПОРОГА РУЧНОЙ ПРОВЕРКИ")
    print("=" * 60)

    results = []

    for item in qa_pairs:
        result = verifier.verify_answer(
            item["question"],
            item["answer"],
            knowledge_base
        )

        results.append({
            "id": item["id"],
            "confidence": result["confidence"]
        })

    for threshold in GRID_VALUES:

        manual_review_cases = [
            item["id"]
            for item in results
            if item["confidence"] < threshold
        ]

        review_rate = (
            len(manual_review_cases) / len(qa_pairs)
        )

        print(f"\nManual review threshold: {threshold:.2f}")

        print(
            f"На ручную проверку: "
            f"{len(manual_review_cases)}/{len(qa_pairs)}"
        )

        print(f"Review rate: {review_rate:.2%}")
        print(f"Сценарии: {manual_review_cases}")


def main() -> None:
    """
    Загружает исходные данные и запускает эксперименты
    по оценке параметров алгоритмов.
    """
    with CATALOG_PATH.open(encoding="utf-8") as file:
        catalog = json.load(file)

    with DATASET_PATH.open(encoding="utf-8") as file:
        dataset = json.load(file)

    programs = catalog["config"]["programs"]
    knowledge_base = dataset["knowledge_base"]
    qa_pairs = dataset["qa_pairs"]
    recommendation_cases = dataset["recommendation_cases"]

    evaluate_verifier_thresholds(
        qa_pairs,
        knowledge_base
    )

    evaluate_recommender_weights(
        recommendation_cases,
        programs
    )

    evaluate_confidence(
        qa_pairs,
        knowledge_base
    )


if __name__ == "__main__":
    main()