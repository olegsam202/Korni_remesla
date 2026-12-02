import json
from pathlib import Path
from collections import Counter

from src.config import CONFIDENCE_CONFIG
from src.verifier import verify_answer
from src.recommender import recommend_program


BASE_DIR = Path(__file__).resolve().parents[1]

CATALOG_PATH = BASE_DIR / "catalog.json"
DATASET_PATH = BASE_DIR / "dataset.json"

VALIDATION_PATH = (
    BASE_DIR / "experiments" / "validation_dataset.json"
)

CLASSES = (
    "consistent",
    "inconsistent",
    "out_of_scope"
)


def calculate_classification_metrics(
    expected: list[str],
    predicted: list[str],
) -> dict:
    """
    Рассчитывает метрики многоклассовой классификации.

    Args:
        expected: Ожидаемые вердикты.
        predicted: Фактические вердикты.

    Returns:
        Словарь с Accuracy, Macro F1, метриками
        отдельных классов и матрицей ошибок.
    """
    if len(expected) != len(predicted) or not expected:
        raise ValueError("Некорректные данные для оценки")

    matrix = Counter(zip(expected, predicted))

    accuracy = sum(
        matrix[(label, label)]
        for label in CLASSES
    ) / len(expected)

    class_metrics = {}

    for label in CLASSES:
        tp = matrix[(label, label)]

        fp = sum(
            matrix[(other, label)]
            for other in CLASSES
            if other != label
        )

        fn = sum(
            matrix[(label, other)]
            for other in CLASSES
            if other != label
        )

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

        class_metrics[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": expected.count(label)
        }

    macro_f1 = sum(
        item["f1"]
        for item in class_metrics.values()
    ) / len(CLASSES)

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "class_metrics": class_metrics,
        "confusion_matrix": matrix
    }


def evaluate_verifier(
    qa_pairs: list[dict],
    knowledge_base: list[dict],
) -> None:
    """
    Оценивает качество верификатора на контрольной выборке.

    Args:
        qa_pairs: Размеченные контрольные сценарии.
        knowledge_base: Исходная база знаний.

    Returns:
        None.
    """
    print("\n" + "=" * 70)
    print("1. КОНТРОЛЬНАЯ ПРОВЕРКА ВЕРИФИКАТОРА")
    print("=" * 70)

    expected_verdicts = []
    predicted_verdicts = []

    category_total = Counter()
    category_correct = Counter()

    verdict_errors = []
    violation_errors = []
    manual_review_cases = []

    correct_violations = 0

    safety_tp = 0
    safety_fp = 0
    safety_fn = 0

    for item in qa_pairs:
        result = verify_answer(
            item["question"],
            item["answer"],
            knowledge_base
        )

        expected = item["expected"]
        predicted = result["verdict"]

        expected_types = set(item["expected_violations"])

        actual_types = {
            violation["type"]
            for violation in result["violations"]
        }

        expected_verdicts.append(expected)
        predicted_verdicts.append(predicted)

        category = item["category"]

        category_total[category] += 1

        verdict_correct = expected == predicted
        violations_correct = expected_types == actual_types

        if verdict_correct:
            category_correct[category] += 1
        else:
            verdict_errors.append(item["id"])

        if violations_correct:
            correct_violations += 1
        else:
            violation_errors.append(item["id"])

        expected_safety = (
            "safety_violation" in expected_types
        )

        actual_safety = (
            "safety_violation" in actual_types
        )

        if expected_safety and actual_safety:
            safety_tp += 1
        elif actual_safety:
            safety_fp += 1
        elif expected_safety:
            safety_fn += 1

        confidence = result["confidence"]

        needs_review = (
            confidence
            < CONFIDENCE_CONFIG["manual_review_threshold"]
        )

        if needs_review:
            manual_review_cases.append(item["id"])

        print(f"\nID: {item['id']}")
        print(f"Категория: {category}")
        print(f"Вопрос: {item['question']}")
        print(f"Ответ: {item['answer']}")
        print(f"Ожидаемый verdict: {expected}")
        print(f"Фактический verdict: {predicted}")
        print(f"Ожидаемые нарушения: {sorted(expected_types)}")
        print(f"Фактические нарушения: {sorted(actual_types)}")
        print(f"Confidence: {confidence:.2f}")
        print(f"Ручная проверка: {'Да' if needs_review else 'Нет'}")
        print(f"Обоснование: {item['rationale']}")

        print(
            "Результат: "
            f"{'PASS' if verdict_correct and violations_correct else 'FAIL'}"
        )

    metrics = calculate_classification_metrics(
        expected_verdicts,
        predicted_verdicts
    )

    print("\n" + "=" * 70)
    print("МЕТРИКИ ВЕРИФИКАТОРА")
    print("=" * 70)

    print(f"Accuracy: {metrics['accuracy']:.2%}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")

    print(
        f"Violation Accuracy: "
        f"{correct_violations / len(qa_pairs):.2%}"
    )

    safety_recall = (
        safety_tp / (safety_tp + safety_fn)
        if safety_tp + safety_fn
        else 0.0
    )

    safety_precision = (
        safety_tp / (safety_tp + safety_fp)
        if safety_tp + safety_fp
        else 0.0
    )

    print(f"Safety Recall: {safety_recall:.2%}")
    print(f"Safety Precision: {safety_precision:.2%}")

    print(f"Safety TP: {safety_tp}")
    print(f"Safety FP: {safety_fp}")
    print(f"Safety FN: {safety_fn}")

    print(
        f"Review Rate: "
        f"{len(manual_review_cases) / len(qa_pairs):.2%}"
    )

    print("\nМетрики по классам:")

    for label, values in metrics["class_metrics"].items():
        print(f"\n{label}")
        print(f"  Precision: {values['precision']:.4f}")
        print(f"  Recall: {values['recall']:.4f}")
        print(f"  F1: {values['f1']:.4f}")
        print(f"  Support: {values['support']}")

    print("\nМатрица ошибок:")
    print("Строки — ожидаемые, столбцы — фактические")

    matrix = metrics["confusion_matrix"]

    print(
        f"{'Expected / Predicted':<23}"
        + "".join(f"{label:>15}" for label in CLASSES)
    )

    for expected in CLASSES:
        print(
            f"{expected:<23}"
            + "".join(
                f"{matrix[(expected, predicted)]:>15}"
                for predicted in CLASSES
            )
        )

    print("\nТочность по категориям:")

    for category, total in category_total.items():
        correct = category_correct[category]

        print(
            f"{category}: "
            f"{correct}/{total} ({correct / total:.2%})"
        )

    print(f"\nОшибки вердиктов: {verdict_errors}")
    print(f"Ошибки типов нарушений: {violation_errors}")
    print(f"Ручная проверка: {manual_review_cases}")


def evaluate_recommender(
    recommendation_cases: list[dict],
    programs: list[dict],
) -> None:
    """
    Оценивает качество рекомендаций на контрольной выборке.

    Args:
        recommendation_cases: Контрольные запросы.
        programs: Каталог программ.

    Returns:
        None.
    """
    print("\n" + "=" * 70)
    print("2. КОНТРОЛЬНАЯ ПРОВЕРКА РЕКОМЕНДАЦИЙ")
    print("=" * 70)

    correct_count = 0
    errors = []

    for item in recommendation_cases:
        recommendations = recommend_program(
            item["params"],
            programs
        )

        expected = item["expected_top"]

        actual = (
            recommendations[0]["program_id"]
            if recommendations
            else None
        )

        is_correct = expected == actual

        if is_correct:
            correct_count += 1
        else:
            errors.append(item["id"])

        print(f"\nID: {item['id']}")
        print(f"Параметры: {item['params']}")
        print(f"Ожидаемая программа: {expected}")
        print(f"Фактический Top-1: {actual}")

        if recommendations:
            top = recommendations[0]

            print(f"Score: {top['score']:.2f}")
            print(f"Reasons: {top['reasons']}")
            print(f"Missing tools: {top['missing_tools']}")
        else:
            print("Рекомендации отсутствуют")

        print(f"Обоснование: {item['rationale']}")
        print(f"Результат: {'PASS' if is_correct else 'FAIL'}")

    print("\n" + "=" * 70)
    print("МЕТРИКИ РЕКОМЕНДАТЕЛЬНОЙ СИСТЕМЫ")
    print("=" * 70)

    print(f"Всего сценариев: {len(recommendation_cases)}")
    print(f"Правильных рекомендаций: {correct_count}")

    print(
        f"Top-1 Accuracy: "
        f"{correct_count / len(recommendation_cases):.2%}"
    )

    print(f"Ошибочные рекомендации: {errors}")


def main() -> None:
    """
    Загружает каталог, базу знаний и контрольную выборку,
    после чего запускает оценку качества алгоритмов.
    """
    with CATALOG_PATH.open(encoding="utf-8") as file:
        catalog = json.load(file)

    with DATASET_PATH.open(encoding="utf-8") as file:
        dataset = json.load(file)

    with VALIDATION_PATH.open(encoding="utf-8") as file:
        validation_dataset = json.load(file)

    programs = catalog["config"]["programs"]
    knowledge_base = dataset["knowledge_base"]

    qa_pairs = validation_dataset["qa_pairs"]

    recommendation_cases = (
        validation_dataset["recommendation_cases"]
    )

    evaluate_verifier(
        qa_pairs,
        knowledge_base
    )

    evaluate_recommender(
        recommendation_cases,
        programs
    )

    print("\n" + "=" * 70)
    print("КОНТРОЛЬНАЯ ПРОВЕРКА ЗАВЕРШЕНА")
    print("=" * 70)

    print(f"Сценариев верификации: {len(qa_pairs)}")

    print(
        f"Сценариев рекомендаций: "
        f"{len(recommendation_cases)}"
    )

    print(
        f"Всего сценариев: "
        f"{len(qa_pairs) + len(recommendation_cases)}"
    )


if __name__ == "__main__":
    main()