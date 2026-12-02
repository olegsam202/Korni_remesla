import json
from pathlib import Path

from src.config import CONFIDENCE_CONFIG
from src.materials import calculate_materials
from src.recommender import recommend_program
from src.verifier import verify_answer


BASE_DIR = Path(__file__).resolve().parent

CATALOG_PATH = BASE_DIR / "catalog.json"
DATASET_PATH = BASE_DIR / "dataset.json"

GROUP_SIZES = (5, 10, 25)


def run_verification(
    qa_pairs: list[dict],
    knowledge_base: list[dict],
) -> None:
    """
    Выполняет проверку ответов из датасета и выводит
    результаты верификации и точность классификации.
    """
    print("\n" + "=" * 60)
    print("1. ВЕРИФИКАЦИЯ ОТВЕТОВ")
    print("=" * 60)

    correct_count = 0
    manual_review_count = 0

    for item in qa_pairs:
        question_id = item["id"]
        question = item["question"]
        answer = item["answer"]
        expected = item["expected"]

        result = verify_answer(
            question,
            answer,
            knowledge_base
        )

        verdict = result["verdict"]
        violations = result["violations"]
        confidence = result["confidence"]

        needs_manual_review = (
            confidence < CONFIDENCE_CONFIG["manual_review_threshold"]
        )

        if verdict == expected:
            correct_count += 1

        if needs_manual_review:
            manual_review_count += 1

        print(f"\nID: {question_id}")
        print(f"Ожидаемый verdict: {expected}")
        print(f"Фактический verdict: {verdict}")
        print(f"Confidence: {confidence}")

        if violations:
            print("Нарушения:")

            for violation in violations:
                print(
                    f"  - {violation['type']}: "
                    f"{violation['detail']}"
                )
        else:
            print("Нарушения: отсутствуют")

        print(
            "Ручная проверка: "
            f"{'Да' if needs_manual_review else 'Нет'}"
        )

    print("\nИТОГИ ВЕРИФИКАЦИИ")
    print(f"Всего сценариев: {len(qa_pairs)}")
    print(f"Правильных вердиктов: {correct_count}")
    print(f"Ручная проверка: {manual_review_count}")

    if qa_pairs:
        accuracy = correct_count / len(qa_pairs)
        print(f"Accuracy: {accuracy:.2%}")


def run_recommendations(
    recommendation_cases: list[dict],
    programs: list[dict],
) -> None:
    """
    Выполняет рекомендательные сценарии из датасета
    и выводит результаты и точность рекомендаций Top-1.
    """
    print("\n" + "=" * 60)
    print("2. РЕКОМЕНДАТЕЛЬНАЯ СИСТЕМА")
    print("=" * 60)

    correct_count = 0

    for item in recommendation_cases:
        case_id = item["id"]
        params = item["params"]
        expected_top = item["expected_top"]

        recommendations = recommend_program(
            params,
            programs
        )

        if recommendations:
            top = recommendations[0]

            actual_top = top["program_id"]
            score = top["score"]
            reasons = top["reasons"]
            missing_tools = top["missing_tools"]
        else:
            actual_top = None
            score = None
            reasons = []
            missing_tools = []

        if actual_top == expected_top:
            correct_count += 1

        print(f"\nID: {case_id}")
        print(f"Ожидаемая программа: {expected_top}")
        print(f"Фактический Top-1: {actual_top}")
        precision = CONFIDENCE_CONFIG["rounding_precision"]
        if score is not None:
            print(f"Score: {score:.{precision}f}")
        else:
            print("Score: отсутствует")

        if reasons:
            print("Reasons:")

            for reason in reasons:
                print(f"  - {reason}")
        else:
            print("Reasons: отсутствуют")

        print(
            "Missing tools: "
            f"{', '.join(missing_tools) or 'отсутствуют'}"
        )

    print("\nИТОГИ РЕКОМЕНДАТЕЛЬНОЙ СИСТЕМЫ")
    print(f"Всего сценариев: {len(recommendation_cases)}")
    print(f"Правильных рекомендаций: {correct_count}")

    if recommendation_cases:
        accuracy = correct_count / len(recommendation_cases)
        print(f"Top-1 Accuracy: {accuracy:.2%}")


def run_materials_calculation(
    programs: list[dict],
) -> None:
    """
    Выполняет расчёт материалов для всех программ
    и заданных размеров группы.
    """
    print("\n" + "=" * 60)
    print("3. РАСЧЁТ МАТЕРИАЛОВ")
    print("=" * 60)

    calculation_count = 0

    for program in programs:
        program_id = program["id"]

        for group_size in GROUP_SIZES:
            result = calculate_materials(
                program,
                group_size
            )

            calculation_count += 1

            print(f"\nID программы: {program_id}")
            print(f"Количество участников: {group_size}")

            items = result["items"]
            notes = result["notes"]

            if items:
                print("Материалы:")

                for item in items:
                    print(f"  - {item['name']}")
                    print(
                        f"    На человека: "
                        f"{item['quantity_per_person']} {item['unit']}"
                    )
                    print(
                        f"    Общее количество: "
                        f"{item['total_quantity']} {item['unit']}"
                    )
            else:
                print("Материалы: данные отсутствуют")

            if notes:
                print("Notes:")

                for note in notes:
                    print(f"  - {note}")
            else:
                print("Notes: отсутствуют")

    print("\nИТОГИ РАСЧЁТА МАТЕРИАЛОВ")
    print(f"Всего программ: {len(programs)}")
    print(f"Размеры групп: {GROUP_SIZES}")
    print(f"Выполнено расчётов: {calculation_count}")


def main() -> None:
    """
    Загружает каталог и датасет, последовательно запускает
    все модули приложения и выводит итоговую статистику.
    """
    with CATALOG_PATH.open(encoding="utf-8") as file:
        catalog = json.load(file)

    with DATASET_PATH.open(encoding="utf-8") as file:
        dataset = json.load(file)

    programs = catalog["config"]["programs"]
    knowledge_base = dataset["knowledge_base"]
    qa_pairs = dataset["qa_pairs"]
    recommendation_cases = dataset["recommendation_cases"]

    run_verification(
        qa_pairs,
        knowledge_base
    )

    run_recommendations(
        recommendation_cases,
        programs
    )

    run_materials_calculation(programs)

    verification_count = len(qa_pairs)
    recommendation_count = len(recommendation_cases)
    materials_count = len(programs) * len(GROUP_SIZES)

    total_count = (
        verification_count
        + recommendation_count
        + materials_count
    )

    print("\n" + "=" * 60)
    print("ИТОГИ ВЫПОЛНЕНИЯ ПРИЛОЖЕНИЯ")
    print("=" * 60)

    print(f"Верификация: {verification_count}")
    print(f"Рекомендации: {recommendation_count}")
    print(f"Расчёт материалов: {materials_count}")
    print(f"Всего обработано сценариев: {total_count}")


if __name__ == "__main__":
    main()