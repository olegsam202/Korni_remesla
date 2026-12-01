from src.config import (
    MAX_GROUP_SIZE,
    AGE_WEIGHT,
    DURATION_WEIGHT,
    TOOLS_WEIGHT,
)


def normalize_age(age: int | str) -> tuple[int, int]:
    """
    Валидирует и нормализует возраст, предоставленный в виде целого числа или
    строки в формате "min-max", и возвращает кортеж с минимальным и максимальным возрастом.

    Args:
        age: возраст в виде целого числа или строки в формате "min-max"

    Returns:
        кортеж (min_age, max_age), где min_age и max_age -
        минимальный и максимальный возраст соответственно

    Raises:
        ValueError: если возраст не является целым числом или строкой в формате "min-max",
                    если минимальный возраст больше максимального возраста,
                    или если возраст отрицательный.
    """
    if isinstance(age, int):
        min_age, max_age = age, age
    elif isinstance(age, str):
        try:
            normalized_age = (
                age.replace("лет", "")
                .replace("года", "")
                .replace("–", "-")
                .replace("—", "-")
                .strip()
            )
            if not "-" in normalized_age:
                min_age, max_age = int(normalized_age), int(normalized_age)
            else:
                min_age, max_age = map(int, normalized_age.split("-"))
        except ValueError:
            raise ValueError(
                "Неверный формат возраста. Используйте целое число или строку в формате 'min-max'."
            )
    else:
        raise ValueError(
            "Возраст должен быть целым числом или строкой в формате 'min-max'."
        )
    if min_age < 0 or max_age < 0:
        raise ValueError("Возраст не может быть отрицательным числом.")
    if min_age > max_age:
        raise ValueError(
            "Минимальный возраст не может быть больше максимального возраста."
        )

    return (min_age, max_age)


def recommend_program(params: dict, programs: list[dict]) -> list[dict]:
    """
    Рекомендует образовательные программы на основе предоставленных параметров.

    Args:
        params: словарь с параметрами, содержащий ключи 'age', 'duration_minutes',
                'available_tools' и 'participants_count'.
        programs: список словарей, представляющих образовательные программы, содержащих ключи
                  'id', 'age_min', 'age_max', 'duration_minutes' и 'required_tools'.

    Returns:
        Список словарей с рекомендованными программами,
        отсортированный по убыванию оценки. При равных
        оценках — по возрастанию идентификатора программы.
        Каждый словарь содержит ключи 'program_id', 'score',
        'reasons' и 'missing_tools'.

    Raises:
        ValueError: если возраст некорректен или
        продолжительность занятия не положительна.
    """
    min_age, max_age = normalize_age(params["age"])
    duration_minutes = params["duration_minutes"]
    available_tools = set(params.get("available_tools") or [])
    participants_count = params["participants_count"]

    if duration_minutes <= 0:
        raise ValueError("Продолжительность должна быть положительным числом.")
    suitable_programs = []

    for program in programs:
        program_min_age, program_max_age = (
            program["age_min"],
            program["age_max"],
        )
        program_duration = program["duration_minutes"]
        program_tools = set(program.get("required_tools") or [])
        if program_min_age <= min_age <= max_age <= program_max_age:
            s_age = (max_age - min_age + 1) / (
                program_max_age - program_min_age + 1
            )

            s_duration = min(program_duration, duration_minutes) / max(
                program_duration, duration_minutes
            )

            s_tools = (
                len(program_tools & available_tools) / len(program_tools)
                if program_tools
                else 1.0
            )

            missing_tools = program_tools - available_tools
            score = (
                AGE_WEIGHT * s_age
                + DURATION_WEIGHT * s_duration
                + TOOLS_WEIGHT * s_tools
            )

            reasons = [
                "Возраст участников соответствует рекомендуемому диапазону"
            ]

            if duration_minutes == program_duration:
                reasons.append("Продолжительность совпадает с рекомендуемой")
            else:
                reasons.append(
                    "Продолжительность не совпадает с рекомендуемой"
                )
            if not missing_tools:
                reasons.append("Все нужные инструменты доступны")
            else:
                reasons.append("Не все нужные инструменты доступны")
            if participants_count > MAX_GROUP_SIZE:
                reasons.append(
                    f"Группа больше {MAX_GROUP_SIZE} человек, "
                    "рекомендуется разделить на подгруппы"
                )

            suitable_program = {
                "program_id": program["id"],
                "score": score,
                "reasons": reasons,
                "missing_tools": sorted(missing_tools),
            }
            suitable_programs.append(suitable_program)

    sorted_programs = sorted(
        suitable_programs,
        key=lambda program: (-program["score"], program["program_id"]),
    )

    return sorted_programs
