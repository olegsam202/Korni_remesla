from src.config import MAX_GROUP_SIZE, ROUNDING_PRECISION, NAME_CORRECTIONS


def calculate_materials(program: dict, participants_count: int) -> dict:
    """
    Высчитывает необходимое количество материалов для
    образовательной программы на основе количества участников.

    Args:
        program: словарь, представляющий образовательную программу, содержащий ключ 'materials_calc',
                 который является списком словарей с информацией о материалах.
        participants_count: число участников, для которых необходимо рассчитать материалы.

    Returns:
        Словарь формата:
            {'items': [{
                'name': ...,
                'quantity_per_person': ...,
                'total_quantity': ...,
                'unit': ...
                }],
            'notes': [...]
            }

    Raises:
        ValueError: если число участников меньше или равно нулю.
    """
    if participants_count <= 0:
        raise ValueError("Participants count must be greater than zero")

    materials_calc = program.get("materials_calc")
    items = []
    notes = []

    if participants_count > MAX_GROUP_SIZE:
        notes.append(
            "Разделить группу на несколько подгрупп,"
            " так как количество участников превышает максимально допустимое"
        )
    if not materials_calc:
        notes.append(
            "Необходимо уточнить количество материалов,"
            " так как данные отсутствуют в программе"
        )
    else:
        for material in materials_calc:
            name = material["name"]
            name = NAME_CORRECTIONS.get(name, name)
            quantity_per_person = material["per_person"]
            total_quantity = round(
                quantity_per_person * participants_count, ROUNDING_PRECISION
            )
            unit = material["unit"]

            items.append(
                {
                    "name": name,
                    "quantity_per_person": quantity_per_person,
                    "total_quantity": total_quantity,
                    "unit": unit,
                }
            )

    result = {
        "items": items,
        "notes": notes,
    }

    return result
