import pytest

from src.materials import calculate_materials


def test_calculate_materials_basic() -> None:
    program = {
        'id': 'test_program',
        'materials_calc': [
            {'name': 'material1', 'per_person': 2.5, 'unit': 'kg'},
            {'name': 'material2', 'per_person': 1.0, 'unit': 'l'},
        ]
    }
    participants_count = 10

    expected_result = {
        'items': [
            {'name': 'material1',
             'quantity_per_person': 2.5,
             'total_quantity': 25.0,
             'unit': 'kg'},

            {'name': 'material2',
             'quantity_per_person': 1.0,
             'total_quantity': 10.0,
             'unit': 'l'},
        ],
        'notes': []
    }

    actual_result = calculate_materials(program, participants_count)

    assert actual_result == expected_result


def test_calculate_materials_rounding() -> None:
    program = {
        'id': 'test_program',
        'materials_calc': [
            {'name': 'material1', 'per_person': 0.123, 'unit': 'kg'},
        ]
    }
    participants_count = 5

    expected_result = {
        'items': [
            {'name': 'material1',
             'quantity_per_person': 0.123,
             'total_quantity': 0.6,
             'unit': 'kg'},
        ],
        'notes': []
    }

    actual_result = calculate_materials(program, participants_count)

    assert actual_result == expected_result


@pytest.mark.parametrize("participants_count", [0, -1, -5, -100])
def test_calculate_materials_invalid_participants(
    participants_count: int
) -> None:
    program = {
        'id': 'test_program',
        'materials_calc': [
            {'name': 'material1', 'per_person': 2.5, 'unit': 'kg'},
        ]
    }

    with pytest.raises(ValueError):
        calculate_materials(program, participants_count)


@pytest.mark.parametrize(
    "program",
    [
        {'id': 'test_program'},
        {'id': 'test_program', 'materials_calc': []},
        {'id': 'test_program', 'materials_calc': None}
    ]
)
def test_calculate_materials_missing_data(program: dict) -> None:
    participants_count = 10

    expected_result = {
        'items': [],
        'notes': [
            "Необходимо уточнить количество материалов, "
            "так как данные отсутствуют в программе"
        ]
    }

    actual_result = calculate_materials(program, participants_count)

    assert actual_result == expected_result


@pytest.mark.parametrize(
    "participants_count, expected_quantity, expected_notes",
    [
        (19, 47.5, []),
        (20, 50.0, []),
        (21, 52.5, [
            "Разделить группу на несколько подгрупп, так как количество участников "
            "превышает максимально допустимое"
        ]),
        (25, 62.5, [
            "Разделить группу на несколько подгрупп, так как количество участников "
            "превышает максимально допустимое"
        ])
    ]
)
def test_calculate_materials_group_size(
    participants_count: int,
    expected_quantity: float,
    expected_notes: list[str]
) -> None:
    program = {
        'id': 'test_program',
        'materials_calc': [
            {'name': 'material1', 'per_person': 2.5, 'unit': 'kg'},
        ]
    }

    expected_result = {
        'items': [
            {'name': 'material1',
             'quantity_per_person': 2.5,
             'total_quantity': expected_quantity,
             'unit': 'kg'},
        ],
        'notes': expected_notes
    }

    actual_result = calculate_materials(program, participants_count)

    assert actual_result == expected_result


def test_calculate_materials_multiple_notes() -> None:
    program = {
        'id': 'test_program',
        'materials_calc': None
    }

    participants_count = 25

    expected_result = {
        'items': [],
        'notes': [
            "Разделить группу на несколько подгрупп, так как количество участников "
            "превышает максимально допустимое",
            "Необходимо уточнить количество материалов, так как данные отсутствуют "
            "в программе",
        ],
    }

    actual_result = calculate_materials(program, participants_count)

    assert actual_result == expected_result


def test_calculate_materials_name_correction() -> None:
    program = {
        'id': 'test_program',
        'materials_calc': [
            {'name': 'Кора елы (опечатка в исходнике)',
             'per_person': 1.0,
             'unit': 'kg'},

            {'name': 'Кора елы',
             'per_person': 1.0,
             'unit': 'kg'},
        ]
    }

    name = program['materials_calc'][0].get('name')
    participants_count = 10

    expected_result = {
        'items': [
            {'name': 'Кора ели',
             'quantity_per_person': 1.0,
             'total_quantity': 10.0,
             'unit': 'kg'},

            {'name': 'Кора елы',
             'quantity_per_person': 1.0,
             'total_quantity': 10.0,
             'unit': 'kg'},
        ],
        'notes': []
    }

    actual_result = calculate_materials(program, participants_count)

    assert actual_result == expected_result

    # Проверяем, что исходное название материала не изменилось
    assert name == program['materials_calc'][0].get('name')