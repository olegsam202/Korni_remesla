import pytest
from src.recommender import recommend_program, normalize_age


def test_normalize_age() -> None:
    assert normalize_age(10) == (10, 10)
    assert normalize_age("5-15") == (5, 15)
    assert normalize_age("20–30") == (20, 30)
    assert normalize_age("40—50") == (40, 50)
    assert normalize_age("60 лет") == (60, 60)
    assert normalize_age("70 года") == (70, 70)
    assert normalize_age("9-11лет") == (9, 11)
    assert normalize_age("9–11") == (9, 11)
    assert normalize_age("7-12") == (7, 12)



def test_normalize_age_invalid() -> None:
    with pytest.raises(ValueError):
        normalize_age(-5)
    with pytest.raises(ValueError):
        normalize_age("10-5")
    with pytest.raises(ValueError):
        normalize_age("invalid")
    with pytest.raises(ValueError):
        normalize_age(3.5)


def test_recommend_program_score() -> None:
    programs = [
        {
            "id": "program1",
            "age_min": 5,
            "age_max": 10,
            "duration_minutes": 60,
            "required_tools": ["tool1", "tool2"],
        },
        {
            "id": "program2",
            "age_min": 8,
            "age_max": 12,
            "duration_minutes": 45,
            "required_tools": ["tool2", "tool3"],
        },
    ]

    params = {
        "age": 9,
        "duration_minutes": 50,
        "available_tools": ["tool1", "tool2"],
        "participants_count": 10,
    }

    recommended_programs = recommend_program(params, programs)

    assert len(recommended_programs) == 2
    assert recommended_programs[0]["program_id"] == "program1"
    assert recommended_programs[0]["score"] > recommended_programs[1]["score"]
    assert recommended_programs[0]["score"] == pytest.approx(2 / 3)
    assert recommended_programs[1]["score"] == pytest.approx(0.61)


def test_recommend_program_no_match() -> None:
    programs = [
        {
            "id": "program1",
            "age_min": 5,
            "age_max": 10,
            "duration_minutes": 60,
            "required_tools": ["tool1", "tool2"],
        },
        {
            "id": "program2",
            "age_min": 8,
            "age_max": 12,
            "duration_minutes": 45,
            "required_tools": ["tool2", "tool3"],
        },
    ]

    params = {
        "age": 15,
        "duration_minutes": 30,
        "available_tools": ["tool4"],
        "participants_count": 10,
    }

    recommended_programs = recommend_program(params, programs)

    assert len(recommended_programs) == 0


@pytest.mark.parametrize(
    "available_tools, expected_missing_tools1, expected_missing_tools2",
    [
        (["tool1"], ["tool2"], ["tool2", "tool3"]),
        ([], ["tool1", "tool2"], ["tool2", "tool3"]),
        (None, ["tool1", "tool2"], ["tool2", "tool3"]),
    ]
)
def test_recommend_program_missing_tools(
    available_tools: list[str] | None,
    expected_missing_tools1: list[str],
    expected_missing_tools2: list[str],
) -> None:
    programs = [
        {
            "id": "program1",
            "age_min": 5,
            "age_max": 10,
            "duration_minutes": 60,
            "required_tools": ["tool1", "tool2"],
        },
        {
            "id": "program2",
            "age_min": 8,
            "age_max": 12,
            "duration_minutes": 45,
            "required_tools": ["tool2", "tool3"],
        },
    ]

    params = {
        "age": 9,
        "duration_minutes": 50,
        "available_tools": available_tools,
        "participants_count": 10,
    }

    recommended_programs = recommend_program(params, programs)
    programs_by_id = {
        program["program_id"]: program
        for program in recommended_programs
    }
    
    assert len(recommended_programs) == 2
    assert programs_by_id["program1"]["missing_tools"] == expected_missing_tools1
    assert programs_by_id["program2"]["missing_tools"] == expected_missing_tools2


def test_recommend_program_empty_required_tools() -> None:
    programs = [
        {
            "id": "program1",
            "age_min": 5,
            "age_max": 10,
            "duration_minutes": 60,
            "required_tools": [],
        },
        {
            "id": "program2",
            "age_min": 8,
            "age_max": 12,
            "duration_minutes": 45,
            "required_tools": ["tool2", "tool3"],
        },
    ]

    params = {
        "age": 9,
        "duration_minutes": 50,
        "available_tools": ["tool1"],
        "participants_count": 10,
    }

    recommended_programs = recommend_program(params, programs)

    assert len(recommended_programs) == 2
    assert recommended_programs[0]["program_id"] == "program1"
    assert recommended_programs[0]["missing_tools"] == []
    assert recommended_programs[1]["program_id"] == "program2"
    assert recommended_programs[1]["missing_tools"] == ["tool2", "tool3"]


def test_recommend_program_ranking() -> None:
    programs = [
        {
            "id": "program2",
            "age_min": 8,
            "age_max": 12,
            "duration_minutes": 60,
            "required_tools": ["tool1", "tool2"],
        },
        {
            "id": "program1",
            "age_min": 8,
            "age_max": 12,
            "duration_minutes": 60,
            "required_tools": ["tool1", "tool2"],
        },

    ]

    params = {
        "age": 9,
        "duration_minutes": 50,
        "available_tools": ["tool1", "tool2"],
        "participants_count": 10,
    }

    recommended_programs = recommend_program(params, programs)

    assert len(recommended_programs) == 2
    assert recommended_programs[0]["program_id"] == "program1"
    assert recommended_programs[1]["program_id"] == "program2"



def test_recommend_program_large_group() -> None:
    programs = [
        {
            "id": "program1",
            "age_min": 5,
            "age_max": 10,
            "duration_minutes": 60,
            "required_tools": ["tool1", "tool2"],
        },
        {
            "id": "program2",
            "age_min": 8,
            "age_max": 12,
            "duration_minutes": 45,
            "required_tools": ["tool2", "tool3"],
        },
    ]

    params = {
        "age": 9,
        "duration_minutes": 50,
        "available_tools": ["tool1", "tool2"],
        "participants_count": 25,
    }

    recommended_programs = recommend_program(params, programs)

    assert len(recommended_programs) == 2
    assert recommended_programs[0]["program_id"] == "program1"
    assert recommended_programs[0]["reasons"] == [
        "Возраст участников соответствует рекомендуемому диапазону",
        "Продолжительность не совпадает с рекомендуемой",
        "Все нужные инструменты доступны",
        "Группа больше 20 человек, рекомендуется разделить на подгруппы",
    ]


def test_invalid_duration() -> None:
    programs = [
        {
            "id": "program1",
            "age_min": 5,
            "age_max": 10,
            "duration_minutes": 60,
            "required_tools": ["tool1", "tool2"],
        }
    ]

    params = {
        "age": 9,
        "duration_minutes": 0,
        "available_tools": ["tool1", "tool2"],
        "participants_count": 10,
    }

    with pytest.raises(ValueError):
        recommend_program(params, programs)