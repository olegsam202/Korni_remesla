import json
from src.materials import calculate_materials


def main() -> None:
    with open("catalog.json", "r", encoding="utf-8") as file:
        catalog = json.load(file)

    programs = catalog['programs']

    programs_by_id = {program['id']: program for program in programs}

    materials_result = calculate_materials(programs_by_id['dub_pletenie'], 16)
    print(materials_result)


if __name__ == '__main__':
    main()