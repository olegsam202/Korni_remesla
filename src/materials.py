from src.config import MAX_GROUP_SIZE, ROUNDING_PRECISION, NAME_CORRECTIONS


def calculate_materials(program: dict, participants_count: int) -> dict:
    """
    Calculate total quantity of materials for program and generate notes

    Args:
        program: Dictionary containing educational program data
        participants_count: Number of participants
    
    Returns:
        dict with format:
            {'items': [{
                'name': ...,
                'quantity_per_person': ...,
                'total_quantity': ...,
                'unit': ...
                }],
            'notes': [...]
            }

    Raises:
        ValueError: If the number of participants is less than or equal to zero.
    """
    if participants_count <= 0:
        raise ValueError("Participants count must be greater than zero")

    materials_calc = program.get('materials_calc')
    items = []
    notes = []

    if participants_count > MAX_GROUP_SIZE:
        notes.append("Divide participants into smaller groups")
    if not materials_calc:
        notes.append("No material consumption data available")
    else:
        for material in materials_calc:
            name = material['name']
            name = NAME_CORRECTIONS.get(name, name)
            quantity_per_person = material['per_person']
            total_quantity = round(quantity_per_person * participants_count,
                                   ROUNDING_PRECISION)
            unit = material['unit']

            items.append({
                "name": name,
                "quantity_per_person": quantity_per_person,
                "total_quantity": total_quantity,
                "unit": unit,
            })

    result = {
        "items": items,
        "notes": notes,
    }

    return result
