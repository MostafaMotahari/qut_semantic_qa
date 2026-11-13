import json


def extract_structure(obj):
    """Extract the structure of an object, ignoring list fields."""
    structure = {}

    for key, value in obj.items():
        # Completely ignore lists
        if isinstance(value, list):
            continue

        if isinstance(value, dict):
            structure[key] = extract_structure(value)
        else:
            structure[key] = type(value).__name__

    return structure


def find_objects(data):
    """Recursively find every dictionary in the JSON."""
    if isinstance(data, dict):
        yield data

        for value in data.values():
            yield from find_objects(value)

    elif isinstance(data, list):
        for item in data:
            yield from find_objects(item)


def main():
    with open("../data/Chat_export_of_Ashanee_Telegram_28_09_2026.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    unique_structures = []
    seen = set()

    for obj in find_objects(data):
        structure = extract_structure(obj)

        # Convert structure to a deterministic string for deduplication
        signature = json.dumps(
            structure,
            sort_keys=True,
            ensure_ascii=False,
        )

        if signature not in seen:
            seen.add(signature)
            unique_structures.append(structure)

    with open("structures.json", "w", encoding="utf-8") as f:
        json.dump(
            unique_structures,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"Found {len(unique_structures)} unique structures.")


if __name__ == "__main__":
    main()
