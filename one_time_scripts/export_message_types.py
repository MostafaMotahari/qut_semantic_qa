import json

with open("../data/Chat_export_of_Ashanee_Telegram_28_09_2026.json", "r") as data_file:
    data = json.load(data_file)
    data = data["messages"]

    types = set()
    for msg in data:
        types.add(msg.get("type"))

    print(types)
