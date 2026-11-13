import asyncio
import json
from datetime import datetime

from tortoise import Tortoise
from tortoise.transactions import in_transaction

from database import TORTOISE_ORM
from src.models import User, Message, Contact


BATCH_SIZE = 1000


def chunks(items, size=BATCH_SIZE):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def flatten_string(text: str | list | None) -> str | None:
    if text is None:
        return None

    if isinstance(text, str):
        return text

    result = []

    for item in text:
        if isinstance(item, str):
            result.append(item)
        elif isinstance(item, dict):
            result.append(item.get("text", ""))

    return " ".join(result)


def reaction_count(event: dict, *emojis: str) -> int:
    for reaction in event.get("reactions") or []:
        if reaction.get("emoji") in emojis:
            return reaction.get("count", 0)

    return 0


def like_reactions_count(event: dict) -> int:
    return reaction_count(event, "👍")


def dislike_reactions_count(event: dict) -> int:
    return reaction_count(event, "👎")


def heart_reactions_count(event: dict) -> int:
    return reaction_count(event, "❤", "❤️")


def parse_datetime(value):
    if not value:
        return None

    return datetime.fromisoformat(value)


async def importer(data: list[dict]):
    print(f"Loaded data: {len(data)}")

    # =========================================================
    # 1. BUILD IN-MEMORY INDEX
    # =========================================================

    events_by_id = {
        event["id"]: event
        for event in data
        if event.get("id") is not None
    }

    normal_events = [
        event
        for event in data
        if event.get("type") != "service"
    ]

    print(f"Normal events: {len(normal_events)}")

    # =========================================================
    # 2. CREATE USERS
    # =========================================================
    #
    # One User per unique from_id.
    # No DB lookup is needed because the database is empty.
    #

    users_by_from_id = {}

    for event in normal_events:
        from_id = event.get("from_id")

        if from_id is None:
            print(
                f"WARNING: event {event.get('id')} "
                f"has no from_id"
            )
            continue

        if from_id not in users_by_from_id:
            users_by_from_id[from_id] = User(
                from_id=from_id,
                title=event.get("from"),
            )

    users = list(users_by_from_id.values())

    print(f"Creating users: {len(users)}")

    for batch in chunks(users):
        await User.bulk_create(batch)

    # Tortoise/PostgreSQL populates generated primary keys
    # on bulk-created objects.
    #
    # We now have:
    #
    # users_by_from_id[from_id].id
    #

    # =========================================================
    # 3. CREATE ALL MESSAGES
    # =========================================================
    #
    # We intentionally DON'T set reply_to_message_id yet.
    #
    # This lets us insert all messages in one phase regardless
    # of the ordering of Telegram replies.
    #

    messages = []
    reply_targets = {}

    for event in normal_events:
        message_id = event["id"]

        from_id = event.get("from_id")
        user = users_by_from_id.get(from_id)

        if user is None:
            print(
                f"WARNING: message {message_id} "
                f"has no associated user"
            )
            continue

        reply_id = event.get("reply_to_message_id")

        if reply_id is not None:
            # Only create the relation when the referenced event
            # is a normal message.
            reply_event = events_by_id.get(reply_id)

            if (
                reply_event is not None
                and reply_event.get("type") != "service"
            ):
                reply_targets[message_id] = reply_id

        text_entities = event.get("text_entities")
        poll = event.get("poll")

        message = Message(
            id=message_id,

            msg_type=event.get("type"),

            date=parse_datetime(
                event.get("date")
            ),

            date_unixtime=event.get(
                "date_unixtime"
            ),

            # Set later.
            reply_to_message_id=None,

            edited=parse_datetime(
                event.get("edited")
            ),

            edited_unixtime=event.get(
                "edited_unixtime"
            ),

            text=flatten_string(
                event.get("text")
            ),

            text_entities=(
                json.dumps(
                    text_entities,
                    ensure_ascii=False,
                )
                if text_entities
                else None
            ),

            forwarded_from=event.get(
                "forwarded_from"
            ),

            forwarded_from_id=event.get(
                "forwarded_from_id"
            ),

            like_reactions=like_reactions_count(
                event
            ),

            dislike_reactions=dislike_reactions_count(
                event
            ),

            heart_reactions=heart_reactions_count(
                event
            ),

            poll=(
                json.dumps(
                    poll,
                    ensure_ascii=False,
                )
                if poll
                else None
            ),

            user_id=user.id,
        )

        messages.append(message)

    print(f"Creating messages: {len(messages)}")

    for batch in chunks(messages):
        await Message.bulk_create(batch)

    # =========================================================
    # 4. SET REPLY RELATIONS
    # =========================================================
    #
    # Now every message already exists.
    #
    # Since Telegram message IDs are used as Message.id, the
    # reply FK can directly use that ID.
    #

    messages_to_update = []

    for message in messages:
        reply_id = reply_targets.get(message.id)

        if reply_id is not None:
            message.reply_to_message_id = reply_id
            messages_to_update.append(message)

    print(
        f"Creating reply relations: "
        f"{len(messages_to_update)}"
    )

    for batch in chunks(messages_to_update):
        await Message.bulk_update(
            batch,
            fields=["reply_to_message_id"],
        )

    # =========================================================
    # 5. CREATE CONTACTS
    # =========================================================
    #
    # Contact events already have their Message inserted above.
    #

    contacts = []

    for event in normal_events:
        contact_information = event.get(
            "contact_information"
        )

        if not contact_information:
            continue

        contacts.append(
            Contact(
                first_name=contact_information.get(
                    "first_name"
                ),
                last_name=contact_information.get(
                    "last_name"
                ),
                phone_number=contact_information.get(
                    "phone_number"
                ),

                # Message with this Telegram ID was inserted
                # in the previous step.
                message_id=event["id"],
            )
        )

    print(f"Creating contacts: {len(contacts)}")

    for batch in chunks(contacts):
        await Contact.bulk_create(batch)

    print("Import finished successfully.")


async def main():
    await Tortoise.init(TORTOISE_ORM)

    try:
        # One transaction for the complete import.
        async with in_transaction():
            await importer(data)
    finally:
        await Tortoise.close_connections()


with open(
    "../../data/Chat_export_of_Ashanee_Telegram_28_09_2026.json",
    "r",
    encoding="utf-8",
) as data_file:
    data = json.load(data_file)["messages"]


asyncio.run(main())
