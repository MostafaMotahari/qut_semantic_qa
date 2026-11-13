import requests
import json


API_KEY = "sk-YyYDkSIoXImQiejYRwspFV5tqrr4wm7CTRvG6eY6p7YPTlXO"
API_URL = "https://api.beatapi.io/v1/systemone"
MODEL = "jev-1.13-free"


test_cases = [
    {
        "name": "same_topic",
        "a": "استاد خیلی سخت نمره میده",
        "b": "منم باهاش درس داشتم، پروژه‌اش خیلی سنگین بود",
    },
    {
        "name": "same_topic_opposite_opinion",
        "a": "به نظرم این استاد خیلی خوب توضیح میده",
        "b": "من اصلاً از نحوه تدریس این استاد راضی نبودم",
    },
    {
        "name": "similar_words_different_topic",
        "a": "استاد امروز درباره امتحان صحبت کرد",
        "b": "امتحان استاد فردا برگزار میشه",
    },
    {
        "name": "unrelated",
        "a": "این استاد خیلی سخت نمره میده",
        "b": "امروز هوا خیلی سرد شده",
    },
    {
        "name": "implicit_reference",
        "a": "این استاد پروژه آخر ترم رو خیلی سنگین داده",
        "b": "منم باهاش داشتم، واقعاً وقت زیادی گرفت",
    },
]


criteria = [
    "Completely unrelated; they share no meaningful topic, person, event, experience, or context.",
    "Weakly related; there is only a vague or indirect connection.",
    "Moderately related; they share a general context but their main subjects are different.",
    "Clearly related; both messages are about the same topic, person, event, experience, or context.",
    "Strongly related; both messages directly discuss the same subject, person, event, or experience.",
    "Essentially the same topic; both messages are directly about the same specific subject or event.",
]


instructions = (
    "Evaluate how strongly the two messages are related in topic. "
    "Topic relation means that the messages discuss the same subject, "
    "person, event, experience, problem, or contextual situation. "
    "Do not judge only by shared words or general semantic similarity. "
    "Different opinions about the same subject should still have high "
    "topic relation. Conversely, shared words do not imply topic relation "
    "when the actual subjects are different. "
    "Interpret implicit conversational references such as 'with him', "
    "'me too', 'that professor', or 'this course' when their meaning "
    "can reasonably be inferred from the two messages."
)


headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
}


for case in test_cases:

    state = (
        f"Message A: {case['a']}\n"
        f"Message B: {case['b']}"
    )

    payload = {
        "model": MODEL,
        "state": state,
        "questions": {
            "topic_relation": {
                "type": "score",
                "instructions": instructions,
                "criteria": criteria,
            }
        },
    }

    print("\n" + "=" * 80)
    print(f"CASE: {case['name']}")
    print("-" * 80)
    print(f"A: {case['a']}")
    print(f"B: {case['b']}")

    try:
        response = requests.post(
            API_URL,
            headers=headers,
            data=json.dumps(payload),
            timeout=60,
        )

        print(f"\nSTATUS: {response.status_code}")

        if not response.ok:
            print("ERROR:")
            print(response.text)
            continue

        data = response.json()
        answer = data["answers"]["topic_relation"]

        print("\nRESULT:")
        print(f"Score:      {answer.get('score')}")
        print(f"Confidence: {answer.get('confidence')}")

        print("\nProbabilities:")

        for level, probability in answer.get("probabilities", {}).items():
            print(f"  {level}: {probability:.4f}")

        print("\nCost:")
        print(data.get("usage", {}).get("cost"))

    except Exception as e:
        print("\nREQUEST ERROR:")
        print(type(e).__name__, str(e))
