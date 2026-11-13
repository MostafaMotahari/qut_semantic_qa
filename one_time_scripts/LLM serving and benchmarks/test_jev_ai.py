import requests
import time
from typing import Any


API_URL = "https://jev-ai.net/api/openjev/decide"


# ============================================================
# Configuration
# ============================================================

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64; rv:150.0) "
    "Gecko/20100101 Firefox/150.0"
)

QUESTION = (
    "Evaluate how strongly the two messages are related in topic. "
    "Topic relation means that the messages discuss the same subject, "
    "person, event, experience, problem, or contextual situation. "
    "Do not judge only by shared words or general semantic similarity. "
    "Different opinions about the same subject shoul"
)

OPTIONS = [
    "Completely unrelated; they share no meaningful topic, person, event, experience,",
    "Weakly related; there is only a vague or indirect connection.",
    "Moderately related; they share a general context but their main subjects are dif",
    "Clearly related; both messages are about the same topic, person, event, experien",
    "Strongly related; both messages directly discuss the same subject, person, event",
    "Essentially the same topic; both messages are directly about the same specific s",
]


# ============================================================
# Session
# ============================================================

session = requests.Session()

session.headers.update({
    "User-Agent": USER_AGENT,
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://jev-ai.net/",
    "Content-Type": "application/json",
    "Origin": "https://jev-ai.net",
})


# ============================================================
# Cookies
# ============================================================
#
# Cookieهای واقعی خودت را اینجا قرار بده.
#
# مخصوصاً:
# __Secure-better-auth.session_token
#
# این token را در GitHub یا جای عمومی قرار نده.
# ============================================================

session.cookies.update({
    "PARAGLIDE_LOCALE": "en",

    "_ga_3K9Y7BLFX5": "YOUR_GA_COOKIE",
    "_ga": "YOUR_GA_COOKIE",

    "g_state": "YOUR_G_STATE",

    "__Secure-better-auth.session_token": "YOUR_SESSION_TOKEN",
})


# ============================================================
# API function
# ============================================================

def score(a: str, b: str) -> dict[str, Any]:
    """
    Send two messages to the JEV API and return the score data.
    """

    payload = {
        "type": "score",

        # مهم:
        # همین format را نگه می‌داریم.
        "state": (
            f"A: {a}\n"
            f"B: {b}"
        ),

        "question": QUESTION,

        "options": OPTIONS,
    }

    response = session.post(
        API_URL,
        json=payload,
        timeout=60,
    )

    # اگر HTTP error باشد، متن server را هم نمایش می‌دهیم.
    if not response.ok:
        raise RuntimeError(
            f"HTTP {response.status_code}: {response.text}"
        )

    try:
        body = response.json()
    except ValueError:
        raise RuntimeError(
            f"Server returned non-JSON response:\n{response.text}"
        )

    # ساختار مورد انتظار:
    #
    # {
    #     "data": {
    #         "decisionIndex": ...,
    #         "score": ...,
    #         "confidence": ...,
    #         "probabilities": [...]
    #     }
    # }
    if "data" not in body:
        raise RuntimeError(
            f"Unexpected API response:\n{body}"
        )

    return body["data"]


# ============================================================
# Pretty printer
# ============================================================

def print_result(
    name: str,
    a: str,
    b: str,
    result: dict[str, Any],
) -> None:

    print()
    print("=" * 80)
    print(f"CASE: {name}")
    print("=" * 80)

    print(f"A: {a}")
    print(f"B: {b}")

    print()
    print("Decision index:", result.get("decisionIndex"))
    print("Score:", result.get("score"))
    print("Confidence:", result.get("confidence"))

    probabilities = result.get("probabilities")

    if probabilities:
        print()
        print("Probabilities:")

        for index, probability in enumerate(probabilities):
            try:
                print(f"  [{index}] {float(probability):.6f}")
            except (TypeError, ValueError):
                print(f"  [{index}] {probability}")


# ============================================================
# Test cases
# ============================================================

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


# ============================================================
# Run tests
# ============================================================

for case in test_cases:

    try:
        result = score(
            case["a"],
            case["b"],
        )

        print_result(
            name=case["name"],
            a=case["a"],
            b=case["b"],
            result=result,
        )

    except Exception as exc:

        print()
        print("=" * 80)
        print(f"CASE: {case['name']}")
        print("=" * 80)

        print("ERROR:")
        print(type(exc).__name__)
        print(str(exc))

    # کمی فاصله بین requestها
    time.sleep(0.5)
