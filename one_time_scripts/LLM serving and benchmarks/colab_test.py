import requests

# Paste your trycloudflare.com URL here and keep /v1/systemone at the end
COLAB_URL = "https://protocol-identify-bumper-highs.trycloudflare.com/v1/systemone"

payload = {
    "state": {
        "review": "غذا سرد رسید و پیک هم خیلی بداخلاق بود",
        "policy": "Only issue refunds if the food arrived cold or the order was wrong."
    },
    "questions": {
        "sentiment": {
            "type": "choice",
            "instructions": "حس کلی مشتری چیست؟",
            "criteria": {
                "positive": "راضی (Satisfied)",
                "negative": "ناراضی (Dissatisfied)"
            }
        },
        "refund_eligible": {
            "type": "noul",
            "instructions": "According to the policy in the record, does this customer qualify for a refund?"
        },
        "urgency": {
            "type": "score",
            "instructions": "How urgent is this ticket?",
            "criteria": ["can wait", "this week", "today", "immediate"]
        }
    }
}

response = requests.post(COLAB_URL, json=payload, timeout=60)
print(response.json())
