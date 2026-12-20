# AI Spam Message Classifier

Paste any SMS, email or chat message and find out if it is spam or a real
message, with the words that gave it away.

**Live model:** TF-IDF (1–2 word grams) + Multinomial Naive Bayes, trained on
a built-in dataset of 120 hand-labelled messages (60 spam / 60 ham).

**Hold-out accuracy: 93.3%** on a 25% stratified hold-out split (30 messages).
That number is a sanity check on a small built-in dataset, not a production
benchmark. To use it seriously, retrain on a larger dataset such as the SMS
Spam Collection.

## Features

- Single-message classification with spam probability and confidence
- Explainability: the top words that pushed the score towards spam
- Batch classification: up to 20 messages in one request
- Model stats endpoint (dataset size, vocabulary, hold-out accuracy)
- Clean dark-mode frontend served by the same backend

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --app-dir backend --reload
```

Open http://127.0.0.1:8000

## API

| Endpoint | Method | Description |
| --- | --- | --- |
| `/api/health` | GET | Health check |
| `/api/stats` | GET | Model and dataset info |
| `/api/classify` | POST | `{"text": "..."}` → label, spam probability, top spam words |
| `/api/classify-batch` | POST | `{"texts": ["...", "..."]}` → results + spam count |

Example:

```bash
curl -X POST http://127.0.0.1:8000/api/classify \
  -H "Content-Type: application/json" \
  -d '{"text": "Congratulations! You have won a FREE iPhone. Click here to claim your prize now!"}'
```

```json
{
  "text": "Congratulations! You have won a FREE iPhone. Click here to claim your prize now!",
  "label": "spam",
  "spam_probability": 0.9331,
  "confidence": 0.9331,
  "top_spam_words": [
    {"word": "claim", "score": 0.34},
    {"word": "click", "score": 0.321},
    {"word": "won", "score": 0.298}
  ]
}
```

## Tests

```bash
python -m pytest tests/ -q
```

12 tests: classifier behaviour, explainability, API endpoints and the frontend.

## Project structure

```
ai-spam-message-classifier/
├── backend/app/
│   ├── main.py            # FastAPI app + endpoints
│   ├── classifier.py      # TF-IDF + Naive Bayes model
│   └── training_data.py   # 120 labelled messages (60 spam / 60 ham)
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── app.js
├── examples/
│   └── example_messages.json
├── tests/
│   ├── test_api.py
│   └── test_classifier.py
├── requirements.txt
└── README.md
```

## How it works

1. Text is lowercased and turned into TF-IDF features (single words and
   word pairs, English stop words removed).
2. Multinomial Naive Bayes learns P(word | spam) vs P(word | ham).
3. For a new message, the model returns P(spam). Words with a high
   log-odds × TF-IDF score are shown as the explanation.

## License

MIT
