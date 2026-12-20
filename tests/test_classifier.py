"""Tests for the spam classifier (model-level)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.classifier import SpamClassifier


def test_obvious_spam_is_spam():
    clf = SpamClassifier()
    result = clf.predict(
        "Congratulations! You have won a FREE iPhone. Click here to claim your prize now!"
    )
    assert result["label"] == "spam"
    assert result["spam_probability"] > 0.5


def test_everyday_message_is_ham():
    clf = SpamClassifier()
    result = clf.predict(
        "Hey, are we still meeting for coffee tomorrow at 4? Let me know."
    )
    assert result["label"] == "ham"
    assert result["spam_probability"] < 0.5


def test_explanation_words_present_for_spam():
    clf = SpamClassifier()
    result = clf.predict("You have won $1000 cash prize! Reply WIN to claim your reward today.")
    assert result["label"] == "spam"
    assert len(result["top_spam_words"]) > 0
    assert all("word" in w and "score" in w for w in result["top_spam_words"])


def test_holdout_accuracy_is_reasonable():
    clf = SpamClassifier()
    # Small built-in dataset: expect a strong but not perfect score.
    assert clf.holdout_accuracy >= 0.8


def test_stats_shape():
    clf = SpamClassifier()
    stats = clf.stats()
    assert stats["training_messages"] == 120
    assert stats["spam_examples"] == 60
    assert stats["ham_examples"] == 60
    assert stats["vocabulary_size"] > 100
