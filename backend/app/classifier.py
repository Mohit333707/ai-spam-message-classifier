"""Spam classifier: TF-IDF features + Multinomial Naive Bayes.

The model is trained on the small built-in dataset in training_data.py
when the module loads. ``explain`` returns the words that pushed the
score most towards spam, so users can see *why* a message was flagged.
"""

import math

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from .training_data import MESSAGES


class SpamClassifier:
    def __init__(self):
        texts = [text for _, text in MESSAGES]
        labels = [1 if label == "spam" else 0 for label, _ in MESSAGES]
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
            max_features=2000,
        )
        # Hold-out split (stratified, fixed seed) for an honest accuracy
        # number. The shipped model is then trained on ALL the data.
        x_train, x_test, y_train, y_test = train_test_split(
            texts, labels, test_size=0.25, random_state=42, stratify=labels
        )
        x_train_vec = self.vectorizer.fit_transform(x_train)
        probe = MultinomialNB(alpha=0.5)
        probe.fit(x_train_vec, y_train)
        self.holdout_accuracy = float(
            accuracy_score(y_test, probe.predict(self.vectorizer.transform(x_test)))
        )

        full_vec = self.vectorizer.transform(texts)
        self.model = MultinomialNB(alpha=0.5)
        self.model.fit(full_vec, labels)
        self.n_spam = sum(labels)
        self.n_ham = len(labels) - self.n_spam
        self.feature_names = list(self.vectorizer.get_feature_names_out())
        # log P(word | spam) - log P(word | ham): positive = spam signal.
        self._log_odds = (
            self.model.feature_log_prob_[1] - self.model.feature_log_prob_[0]
        )

    def predict(self, text):
        """Return label, spam probability and the top spam-indicative words."""
        vec = self.vectorizer.transform([text])
        proba = self.model.predict_proba(vec)[0]
        spam_prob = float(proba[1])
        label = "spam" if spam_prob >= 0.5 else "ham"
        words = []
        row = vec.toarray()[0]
        for idx in row.nonzero()[0]:
            score = float(row[idx] * self._log_odds[idx])
            if score > 0:
                words.append({"word": self.feature_names[idx], "score": round(score, 3)})
        words.sort(key=lambda w: w["score"], reverse=True)
        return {
            "label": label,
            "spam_probability": round(spam_prob, 4),
            "confidence": round(max(spam_prob, 1 - spam_prob), 4),
            "top_spam_words": words[:5],
        }

    def stats(self):
        return {
            "model": "TF-IDF + Multinomial Naive Bayes",
            "training_messages": len(MESSAGES),
            "spam_examples": self.n_spam,
            "ham_examples": self.n_ham,
            "vocabulary_size": len(self.feature_names),
            "holdout_accuracy": round(self.holdout_accuracy, 4),
            "holdout_note": "Accuracy on a 25% stratified hold-out split "
            "(30 messages). Small built-in dataset: treat the number as a "
            "sanity check, not a production benchmark.",
        }
