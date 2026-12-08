"""Tests for baseline features and metrics."""
import numpy as np

from src.features.event_mapping import EventVocab
from src.models.baseline import (
    build_count_matrix,
    build_tfidf_text,
    evaluate_predictions,
    evaluate_scores,
)


def _vocab():
    vocab = EventVocab()
    for e in ("E1", "E2", "E3"):
        vocab.add(e)
    return vocab


class TestFeatures:
    def test_count_matrix_shape_and_values(self):
        vocab = _vocab()
        events = [["E1", "E1", "E2"], ["E3"], ["E2", "E3", "E3", "E3"]]
        X = build_count_matrix(events, vocab)
        assert X.shape == (3, vocab.size)  # includes PAD + UNK columns
        e1, e2, e3 = (vocab.encode([e])[0] for e in ("E1", "E2", "E3"))
        assert X[0, e1] == 2 and X[0, e2] == 1 and X[0, e3] == 0
        assert X[2, e3] == 3
        assert X[:, 0].sum() == 0  # PAD column never used

    def test_tfidf_text(self):
        assert build_tfidf_text(["E1", "E2", "E1"]) == "E1 E2 E1"


class TestMetrics:
    def test_perfect_separation(self):
        y = np.array([0, 0, 0, 1, 1])
        scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
        m = evaluate_scores(y, scores, threshold=0.5)
        assert m["precision"] == 1.0
        assert m["recall"] == 1.0
        assert m["f1"] == 1.0
        assert m["pr_auc"] == 1.0
        assert m["confusion_matrix"] == [[3, 0], [0, 2]]

    def test_threshold_changes_predictions(self):
        y = np.array([0, 1, 0, 1])
        scores = np.array([0.2, 0.6, 0.4, 0.8])
        low = evaluate_scores(y, scores, threshold=0.1)
        high = evaluate_scores(y, scores, threshold=0.7)
        assert low["recall"] == 1.0
        assert high["recall"] == 0.5
        assert high["precision"] == 1.0

    def test_metrics_keys(self):
        y = np.array([0, 1, 0, 1, 0, 1])
        scores = np.linspace(0.1, 0.9, 6)
        m = evaluate_predictions(y, scores)
        for key in ("precision", "recall", "f1", "pr_auc", "roc_auc", "confusion_matrix"):
            assert key in m


class TestBaselineModelsSmoke:
    def test_isolation_forest_separates_shifted_counts(self):
        rng = np.random.default_rng(0)
        n_normal, n_anom = 600, 60
        X_normal = rng.poisson(1.0, size=(n_normal, 10)).astype(np.float32)
        X_anom = rng.poisson(10.0, size=(n_anom, 10)).astype(np.float32)

        from sklearn.ensemble import IsolationForest

        model = IsolationForest(n_estimators=100, random_state=42).fit(X_normal)
        scores = -model.score_samples(np.vstack([X_normal, X_anom]))
        y = np.r_[np.zeros(n_normal), np.ones(n_anom)]
        threshold = np.percentile(scores[:n_normal], 99)
        m = evaluate_scores(y, scores, threshold)
        assert m["f1"] > 0.85, m

    def test_tfidf_logreg_learns_event_patterns(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline

        normal = ["E1 E2 E3"] * 50
        anomalous = ["E9 E9 E9"] * 10
        texts = normal + anomalous
        y = np.array([0] * 50 + [1] * 10)

        pipe = Pipeline(
            [
                ("tfidf", TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 2))),
                ("clf", LogisticRegression(max_iter=200, class_weight="balanced")),
            ]
        )
        pipe.fit(texts, y)
        probs = pipe.predict_proba(["E9 E9 E9", "E1 E2 E3"])[:, 1]
        assert probs[0] > 0.5 > probs[1]
