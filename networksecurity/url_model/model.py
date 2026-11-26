"""Features and explanations for the URL model.

Features are TF-IDF weights of character n-grams (1-5) of the site name (e.g. "paypal-login"
from paypal-login.web.app) plus categorical tokens for the suffix (tld=com, tld=web.app) and
whether the suffix is a hosting platform. They are computed by the same code at training and
prediction time, from the URL string alone.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer

from networksecurity.url_model.sites import site_name, site_tokens


class SiteVectorizer(BaseEstimator, TransformerMixin):
    def __init__(self, ngram_range: tuple[int, int] = (1, 5), min_df: int = 3):
        self.ngram_range = ngram_range
        self.min_df = min_df

    def fit(self, X, y=None):
        X = list(X)
        self.name_vec_ = TfidfVectorizer(analyzer="char_wb", ngram_range=tuple(self.ngram_range),
                                         min_df=self.min_df, sublinear_tf=True, lowercase=True,
                                         preprocessor=site_name)
        self.token_vec_ = TfidfVectorizer(analyzer=site_tokens, min_df=self.min_df)
        self.name_vec_.fit(X)
        self.token_vec_.fit(X)
        return self

    def transform(self, X):
        X = list(X)
        return sp.hstack([self.name_vec_.transform(X), self.token_vec_.transform(X)]).tocsr()

    def get_feature_names_out(self, input_features=None):
        names = [f"name contains '{g}'" for g in self.name_vec_.get_feature_names_out()]
        return np.array(names + [str(t) for t in self.token_vec_.get_feature_names_out()], dtype=object)


def feature_weights(classifier) -> np.ndarray | None:
    """Per-feature weight towards phishing, for linear models and naive Bayes."""
    if hasattr(classifier, "coef_"):
        return np.asarray(classifier.coef_).ravel()
    if hasattr(classifier, "feature_log_prob_"):
        return classifier.feature_log_prob_[1] - classifier.feature_log_prob_[0]
    return None


def explain_site(pipeline, site: str, top: int = 6) -> dict[str, Any]:
    """Contribution of each present feature = feature value x model weight (log-odds units).

    The calibrated probability is a monotonic function of the base model's score, so the
    direction of every contribution carries over to the displayed probability.
    """
    vec, clf = pipeline.named_steps["vec"], pipeline.named_steps["clf"]
    weights = feature_weights(clf)
    if weights is None:
        return {"available": False, "contributions": [], "top_phishing": [], "top_legitimate": []}
    x = vec.transform([site]).tocoo()
    names = vec.get_feature_names_out()
    contrib = [{"feature": str(names[j]), "contribution": round(float(v * weights[j]), 4)}
               for j, v in zip(x.col, x.data)]
    contrib.sort(key=lambda c: c["contribution"], reverse=True)
    return {
        "available": True,
        "units": "log-odds (before calibration)",
        "top_phishing": [c for c in contrib if c["contribution"] > 0][:top],
        "top_legitimate": sorted([c for c in contrib if c["contribution"] < 0],
                                 key=lambda c: c["contribution"])[:top],
        "n_features": len(contrib),
    }
