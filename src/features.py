from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion


def make_vectorizer(kind: str, cls_cfg: dict[str, Any]):
    w_ng = tuple(cls_cfg.get("word_ngram", [1, 2]))
    c_ng = tuple(cls_cfg.get("char_ngram", [3, 5]))
    min_df = int(cls_cfg.get("min_df", 2))
    sub_tf = bool(cls_cfg.get("sublinear_tf", True))

    if kind in ("word_lr", "mnb"):
        return TfidfVectorizer(ngram_range=w_ng, min_df=min_df, sublinear_tf=sub_tf)
    if kind == "char_lr":
        return TfidfVectorizer(analyzer="char_wb", ngram_range=c_ng, min_df=min_df, sublinear_tf=sub_tf)
    if kind == "word_char_svm":
        return FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=w_ng, min_df=min_df, sublinear_tf=sub_tf)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=c_ng, min_df=min_df, sublinear_tf=sub_tf)),
        ])
    raise ValueError(f"Unknown vectorizer kind: {kind}")


def stylometric_features(series: pd.Series) -> np.ndarray:
    feats = []
    for s in series.fillna("").astype(str):
        excl = s.count("!") + s.count("！")
        quest = s.count("?") + s.count("؟")
        dots = s.count("...") + s.count("…")
        emoji_cnt = sum(1 for ch in s if ord(ch) > 0x1F300)
        repeat_chars = sum(1 for i in range(2, len(s)) if s[i] == s[i - 1] == s[i - 2])
        feats.append([len(s), len(s.split()), excl, quest, dots, emoji_cnt, repeat_chars])
    return np.array(feats, dtype=np.float32)
