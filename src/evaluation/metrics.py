"""Offline catalogue-based metrics; these are proxies, not user relevance labels."""
import numpy as np


def catalogue_metrics(query_index, recommended_indices, similarities, normalized_features, labels, genre_sets):
    rec = np.asarray(recommended_indices, dtype=int)
    sims = np.asarray(similarities, dtype=float)
    if len(rec) == 0:
        return {"genre_precision": float("nan"), "mean_cosine": float("nan"), "diversity": float("nan"), "same_cluster_ratio": float("nan")}
    q_genres = genre_sets[query_index]
    precision = float(np.mean([bool(q_genres & genre_sets[i]) for i in rec]))
    pairwise = normalized_features[rec] @ normalized_features[rec].T
    m = len(rec)
    off_diag = (pairwise.sum() - np.trace(pairwise)) / (m * (m - 1)) if m > 1 else np.nan
    return {"genre_precision": precision, "mean_cosine": float(np.mean(sims)),
            "diversity": float(1 - off_diag) if m > 1 else float("nan"),
            "same_cluster_ratio": float(np.mean(np.asarray(labels)[rec] == labels[query_index]))}
