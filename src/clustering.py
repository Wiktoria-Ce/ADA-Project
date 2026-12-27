# AI use: written by Claude (Anthropic), 9 Dec 2026.
# My request: K-means, Ward and PCA helpers for my scenarios.
# Details: docs/AI_USE.txt.
"""Functions I reuse in my clustering notebook (06)."""
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

SEED = 42      # fixed random state, so every run gives the same result


def kmeans(Z, k, seed=SEED):
    """K-means labels with 50 random starts (the best start is kept)."""
    model = KMeans(n_clusters=k, n_init=50, random_state=seed)
    return model.fit_predict(Z)


def ward(Z, k):
    """Ward hierarchical clustering labels."""
    model = AgglomerativeClustering(n_clusters=k, linkage='ward')
    return model.fit_predict(Z)


def number_by(labels, values):
    """Renumber clusters 1, 2, 3, ... from the highest to the lowest mean.

    The numbers K-means gives are arbitrary. If I always number the
    clusters by mean purchasing power, cluster 1 is always the richest
    group and I can compare different runs directly.
    """
    means = pd.Series(values).groupby(np.asarray(labels)).mean()
    order = means.sort_values(ascending=False).index
    new_number = {old: new for new, old in enumerate(order, start=1)}
    return np.array([new_number[label] for label in labels])


def compare_k(Z, ks=range(2, 7)):
    """Criteria I use to choose the number of clusters."""
    rows = []
    for k in ks:
        model = KMeans(n_clusters=k, n_init=50, random_state=SEED).fit(Z)
        labels = model.labels_

        # Run again with 10 other random states. ARI = 1 means that
        # every run gives exactly the same clusters.
        reruns = [kmeans(Z, k, seed) for seed in range(10)]
        stability = np.mean([adjusted_rand_score(labels, r)
                             for r in reruns])

        rows.append({
            'k': k,
            'inertia': model.inertia_,
            'silhouette': silhouette_score(Z, labels),
            'smallest_cluster': np.bincount(labels).min(),
            'stability': stability,
            'agreement_with_ward': adjusted_rand_score(labels, ward(Z, k)),
        })
    return pd.DataFrame(rows).set_index('k')
