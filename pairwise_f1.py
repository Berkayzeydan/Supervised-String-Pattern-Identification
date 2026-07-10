from itertools import combinations
from collections import Counter

from itertools import combinations


def pairwise_f1_score(true_clusters, pred_clusters, n=300):
    """
    Computes the pairwise F1 score between two clusterings.

    Predicted clusters must be a list of lists containing indices from
    0 to n - 1. Each index may appear in at most one cluster.

    Missing indices are added as singleton clusters.
    Duplicate or invalid indices cause all metrics to return 0.
    """
    if not isinstance(pred_clusters, list):
        return 0.0, 0.0, 0.0

    normalized_pred_clusters = []
    seen_indices = set()

    for cluster in pred_clusters:
        if not isinstance(cluster, list):
            return 0.0, 0.0, 0.0

        normalized_cluster = []

        for index in cluster:
            if (
                not isinstance(index, int)
                or isinstance(index, bool)
                or index < 0
                or index >= n
            ):
                return 0.0, 0.0, 0.0

            # Duplicate within the same cluster or across different clusters.
            if index in seen_indices:
                return 0.0, 0.0, 0.0

            seen_indices.add(index)
            normalized_cluster.append(index)

        # Empty clusters have no effect, so omit them.
        if normalized_cluster:
            normalized_pred_clusters.append(normalized_cluster)

    # Add every missing index as its own singleton cluster.
    missing_indices = set(range(n)) - seen_indices
    normalized_pred_clusters.extend([[index] for index in missing_indices])

    def get_pairs(clusters):
        pairs = set()

        for cluster in clusters:
            for i, j in combinations(sorted(cluster), 2):
                pairs.add((i, j))

        return pairs

    true_pairs = get_pairs(true_clusters)
    pred_pairs = get_pairs(normalized_pred_clusters)

    tp = len(true_pairs & pred_pairs)
    fp = len(pred_pairs - true_pairs)
    fn = len(true_pairs - pred_pairs)

    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    return f1, precision, recall