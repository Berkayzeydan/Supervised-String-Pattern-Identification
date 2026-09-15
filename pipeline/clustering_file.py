import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import precision_score, recall_score, f1_score
import pandas as pd

def get_all_ids(supervision_pairs, prediction_pairs, left_col, right_col):
    return set(
        list(supervision_pairs[left_col])
        + list(supervision_pairs[right_col])
        + list(prediction_pairs[left_col])
        + list(prediction_pairs[right_col])
    )



def agglomerative_from_pair_probs(
    supervision_pairs,
    prediction_pairs,
    left_col="left_index",
    right_col="right_index",
    proba_col="pred_proba_1",
    label_col="label",
    threshold=0.5,
    supervised_pos_distance=0.0,
    supervised_neg_distance=1.0,
):
    """
    Soft supervised agglomerative clustering.

    prediction_pairs:
        Uses model probability:
            distance = 1 - P(label == 1)

    supervision_pairs:
        Uses known labels:
            label 1 -> supervised_pos_distance
            label 0 -> supervised_neg_distance

    These are distances in the HAC matrix, not explicit hard constraints.
    """

    all_ids = sorted(get_all_ids(
        supervision_pairs,
        prediction_pairs,
        left_col,
        right_col,
    ))

    id_to_pos = {id_: pos for pos, id_ in enumerate(all_ids)}

    n = len(all_ids)
    D = np.ones((n, n), dtype=float)
    np.fill_diagonal(D, 0.0)

    # 1. Add model-predicted distances for non-supervised pairs
    for left, right, proba in prediction_pairs[
        [left_col, right_col, proba_col]
    ].itertuples(index=False):
        i = id_to_pos[int(left)]
        j = id_to_pos[int(right)]

        D[i, j] = D[j, i] = 1.0 - float(proba)

    # 2. Add supervised distances for supervised pairs
    # This makes supervision part of the distance matrix,
    # but does not enforce it as a hard constraint.
    for left, right, label in supervision_pairs[
        [left_col, right_col, label_col]
    ].itertuples(index=False):
        i = id_to_pos[int(left)]
        j = id_to_pos[int(right)]

        if int(label) == 1:
            D[i, j] = D[j, i] = supervised_pos_distance
        else:
            D[i, j] = D[j, i] = supervised_neg_distance

    labels = AgglomerativeClustering(
        metric="precomputed",
        linkage="average",
        distance_threshold=threshold,
        n_clusters=None,
    ).fit_predict(D)

    clusters = {}
    for pos, cluster_label in enumerate(labels):
        original_id = all_ids[pos]
        clusters.setdefault(cluster_label, []).append(original_id)

    return list(clusters.values())

class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        if x not in self.parent:
            self.parent[x] = x
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x, y):
        self.parent[self.find(x)] = self.find(y)

    def connected(self, x, y):
        return self.find(x) == self.find(y)


def constrained_merge_clusters(
    supervision_pairs,
    prediction_pairs,
    left_col="left_index",
    right_col="right_index",
    label_col="label"
):
    

    uf = UnionFind()
    cannot_link = set()

    # Enforce must-link and cannot-link from supervision pairs
    for _, row in supervision_pairs.iterrows():
        a, b, label = row[left_col], row[right_col], row[label_col]
        if label == 1:
            uf.union(a, b)
        else:
            cannot_link.add(frozenset([a, b]))

    # Merge prediction pairs labeled 1 if not contradicting cannot-link
    for _, row in prediction_pairs.iterrows():
        a, b = row[left_col], row[right_col]
        if row[label_col] == 1:
            # Check if merging would violate any cannot-link
            if not any(
                frozenset([uf.find(a), uf.find(b)]) == frozenset([uf.find(x), uf.find(y)])
                for (x, y) in [tuple(cl) for cl in cannot_link]
            ):
                uf.union(a, b)

    # Build clusters
    clusters = {}
    for idx in get_all_ids(supervision_pairs, prediction_pairs, left_col, right_col):
        root = uf.find(idx)
        if root not in clusters:
            clusters[root] = []

        clusters[root].append(idx)

    return list(clusters.values())

# New clustering algorithm: merges only if no cannot-link in supervision or prediction pairs
def strict_constrained_merge_clusters(
    supervision_pairs,
    prediction_pairs,
    left_col="left_index",
    right_col="right_index",
    label_col="label"
):
    uf = UnionFind()
    cannot_link = set()

    # Add supervision pairs
    for _, row in supervision_pairs.iterrows():
        a, b, label = row[left_col], row[right_col], row[label_col]

        if label == 1:
            uf.union(a, b)
        else:
            cannot_link.add(frozenset([a, b]))

    # Add predicted cannot-links only if they do not contradict supervised must-links
    for _, row in prediction_pairs.iterrows():
        a, b, label = row[left_col], row[right_col], row[label_col]

        if label == 0 and not uf.connected(a, b):
            cannot_link.add(frozenset([a, b]))

    def violates_cannot_link(a, b):
        root_a = uf.find(a)
        root_b = uf.find(b)

        if root_a == root_b:
            return False

        for cl in cannot_link:
            x, y = tuple(cl)
            root_x = uf.find(x)
            root_y = uf.find(y)

            if {root_a, root_b} == {root_x, root_y}:
                return True

        return False

    # Merge predicted positive pairs only if cluster-level cannot-link is not violated
    for _, row in prediction_pairs.iterrows():
        a, b, label = row[left_col], row[right_col], row[label_col]

        if label == 1:
            if not violates_cannot_link(a, b):
                uf.union(a, b)

    # Build clusters
    all_ids = get_all_ids(supervision_pairs, prediction_pairs, left_col, right_col)

    clusters = {}
    for idx in all_ids:
        root = uf.find(idx)
        clusters.setdefault(root, []).append(idx)

    return list(clusters.values())



def pairwise_f1_from_test_pairs(
    pred_clusters,
    test_df,
    left_col="left_index",
    right_col="right_index",
    label_col="label",
):
    # map each index -> predicted cluster id
    pred_cluster_map = {}

    for cluster_id, cluster in enumerate(pred_clusters):
        for idx in cluster:
            pred_cluster_map[idx] = cluster_id

    y_true = []
    y_pred = []

    for _, row in test_df.iterrows():

        a = row[left_col]
        b = row[right_col]

        # ground truth
        y_true.append(row[label_col])

        # predicted from clustering
        pred_same_cluster = (
            pred_cluster_map.get(a, -1)
            == pred_cluster_map.get(b, -2)
        )

        y_pred.append(int(pred_same_cluster))

    return {
        "pairwise_precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "pairwise_recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "pairwise_f1": f1_score(
            y_true, y_pred, zero_division=0
        ),
    }


def merge_would_violate_cannot_link(uf, a, b, cannot_link):
    """
    Check whether merging the clusters containing a and b would violate
    any currently active cannot-link constraint.
    """
    root_a = uf.find(a)
    root_b = uf.find(b)

    if root_a == root_b:
        return False

    for pair in cannot_link:
        x, y = tuple(pair)

        root_x = uf.find(x)
        root_y = uf.find(y)

        if (
            (root_x == root_a and root_y == root_b)
            or (root_x == root_b and root_y == root_a)
        ):
            return True

    return False

        
def constrained_agglomerative_merge_clusters(
    supervision_pairs,
    prediction_pairs,
    left_col="left_index",
    right_col="right_index",
    label_col="label",
    proba_col="pred_proba_1",
    prioritize_ones=True,
):
    """
    Process constraints in this order:

    1. All supervised must-links.
    2. All supervised cannot-links.
    3. Predictions from highest to lowest confidence.
    4. For equal confidence, use prioritize_ones as the tie-breaker.

    Each prediction must be consistent with supervision and all previously
    accepted higher-confidence predictions.
    """
    uf = UnionFind()
    cannot_link = set()

    pair_columns = [left_col, right_col, label_col]

    # ---------------------------------------------------------------
    # Step 1: Apply all supervised must-links first
    # ---------------------------------------------------------------
    for a, b, label in supervision_pairs[
        pair_columns
    ].itertuples(index=False, name=None):
        if label == 1:
            uf.union(a, b)

    # ---------------------------------------------------------------
    # Step 2: Apply supervised cannot-links
    # ---------------------------------------------------------------
    for a, b, label in supervision_pairs[
        pair_columns
    ].itertuples(index=False, name=None):
        if label != 0:
            continue
        

        cannot_link.add(frozenset((a, b)))

    # ---------------------------------------------------------------
    # Step 3: Order predictions
    # ---------------------------------------------------------------
    ordered_pairs = prediction_pairs.copy()

    # Confidence in the predicted class:
    # label 1 -> P(1)
    # label 0 -> P(0) = 1 - P(1)
    ordered_pairs["_confidence"] = np.where(
        ordered_pairs[label_col].eq(1),
        ordered_pairs[proba_col],
        1.0 - ordered_pairs[proba_col],
    )

    preferred_label = 1 if prioritize_ones else 0

    # This field is only a secondary sorting key.
    ordered_pairs["_tie_priority"] = (
        ordered_pairs[label_col] != preferred_label
    ).astype(int)

    ordered_pairs = ordered_pairs.sort_values(
        by=["_confidence", "_tie_priority"],
        ascending=[False, True],
        kind="mergesort",
    )

    # ---------------------------------------------------------------
    # Step 4: Accept predictions only when consistent with the current
    # constraint state
    # ---------------------------------------------------------------
    for a, b, label in ordered_pairs[
        pair_columns
    ].itertuples(index=False, name=None):

        if label == 1:
            # Reject this predicted must-link if it contradicts:
            # - supervised cannot-links, or
            # - accepted higher-confidence predicted cannot-links.
            if merge_would_violate_cannot_link(
                uf,
                a,
                b,
                cannot_link,
            ):
                continue

            # Once accepted, lower-confidence negative predictions cannot
            # split this cluster.
            uf.union(a, b)

        else:
            # Reject this predicted cannot-link if it contradicts:
            # - supervised must-links, or
            # - accepted higher-confidence predicted must-links.
            if uf.connected(a, b):
                continue

            # Once accepted, lower-confidence positive predictions cannot
            # merge these two current clusters.
            cannot_link.add(frozenset((a, b)))

    # ---------------------------------------------------------------
    # Step 5: Build final clusters
    # ---------------------------------------------------------------
    all_ids = get_all_ids(
        supervision_pairs,
        prediction_pairs,
        left_col,
        right_col,
    )

    clusters = {}

    for idx in all_ids:
        root = uf.find(idx)
        clusters.setdefault(root, []).append(idx)

    return list(clusters.values())