from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from time import perf_counter
from typing import Any, Callable, Literal

import pandas as pd

from sklearn.naive_bayes import GaussianNB

import Topei
import Prompts
import tag_list_sim
import clustering_file


TEXT_COL = "0"
META_COLS = ("idx1", "idx2", "str1", "str2")
LABEL_COL = "label"
NON_FEATURE_COLS = (*META_COLS, LABEL_COL)

MODEL_NAME = "gpt-5-mini"
REASONING_EFFORT = "low"
TAG_BATCH_SIZE = 10
MAX_COMPLETION_TOKENS = 400

PairFeatureFn = Callable[[dict[str, Any], dict[str, Any]], Any]
DfTransform = Callable[[Any], Any]
ModelFactory = Callable[[], Any]
ClusteringMode = Literal["prob", "constrained", "strict"]


@dataclass(frozen=True)
class PairFeature:
    name: str
    fn: PairFeatureFn


@dataclass(frozen=True)
class DomainConfig:
    preprocessors: tuple[DfTransform, ...]
    features: tuple[PairFeature, ...]
    model_factory: ModelFactory
    clustering: ClusteringMode
    use_schema_tags: bool = True
    add_gliner_tags: bool = False
    add_flair_tags: bool = False


def add_column(name: str, source: str, fn: Callable[..., Any], **kwargs: Any) -> DfTransform:
    """Build one derived DataFrame column from another column."""
    def _transform(df):
        df[name] = df[source].apply(lambda value: fn(value, **kwargs))
        return df

    return _transform


# -----------------------------
# Preprocessing
# -----------------------------

SEPS = add_column("seps", TEXT_COL, Topei.separators_of_symbol)
SEPS_BIGRAM = add_column("seps_bigram", "seps", Topei.get_ngrams, n=2)
COMP_TRIGRAM = add_column("comp_topei_trigram", TEXT_COL, Topei.get_compress_trigrams)


def _apply_preprocessors(df, preprocessors: tuple[DfTransform, ...]):
    for transform in preprocessors:
        df = transform(df)
    return df


async def _maybe_discover_and_tag(df, supervision_pairs, config: DomainConfig):
    """Discover schema tags and add tag_list using Prompts, unless disabled."""
    if not config.use_schema_tags:
        return df, {}, {}

    tags, schema_usage = Prompts.discover_schema(
        supervision_pairs=supervision_pairs,
        strings_df=df,
        model_name=MODEL_NAME,
        reasoning_effort=REASONING_EFFORT,
    )
    print(f"Discovered tags: {tags}")

    df, tag_usage = await Prompts.process_full_dataframe(
        df=df,
        tag_list=tags,
        batch_size=TAG_BATCH_SIZE,
        model_name=MODEL_NAME,
        max_completion_tokens=MAX_COMPLETION_TOKENS,
        reasoning_effort=REASONING_EFFORT,
    )
    return df, schema_usage, tag_usage


# -----------------------------
# Feature helpers
# -----------------------------





def jaccard(name: str, column: str) -> PairFeature:
    return PairFeature(
        name,
        lambda left, right: Topei.get_jaccard_similarity(left[column], right[column]),
    )


def exact(name: str, column: str) -> PairFeature:
    return PairFeature(
        name,
        lambda left, right: tag_list_sim.exact_match(left[column], right[column]),
    )


def lcs(name: str, column: str) -> PairFeature:
    return PairFeature(
        name,
        lambda left, right: tag_list_sim.lcs_similarity(left[column], right[column]),
    )


# -----------------------------
# Pairwise frame building
# -----------------------------

def _supervision_lookup(supervision_pairs) -> dict[tuple[int, int], int]:
    return {
        tuple(sorted((int(row.idx1), int(row.idx2)))): int(row.label)
        for row in supervision_pairs.itertuples(index=False)
    }


def _build_pairwise_frames(df, supervision_pairs, features: tuple[PairFeature, ...]):
    lookup = _supervision_lookup(supervision_pairs)
    records = df.to_dict("records")
    prediction_rows: list[dict[str, Any]] = []
    supervision_rows: list[dict[str, Any]] = []

    for idx1, idx2 in combinations(range(len(records)), 2):
        left, right = records[idx1], records[idx2]
        row = {
            "idx1": idx1,
            "idx2": idx2,
            "str1": left[TEXT_COL],
            "str2": right[TEXT_COL],
            **{feature.name: feature.fn(left, right) for feature in features},
        }

        pair_key = (idx1, idx2)
        if pair_key in lookup:
            supervision_rows.append({**row, LABEL_COL: lookup[pair_key]})
        else:
            prediction_rows.append(row)

    return pd.DataFrame(prediction_rows), pd.DataFrame(supervision_rows)


def _feature_columns(pairwise_df) -> list[str]:
    return [column for column in pairwise_df.columns if column not in NON_FEATURE_COLS]


def _add_predictions(model, prediction_df, feature_cols: list[str]):
    if prediction_df.empty:
        prediction_df[LABEL_COL] = pd.Series(dtype="int64")
        if hasattr(model, "predict_proba"):
            prediction_df["pred_proba"] = pd.Series(dtype="float64")
        return prediction_df

    X_pred = prediction_df[feature_cols]
    probs = model.predict_proba(X_pred)
    classes = list(model.classes_)

    prediction_df["pred_proba"] = probs[:, classes.index(1)]
    prediction_df[LABEL_COL] = (prediction_df["pred_proba"] >= 0.5).astype(int)
    return prediction_df


def _fit_and_predict(config: DomainConfig, prediction_df, supervision_pairwise_df):
    if supervision_pairwise_df.empty:
        raise ValueError("No supervised pairs were found. At least one labeled pair is required.")

    if supervision_pairwise_df[LABEL_COL].nunique() < 2:
        raise ValueError("Training needs both positive and negative supervised labels.")

    feature_cols = _feature_columns(supervision_pairwise_df)
    model = config.model_factory()
    model.fit(supervision_pairwise_df[feature_cols], supervision_pairwise_df[LABEL_COL])
    return _add_predictions(model, prediction_df, feature_cols)


# -----------------------------
# Model and strict clustering
# -----------------------------

def simple_gaussian_nb():
        return GaussianNB(var_smoothing=1e-6)


def _cluster(config: DomainConfig, supervision_pairs, prediction_df):
    
    return clustering_file.constrained_agglomerative_merge_clusters(
        supervision_pairs,
        prediction_df,
        left_col="idx1",
        right_col="idx2",
        label_col="label",
        proba_col="pred_proba",
        prioritize_ones=True,
    )


SIMPLE_CONFIG = DomainConfig(
    preprocessors=(
        SEPS,
        SEPS_BIGRAM,
        COMP_TRIGRAM,
    ),
    features=(
        lcs("seps_lcs_similarity", "seps"),
        jaccard("comp_jaccard_trigram", "comp_topei_trigram"),
        jaccard("seps_bigram_jaccard", "seps_bigram"),
        exact("tag_list_exact_match", "tag_list"),
        lcs("tag_list_lcs_similarity", "tag_list"),
    ),
    model_factory=simple_gaussian_nb,
    clustering="prob",
    use_schema_tags=True,
)

# -----------------------------
# Public runner
# -----------------------------

async def simple_supervised_clustering(strings_df, supervision_pairs):
    start_time = perf_counter()

    df = strings_df.copy().reset_index(drop=True)
    supervision_pairs = supervision_pairs.copy()

    df = _apply_preprocessors(df, SIMPLE_CONFIG.preprocessors)
    df, schema_usage, tag_usage = await _maybe_discover_and_tag(
        df,
        supervision_pairs,
        SIMPLE_CONFIG,
    )

    prediction_df, supervision_pairwise_df = _build_pairwise_frames(
        df=df,
        supervision_pairs=supervision_pairs,
        features=SIMPLE_CONFIG.features,
    )

    prediction_df = _fit_and_predict(
        SIMPLE_CONFIG,
        prediction_df,
        supervision_pairwise_df,
    )

    clusters = _cluster(SIMPLE_CONFIG, supervision_pairs, prediction_df)
    latency_seconds = perf_counter() - start_time

    return clusters, {
        "schema_usage": schema_usage,
        "tag_usage": tag_usage,
    }, latency_seconds


if __name__ == "__main__":
    pass
