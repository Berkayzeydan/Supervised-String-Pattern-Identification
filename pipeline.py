import Evaluate_Clustering
import pandas as pd
import Topei
import Prompts
import New_prompts
import random
import asyncio
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from Constrained_Clustering import constrained_clustering_df





def run_supervised_llm_pipeline(
        strings_df: pd.DataFrame,
        supervision_df: pd.DataFrame,
):
    strings_df["compressed_topei"] = strings_df["0"].apply(Topei.get_topei_rep)
    strings_df["uncompressed_topei"] = strings_df["0"].apply(Topei.get_uncompressed_topei)
    strings_df["separators_of_symbol"] = strings_df["0"].apply(Topei.separators_of_symbol)

    strings = strings_df["0"].to_list()
    supervision_rows = []
    for pair in supervision_df.itertuples():
        idx1, idx2, label = pair.idx1, pair.idx2, pair.label
        if idx1 > idx2:
            idx1, idx2 = idx2, idx1
        supervision_rows.append({
        "idx1": idx1,
        "idx2": idx2,
        "str1": strings_df.loc[idx1, "0"],
        "str2": strings_df.loc[idx2, "0"],
        "label": label
        })
    supervision_df = pd.DataFrame(supervision_rows)
    examples = strings_df["0"].sample(n=min(20, len(strings_df)), random_state=42)
    schema_result, schema_usage = New_prompts.extract_schema_with_patterns(examples.tolist())
    discovered_tags = schema_result["tags"]
    print(f"Discovered tags: {discovered_tags}")
    
    result_df, transform_usage = asyncio.run(
        New_prompts.transform_strings_to_semantic_patterns(
            df=strings_df,
            tags=discovered_tags,
            batch_size=30,
            model_name="gpt-5.4",
            reasoning_effort="low",
            verbosity="low"
        )
    )

    all_llm_usages = [
    schema_usage,
    *transform_usage.get("individual_usages", []),
    ]

    total_usage = New_prompts._combine_usages(all_llm_usages)
    total_usage["schema_usage"] = schema_usage
    total_usage["transform_usage"] = transform_usage


    supervision_pairs_set = set()
    supervision_rows = []
    for pair in supervision_df.itertuples():
        idx1, idx2, label = pair.idx1, pair.idx2, pair.label
        if idx1 > idx2:
            idx1, idx2 = idx2, idx1
        supervision_pairs_set.add((idx1, idx2))

        comp_top1, comp_top2 = result_df.loc[idx1, "compressed_topei"], result_df.loc[idx2, "compressed_topei"]
        uncomp_top1, uncomp_top2 = result_df.loc[idx1, "uncompressed_topei"], result_df.loc[idx2, "uncompressed_topei"]
        sep_top1, sep_top2 = result_df.loc[idx1, "separators_of_symbol"], result_df.loc[idx2, "separators_of_symbol"]
        pat_seq1, pat_seq2 = result_df.loc[idx1, "sem_comp"], result_df.loc[idx2, "sem_comp"]

        supervision_rows.append({
        "idx1": idx1,
        "idx2": idx2,
        "comp_ratio": Topei.feat_compressed_ratio(comp_top1, comp_top2),
        "uncomp_ratio": Topei.feat_uncompressed_ratio(uncomp_top1, uncomp_top2),
        "symbol_separator_lcs": Topei.feat_symbol_sim(sep_top1, sep_top2),
        "sem_tags_jaccard": Prompts.feat_semantic_jaccard_sim(pat_seq1, pat_seq2),
        "sem_exact": Prompts.feat_semantic_exact_match(pat_seq1, pat_seq2),
        "sem_lcs_sim": Prompts.feat_semantic_common_order_lcs_ratio(pat_seq1, pat_seq2),
        "label": label
        })
    supervision_df = pd.DataFrame(supervision_rows)
    model = LogisticRegression(max_iter=5000, C=1, class_weight=None, random_state=666)
    model.fit(supervision_df.drop(columns=["idx1", "idx2", "label"]), supervision_df["label"])
    # Build supervision feature matrix/labels
    X_supervision = supervision_df.drop(columns=["idx1", "idx2", "label"])
    y_supervision = supervision_df["label"]

    n = len(strings_df)
    all_rows = []

    for i in range(n):
        for j in range(i + 1, n):
            idx1, idx2 = i, j
            if (idx1, idx2) in supervision_pairs_set:
                continue
            comp_top1, comp_top2 = result_df.loc[idx1, "compressed_topei"], result_df.loc[idx2, "compressed_topei"]
            uncomp_top1, uncomp_top2 = result_df.loc[idx1, "uncompressed_topei"], result_df.loc[idx2, "uncompressed_topei"]
            sep_top1, sep_top2 = result_df.loc[idx1, "separators_of_symbol"], result_df.loc[idx2, "separators_of_symbol"]
            pat_seq1, pat_seq2 = result_df.loc[idx1, "sem_comp"], result_df.loc[idx2, "sem_comp"]

            all_rows.append({
                "idx1": idx1,
                "idx2": idx2,
                "comp_ratio": Topei.feat_compressed_ratio(comp_top1, comp_top2),
                "uncomp_ratio": Topei.feat_uncompressed_ratio(uncomp_top1, uncomp_top2),
                "symbol_separator_lcs": Topei.feat_symbol_sim(sep_top1, sep_top2),
                "sem_tags_jaccard": Prompts.feat_semantic_jaccard_sim(pat_seq1, pat_seq2),
                "sem_exact": Prompts.feat_semantic_exact_match(pat_seq1, pat_seq2),
                "sem_lcs_sim": Prompts.feat_semantic_common_order_lcs_ratio(pat_seq1, pat_seq2),
            })

    all_pairs_df = pd.DataFrame(all_rows)
    X_all = all_pairs_df.drop(columns=["idx1", "idx2"])

    # Predict on non-supervision pairs
    y_all_pred = model.predict(X_all)
    
    all_pairs_df["label"] = y_all_pred
    final_clusters = constrained_clustering_df(
        n,
        supervision_df[["idx1", "idx2", "label"]],
        all_pairs_df[["idx1", "idx2", "label"]]
    )
    return final_clusters, total_usage


def shuffle_df_and_clusters(df, gt_clusters, random_state=None):
    """
    Shuffle the DataFrame and remap gt_clusters to match the new indices.
    Args:
        df: DataFrame to shuffle
        gt_clusters: List of clusters (each cluster is a list of indices)
        random_state: Optional random seed
    Returns:
        shuffled_df: The shuffled DataFrame (with reset index)
        remapped_clusters: The clusters with indices remapped to the new DataFrame
    """
    # Shuffle and keep original indices
    shuffled_df = df.sample(frac=1, random_state=random_state).reset_index(drop=False)
    # Build mapping: old index -> new index (row number in shuffled_df)
    old_to_new = {row['index']: new_idx for new_idx, row in shuffled_df.iterrows()}
    remapped_clusters = [[old_to_new[idx] for idx in cluster] for cluster in gt_clusters]
    # Drop the extra 'index' column for downstream compatibility
    shuffled_df = shuffled_df.drop(columns=['index']).reset_index(drop=True)
    return shuffled_df, remapped_clusters




if __name__ == "__main__":
    pass