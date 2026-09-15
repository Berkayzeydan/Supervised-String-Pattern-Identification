import os
import sys
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
import Embeddings_file
sys.path.append(os.path.abspath(".."))

import NER_POS
import Topei
import Evaluate_Clustering

from Datasets_Large.large_gt import *


dict_gt = {
    "AcademicEvent": AcademicEvent_GT_CLUSTERS,
    "Address": Address_GT_CLUSTERS,
    "Date": Date_GT_CLUSTERS,
    "Festivals": Festivals_GT_CLUSTERS,
    "Name": Name_GT_CLUSTERS,
    "NamesAndTitle": NamesAndTitle_GT_CLUSTERS,
    "Phone": Phone_GT_CLUSTERS,
    "Uni": Uni_GT_CLUSTERS,
    "URL": URL_GT_CLUSTERS,
    "ref": ref_GT_CLUSTERS,
    "namestoemail": namestoemail_GT_CLUSTERS,
}


def clusters_from_cluster_column(df, cluster_col="cluster"):
    return [
        group.index.tolist()
        for _, group in df.groupby(cluster_col)
    ]


datasets = {}

for domain, gt in dict_gt.items():
    csv_path = f"Datasets_Large/{domain}_large.csv"

    df = pd.read_csv(csv_path, names=["0", "1"])

    if df["0"].duplicated().any():
        print(f"{domain}: Duplicates found!")

    df["cluster"] = Evaluate_Clustering.assign_clusters(df, gt)

    df["compressed_topei"] = df["0"].apply(Topei.get_topei_rep)

    compressed_counts = df["compressed_topei"].value_counts()
    rare_classes = compressed_counts[compressed_counts == 1].index

    df["compressed_topei_strat"] = df["compressed_topei"].apply(
        lambda x: "RARE_CLASS" if x in rare_classes else x
    )

    datasets[domain] = df


splits_100 = {}
splits_300 = {}
gt_clusters_100 = {}
gt_clusters_300 = {}

for domain, df in datasets.items():
    df_100, df_300 = train_test_split(
        df,
        test_size=300,
        stratify=df["compressed_topei_strat"],
        random_state=42,
        shuffle=True,
    )

    df_100 = df_100.reset_index(drop=True)
    df_300 = df_300.reset_index(drop=True)

    splits_100[domain] = df_100
    splits_300[domain] = df_300

    gt_clusters_100[domain] = clusters_from_cluster_column(df_100, "cluster")
    gt_clusters_300[domain] = clusters_from_cluster_column(df_300, "cluster")


initialized_splits_100 = {}

for domain, df in splits_100.items():
    supervision_pairs, _, _ = Evaluate_Clustering.get_supervision_pairs(
        strings=df["0"].tolist(),
        true_clusters=gt_clusters_100[domain],
        n_samples=20,   # gives 20 pairs if your function returns balanced pos/neg
    )

    initialized_splits_100[domain] = Evaluate_Clustering.initialize_datasets(
        df=df,
        supervision_pairs=supervision_pairs,
        schema_model_name="gpt-5-mini",
        tag_model_name="gpt-5-mini",
        batch_size=10,
        features_to_use={
            "bert_block_embeddings": Embeddings_file.get_block_bert_embeddings,
            "llm_block_embeddings": Embeddings_file.get_llm_embeddings,
            "spaCY_POS_tags": NER_POS.spacy_pos_tags,
            "spaCY_NER_tags": NER_POS.spacy_ner_tags,
            "flair_NER_tags": NER_POS.flair_ner_tags,
            "stanza_POS_tags": NER_POS.stanza_pos_tags}

    )
initialized_splits_300 = {}
for domain, df in splits_300.items():
    supervision_pairs, _, _ = Evaluate_Clustering.get_supervision_pairs(
        strings=df["0"].tolist(),
        true_clusters=gt_clusters_300[domain],
        n_samples=20,   # gives 20 pairs if your function returns balanced pos/neg
    )

    initialized_splits_300[domain] = Evaluate_Clustering.initialize_datasets(
        df=df,
        supervision_pairs=supervision_pairs,
        schema_model_name="gpt-5-mini",
        tag_model_name="gpt-5-mini",
        batch_size=10,
        features_to_use={
    
            "spaCY_POS_tags": NER_POS.spacy_pos_tags,
            "spaCY_NER_tags": NER_POS.spacy_ner_tags,
            "flair_NER_tags": NER_POS.flair_ner_tags,
            "stanza_POS_tags": NER_POS.stanza_pos_tags}

    )

os.makedirs("Ml_Expermintation", exist_ok=True)
os.makedirs("initialized_splits_100_final", exist_ok=True)
os.makedirs("initialized_splits_300_final", exist_ok=True)
with open("Ml_Expermintation/splits_100.pkl", "wb") as f:
    pickle.dump(splits_100, f)

with open("Ml_Expermintation/splits_300.pkl", "wb") as f:
    pickle.dump(splits_300, f)

with open("Ml_Expermintation/gt_clusters_100.pkl", "wb") as f:
    pickle.dump(gt_clusters_100, f)

with open("Ml_Expermintation/gt_clusters_300.pkl", "wb") as f:
    pickle.dump(gt_clusters_300, f)



for domain, df in initialized_splits_100.items():
    df.to_pickle(f"initialized_splits_100_final/{domain}.pkl")

for domain, df in initialized_splits_300.items():
    df.to_pickle(f"initialized_splits_300_final/{domain}.pkl")

print("Done.")