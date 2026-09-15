import Evaluate_Clustering
import pairwise_f1
import LLM_BLACKBOX
import pipeline
import pandas as pd
import pickle
import os
import time
import asyncio
import torch

with open("Ml_Expermintation/gt_clusters_300.pkl", "rb") as f:
    large_dict = pickle.load(f)

with open("Ml_Expermintation/splits_300.pkl", "rb") as f:
    large_dfs = pickle.load(f)

def save_results_pickle(results: dict, name: str, folder: str = "exp_results"):
    os.makedirs(folder, exist_ok=True)

    path = os.path.join(folder, f"{name}.pkl")

    with open(path, "wb") as f:
        pickle.dump(results, f)

    print(f"Saved results to {path}")


def run_Blackbox_large_experiments(model_name = None, seed = 42, n = 10):
    
    dict_results = {name: [] for name in large_dict.keys()}
    for i in range(3):
        n_seed = seed + i
        print(f"Running Blackbox experiment with seed {n_seed}...")

        # Get the dataset and true clusters
        for dataset_name, gt_clusters in large_dict.items():
            print(f"Processing dataset: {dataset_name}")
            
            # Load the strings DataFrame
            strings_df = large_dfs[dataset_name]["0"].copy()

            # Shuffle df and clusters together
            strings_df, remapped_clusters = pipeline.shuffle_df_and_clusters(strings_df, gt_clusters, random_state=n_seed)
            
            
            supervision_df, _, _ = Evaluate_Clustering.get_supervision_pairs(
                strings=strings_df["0"].to_list(),
                true_clusters=remapped_clusters,
                n_samples=n,
                seed=n_seed,
                mode="balanced_101"
            )
            constraints = list(zip(supervision_df["idx1"], supervision_df["idx2"], supervision_df["label"]))
            
            start_time = time.perf_counter()
            pred_clusters, usage = LLM_BLACKBOX.get_clusters_from_llm(
                    strings_df["0"].to_list(),
                    constraints,
                    model=model_name
                )

            end_time = time.perf_counter()
            # Compute metrics
            f1, precision, recall = pairwise_f1.pairwise_f1_score(remapped_clusters, pred_clusters)
            # Append results
            print("f1 score: ", f1)
            dict_results[dataset_name].append({
                "f1": f1,
                "precision": precision,
                "pred_clusters": pred_clusters,
                "recall": recall,
                "token_usage": usage,
                "latency": end_time - start_time

            })
    return dict_results




def run_rfeclusteringsystem_large_experiments(n = 20, seed = 55):
    import RFE_system
    dict_results = {name: [] for name in large_dict.keys()}
    for i in range(3):
        n_seed = seed + i
        print(f"Running supervised experiment with seed {n_seed}...")

        # Get the dataset and true clusters
        for dataset_name, gt_clusters in large_dict.items():
            print(f"Processing dataset: {dataset_name}")
            
            # Load the strings DataFrame
            strings_df = large_dfs[dataset_name]["0"].copy()

            # Shuffle df and clusters together
            strings_df, remapped_clusters = pipeline.shuffle_df_and_clusters(strings_df, gt_clusters, random_state=n_seed)
            
            
            supervision_df, _, _ = Evaluate_Clustering.get_supervision_pairs(
                strings=strings_df["0"].to_list(),
                true_clusters=remapped_clusters,
                n_samples=n,
                seed=n_seed,
                mode="balanced_101"
            )

            pred_clusters, usages, latency_seconds = asyncio.run(
                RFE_system.simple_supervised_clustering(
                    strings_df=strings_df,
                    supervision_pairs=supervision_df,
                )
            )
            # Compute metrics
            f1, precision, recall = pairwise_f1.pairwise_f1_score(remapped_clusters, pred_clusters)
            print("f1 score: ", f1)
            # Append results
            dict_results[dataset_name].append({
                "f1": f1,
                "precision": precision,
                "recall": recall,
                "token_usage": usages,
                "latency": latency_seconds
            })
    return dict_results
# 10 pairs: seed = 42
# 20 pairs: seed = 55
#30 pairs: seed = 66
if __name__ == "__main__":
    configs = [
    {"n": 10, "seed": 42, "filename": "final_supervised_results_5_10pairsrfe"},
    {"n": 20, "seed": 55, "filename": "final_supervised_results_5_20pairsrfe"},
    {"n": 30, "seed": 66, "filename": "final_supervised_results_5_30pairsrfe"},
]

for cfg in configs:
    final_results = run_rfeclusteringsystem_large_experiments(
        n=cfg["n"],
        seed=cfg["seed"]
    )
    avg_bb_f1=[]
    print("results:")
    for dataset_name, results in final_results.items():
        f1_scores = [res["f1"] for res in results]
        avg_bb_f1.append(sum(f1_scores)/len(f1_scores))
    print(f"Average F1 score across all datasets: {sum(avg_bb_f1)/len(avg_bb_f1):.4f}")
    
    save_results_pickle(
        final_results,
        cfg["filename"],
        folder="results/pipeline"
    )
    #results = run_Blackbox_large_experiments()
    #save_results_pickle(results, "blackbox_results_10pairs", folder="results/pipeline")
    #results = run_Blackbox_large_experiments()
    #save_results_pickle(results, "blackbox_results_10pairs-mini", folder="results/LLM")
    # with open("results/LLM/blackbox_results_10pairs-mini.pkl", "rb") as f:
    #     bbresults = pickle.load(f)
  
    # with open("results/pipeline/supervised_results_10pairsrfe.pkl", "rb") as f:
    #     supervised_results = pickle.load(f)
    # avg_f1=[]
    # avg_bb_f1=[]
    # print("Supervised results:")
    # for dataset_name, results in supervised_results.items():
    #     f1_scores = [res["f1"] for res in results]
    #     token_usages = [res["token_usage"] for res in results]
    #     #print(token_usages)
    #     latencies = [res["latency"] for res in results]
    #     print(f"{dataset_name}: F1={sum(f1_scores)/len(f1_scores):.4f}")
    #     avg_f1.append(sum(f1_scores)/len(f1_scores))
    # print(f"Average F1 score across all datasets: {sum(avg_f1)/len(avg_f1):.4f}")


    # for dataset_name, results in bbresults.items():
    #     f1_scores = [res["f1"] for res in results]
    #     token_usages = [res["token_usage"] for res in results]
    #     latencies = [res["latency"] for res in results]

    #     dataset_avg_f1 = sum(f1_scores) / len(f1_scores)
    #     avg_bb_f1.append(dataset_avg_f1)

    #     avg_cost = sum(t["cost"] for t in token_usages) / len(token_usages)
    #     avg_in_tokens = sum(t["in_tokens"] for t in token_usages) / len(token_usages)
    #     avg_out_tokens = sum(t["out_tokens"] for t in token_usages) / len(token_usages)

    #     print(f"{dataset_name}: F1={dataset_avg_f1:.4f}")


    # print(f"Average F1 score across all datasets: {sum(avg_bb_f1) / len(avg_bb_f1):.4f}")
