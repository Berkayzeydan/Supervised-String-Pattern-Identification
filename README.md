# Supervised String Pattern Identification

This repository contains the implementation and experimental artifacts for the bachelor's thesis **Supervised String Pattern Identification**.

The project addresses the problem of grouping heterogeneous strings according to their underlying **semantic composition** and **syntactic structure**. Rather than defining a fixed notion of a string pattern, the proposed approach learns the desired clustering behavior from a small number of user-labeled string pairs.

A supervision label of:

- `1` means that the two strings should belong to the **same cluster**.
- `0` means that the two strings should belong to **different clusters**.

The learned pairwise relationships are then used to cluster the complete collection of strings without requiring the number of clusters to be specified in advance.

## Repository Structure

```text
.
├── pipeline/
│   ├── RFE_system.py
│   ├── Prompts.py
│   ├── Topei.py
│   ├── clustering_file.py
│   └── tag_list_sim.py
├── experiments/
├── notebooks/
├── data/
├── results/
└── README.md
```

- **`pipeline/`** contains the files required to use the final proposed clustering pipeline.
- **`experiments/`** contains thesis experiment, baseline, and evaluation code.
- **`notebooks/`** contains notebooks used for experimentation, tuning, and visualization.
- **`data/`** contains initialized datasets used in the thesis experiments.
- **`results/`** contains saved experimental results.

## Pipeline

The main entry point is:

```text
pipeline/RFE_system.py
```

The public function is:

```python
async def simple_supervised_clustering(strings_df, supervision_pairs)
```

The pipeline performs three main steps:

1. **Feature extraction**  
   Each string is transformed into syntactic and semantic representations. The final pipeline uses separator-based features, compressed Topei-style trigram features, and semantic tag lists generated with an OpenAI model.

2. **Pairwise classification**  
   Features are computed for all unordered pairs of strings. The user-labeled supervision pairs are used to train a Gaussian Naive Bayes classifier, which predicts whether the remaining pairs should belong to the same cluster.

3. **Cluster formation**  
   Predicted relationships are processed using constrained agglomerative merging. User-provided positive pairs are treated as must-link information and negative pairs as cannot-link constraints.

## Installation

Install the required Python packages:

```bash
pip install -r requirements.txt
```

The semantic tagging step uses the OpenAI API.

Create a local `.env` file in the working directory:

```text
OPENAI_API_KEY=your_api_key_here
```

Do not commit your `.env` file or API key to GitHub. It is recommended to include:

```text
.env
```

in `.gitignore`.

## Input

### 1. `strings_df`

`strings_df` must be a pandas DataFrame containing the strings to cluster in a column named:

```text
0
```

Example:

```python
import pandas as pd

strings_df = pd.DataFrame({
    "0": [
        "17/03/2023",
        "21/05/2024",
        "17.03.2023",
        "01.01.2025",
    ]
})
```

The pipeline resets the DataFrame index internally. Therefore, supervision indices should refer to the row positions of the supplied DataFrame.

### 2. `supervision_pairs`

`supervision_pairs` must be a pandas DataFrame containing:

```text
idx1
idx2
label
```

Example:

```python
supervision_pairs = pd.DataFrame([
    {"idx1": 0, "idx2": 1, "label": 1},
    {"idx1": 0, "idx2": 2, "label": 0},
])
```

The labels mean:

```text
1 -> the pair should belong to the same cluster
0 -> the pair should belong to different clusters
```

The current implementation requires supervision containing **both label classes** (`0` and `1`) so that the binary classifier can be trained.

## Example Usage

Because the public pipeline function is asynchronous, call it with `asyncio.run`:

```python
import asyncio
import pandas as pd

from pipeline.RFE_system import simple_supervised_clustering

strings_df = pd.DataFrame({
    "0": [
        "17/03/2023",
        "21/05/2024",
        "17.03.2023",
        "01.01.2025",
    ]
})

supervision_pairs = pd.DataFrame([
    {"idx1": 0, "idx2": 1, "label": 1},
    {"idx1": 0, "idx2": 2, "label": 0},
])

clusters, usage, latency_seconds = asyncio.run(
    simple_supervised_clustering(
        strings_df,
        supervision_pairs,
    )
)

print(clusters)
print(usage)
print(latency_seconds)
```

## Output

`simple_supervised_clustering(...)` returns three values:

```python
clusters, usage, latency_seconds
```

### `clusters`

A list of clusters, where each cluster is a list of integer row indices from the input DataFrame.

Conceptually:

```python
[
    [0, 1],
    [2, 3],
]
```

This means rows `0` and `1` were assigned to one cluster, while rows `2` and `3` were assigned to another.

### `usage`

A dictionary containing OpenAI usage information from the semantic schema discovery and semantic tagging stages:

```python
{
    "schema_usage": ...,
    "tag_usage": ...
}
```

These values contain token-usage information returned by the corresponding OpenAI calls.

### `latency_seconds`

A floating-point value containing the total pipeline runtime in seconds.

## Features Used by the Final Pipeline

The final pipeline uses five pairwise features:

- LCS similarity of the separator list
- Jaccard similarity of the compressed Topei-style trigram representation
- Jaccard similarity of separator bigrams
- Exact match of semantic tag lists
- LCS similarity of semantic tag lists

Semantic tags are discovered from the supervision pairs and then assigned to the complete string collection using an OpenAI model.

## Notes

- At least two labeled supervision pairs are required.
- Both positive (`1`) and negative (`0`) supervision labels are required by the current classifier implementation.
- The number of output clusters does not need to be specified beforehand.
- The pipeline makes OpenAI API calls during semantic schema discovery and semantic tagging, so API usage may incur cost.
- The files under `experiments/`, `notebooks/`, `data/`, and `results/` are primarily included to document and reproduce the thesis experiments; users who only want to run the final method should start with `pipeline/RFE_system.py`.

## Thesis

This repository accompanies the bachelor's thesis:

**Supervised String Pattern Identification**  

