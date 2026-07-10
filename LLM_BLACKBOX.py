from copyreg import pickle
import os
import json
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI()

import json
from collections import defaultdict
import re


_USAGE_TOTALS = {
    "cost": 0.0,
    "in_tokens": 0,
    "out_tokens": 0,
}


def reset_usage_totals():
    _USAGE_TOTALS["cost"] = 0.0
    _USAGE_TOTALS["in_tokens"] = 0
    _USAGE_TOTALS["out_tokens"] = 0


def get_usage_totals():
    return dict(_USAGE_TOTALS)


def record_usage_from_response(model_name, response_usage):
    usage_data = get_costs(model_name, response_usage)
    _USAGE_TOTALS["cost"] += usage_data.get("cost", 0.0)
    _USAGE_TOTALS["in_tokens"] += usage_data.get("in_tokens", 0)
    _USAGE_TOTALS["out_tokens"] += usage_data.get("out_tokens", 0)
    return usage_data

def patterns_to_clusters(patterns):
    cluster_map = defaultdict(list)

    for idx, pattern in patterns.items():
        cluster_map[pattern].append(int(idx))

    return list(cluster_map.values())



def _format_constraints(constraints):
    """Normalize supervision pairs into canonical '(i, j, label)' lines."""
    if constraints is None:
        return ""

    lines = []
    if isinstance(constraints, str):
        raw_items = [c.strip() for c in constraints.splitlines() if c.strip()]
    elif isinstance(constraints, (list, tuple, set)):
        raw_items = [str(c).strip() for c in constraints if str(c).strip()]
    else:
        raw_items = [str(constraints).strip()]

    for raw in raw_items:
        nums = re.findall(r"-?\d+", raw)
        if len(nums) >= 3:
            i, j, label = int(nums[0]), int(nums[1]), int(nums[2])
            label = 1 if label == 1 else 0
            lines.append(f"({i}, {j}, {label})")

    return "\n".join(lines)




def generate_clustering_prompt(strings, constraints):
    constraints_block = _format_constraints(constraints)
    strings_json = json.dumps(
        {i: s for i, s in enumerate(strings)},
        ensure_ascii=False,
        separators=(",", ":")
    )
    # Cluster strings by underlying pattern derived from the supervision pairs. A pattern represents the semantic composition 
#and syntactic structure of a string.
    return f"""
Cluster the entirety of provided strings by underlying patterns. A pattern represents the semantic composition and syntactic structure of a string.  
Learn what differentiates patterns from the supervision pairs. 

Supervision pairs are hard constraints that must be satisfied:
- 1 labeled pairs have the same pattern therefore must be in the same cluster
- 0 labeled pairs have different pattern therefore must be in different clusters

Strings:
{strings_json}

Constraints:
{constraints_block}

Return only:
{{"clusters":[[0,2],[1,3],[4]]}}

Rules:
- Return exactly one JSON object with the key "clusters".
- "clusters" must contain non-empty lists of integer indices.
- Include every index from 0 to {len(strings) - 1} exactly once.
- Do not omit, duplicate, invent, or use out-of-range indices.
- No explanations, markdown, comments, or extra keys.
- The response must be valid JSON parseable by json.loads().
""".strip()


def get_costs(model_name, response_usage):
    # March 2026 Standard Rates (per 1M tokens)
    rates = {
        "gpt-4o-mini": {"in": 0.15, "out": 0.60},
        "gpt-4o": {"in": 2.50, "out": 10.00},

        # Regular GPT-5 family
        "gpt-5-mini": {"in": 0.25, "out": 2.00},
        "gpt-5": {"in": 1.25, "out": 10.00},

        # GPT-5.4 family
        "gpt-5.4-mini": {"in": 0.75, "out": 4.50},
        "gpt-5.4": {"in": 2.50, "out": 15.00},
    }

    normalized = (model_name or "").strip().lower()

    # Robust resolution for versioned model names.
    if normalized in rates:
        r = rates[normalized]
    elif normalized.startswith("gpt-5.4") and "mini" in normalized:
        r = rates["gpt-5.4-mini"]
    elif normalized.startswith("gpt-5.4"):
        r = rates["gpt-5.4"]
    elif normalized.startswith("gpt-5-mini"):
        r = rates["gpt-5-mini"]
    elif normalized.startswith("gpt-5"):
        r = rates["gpt-5"]
    elif normalized.startswith("gpt-4") and "mini" in normalized:
        r = rates["gpt-4o-mini"]
    elif normalized.startswith("gpt-4"):
        r = rates["gpt-4o"]
    else:
        r = rates["gpt-5.4-mini"]

    in_tokens = response_usage.prompt_tokens
    out_tokens = response_usage.completion_tokens

    cost = ((in_tokens * r["in"]) + (out_tokens * r["out"])) / 1_000_000

    return {
        "cost": cost,
        "in_tokens": in_tokens,
        "out_tokens": out_tokens
    }
def get_clusters_from_llm(strings, constraints, model="gpt-5.4"):
    prompt = generate_clustering_prompt(strings, constraints)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "user", "content": prompt}
        ],
        response_format={"type": "json_object"},
    )

    cost_data = record_usage_from_response(
        model,
        response.usage,
    )

    try:
        content = response.choices[0].message.content

        if not content:
            return None, cost_data

        data = json.loads(content)

        if not isinstance(data, dict):
            return None, cost_data

        clusters = data.get("clusters")

    except (json.JSONDecodeError, TypeError, AttributeError):
        clusters = None

    return clusters, cost_data



