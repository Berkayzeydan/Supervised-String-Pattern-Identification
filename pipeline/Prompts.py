import openai
from dotenv import load_dotenv
import os
import json
import pandas as pd
import asyncio
import re


load_dotenv()
client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

TAG_RE = re.compile(r"^[A-Z][A-Za-z0-9]*(?:_[A-Z][A-Za-z0-9]*)*$")


def extract_usage_metrics(response) -> dict:
    usage = getattr(response, "usage", None)
    prompt_details = getattr(usage, "prompt_tokens_details", None)
    completion_details = getattr(usage, "completion_tokens_details", None)
    return {
            "input_total": getattr(usage, "prompt_tokens", 0),
            "output_total": getattr(usage, "completion_tokens", 0),

        }

def get_model_request_options(
    model_name: str,
    reasoning_effort: str = "low",
    verbosity: str = "low",
    max_completion_tokens: int | None = None,
) -> dict:
    model_key = (model_name or "").lower()
    options = {}

    if "gpt-4" in model_key:
        options["temperature"] = 0.0

        if max_completion_tokens is not None:
            options["max_tokens"] = max_completion_tokens

        return options

    if "gpt-5" in model_key or "gpt5" in model_key:
        options["reasoning_effort"] = reasoning_effort
        options["verbosity"] = verbosity

        if max_completion_tokens is not None:
            options["max_completion_tokens"] = max_completion_tokens

        return options

    if max_completion_tokens is not None:
        options["max_completion_tokens"] = max_completion_tokens

    return options

def clean_text(value) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def clean_label(value) -> int:
    try:
        label = int(value)
    except Exception as exc:
        raise ValueError(f"Label must be 0 or 1, got {value!r}") from exc

    if label not in (0, 1):
        raise ValueError(f"Label must be 0 or 1, got {label!r}")

    return label


def build_supervision_block(
    supervision_pairs: pd.DataFrame,
    strings_df: pd.DataFrame | None = None,
    text_col: str = "0",
) -> str:
    cols = set(supervision_pairs.columns)

    has_text_pairs = {"str1", "str2", "label"}.issubset(cols)
    has_index_pairs = {"idx1", "idx2", "label"}.issubset(cols)

    lines = []

    if has_text_pairs:
        rows = supervision_pairs[["str1", "str2", "label"]].itertuples(
            index=False,
            name=None,
        )

        for i, (str1, str2, label) in enumerate(rows, start=1):
            lines.append(
                f"{i}\t{clean_label(label)}\t{clean_text(str1)}\t{clean_text(str2)}"
            )

        return "\n".join(lines)

    if has_index_pairs:
        if strings_df is None:
            raise ValueError(
                "strings_df is required when supervision_pairs uses idx1/idx2."
            )

        if text_col not in strings_df.columns:
            raise ValueError(f"strings_df must contain column {text_col!r}")

        rows = supervision_pairs[["idx1", "idx2", "label"]].itertuples(
            index=False,
            name=None,
        )

        for i, (idx1, idx2, label) in enumerate(rows, start=1):
            idx1 = int(idx1)
            idx2 = int(idx2)

            try:
                str1 = strings_df.loc[idx1, text_col]
                str2 = strings_df.loc[idx2, text_col]
            except KeyError as exc:
                raise KeyError(
                    f"idx1/idx2 not found in strings_df index: {exc}"
                ) from exc

            lines.append(
                f"{i}\t{clean_label(label)}\t{clean_text(str1)}\t{clean_text(str2)}"
            )

        return "\n".join(lines)

    raise ValueError(
        "supervision_pairs must contain either "
        "{'str1', 'str2', 'label'} or {'idx1', 'idx2', 'label'}."
    )


def validate_tags(schema: dict) -> list[str]:
    if not isinstance(schema, dict):
        raise ValueError(f"Expected dict response, got {type(schema).__name__}")

    tags = schema.get("tags")

    if not isinstance(tags, list):
        raise ValueError("Response must contain key 'tags' with a list value.")

    if not tags:
        raise ValueError("Model returned an empty tag list.")

    cleaned = []

    for tag in tags:
        if not isinstance(tag, str):
            raise ValueError(f"Tag must be a string, got {tag!r}")

        tag = tag.strip()

        if not tag:
            raise ValueError("Model returned an empty tag.")

        if not TAG_RE.match(tag):
            raise ValueError(
                f"Invalid tag name {tag!r}. "
                "Use PascalCase or PascalCase_With_Underscores."
            )

        cleaned.append(tag)

    duplicates = sorted({tag for tag in cleaned if cleaned.count(tag) > 1})

    if duplicates:
        raise ValueError(f"Duplicate tags returned: {duplicates}")

    return cleaned


def limit_supervision_pairs(
    supervision_pairs: pd.DataFrame,
    max_pos: int = 5,
    max_neg: int = 5,
    label_col: str = "label",
    seed: int = 42,
) -> pd.DataFrame:
    pos = supervision_pairs[supervision_pairs[label_col] == 1]
    neg = supervision_pairs[supervision_pairs[label_col] == 0]

    pos_sample = pos.sample(n=min(max_pos, len(pos)), random_state=seed)
    neg_sample = neg.sample(n=min(max_neg, len(neg)), random_state=seed)

    return (
        pd.concat([pos_sample, neg_sample], axis=0)
        .sample(frac=1, random_state=seed)  # shuffle
        .reset_index(drop=True)
    )

def discover_schema(
    supervision_pairs: pd.DataFrame,
    strings_df: pd.DataFrame | None = None,
    model_name: str = "gpt-4o",
    reasoning_effort: str = "low",
    verbosity: str = "low",
) -> list[str]:
    
    supervision_pairs = limit_supervision_pairs(
        supervision_pairs,
        label_col="label",
    )

    supervision_block = build_supervision_block(
        supervision_pairs=supervision_pairs,
        strings_df=strings_df,
        text_col="0",
    )

    user_prompt = f"""
Infer a minimal reusable semantic tag schema from labeled string pairs.

Rows:
pair_id<TAB>label<TAB>string_a<TAB>string_b

Label meaning:
- 1 = the two strings have the exact same semantic components in the exact same order.
- 0 = the two strings differ somehow. The difference may be caused by semantic components, component order, separators, punctuation, formatting, or any combination of these.

Goal:
Generate atomic semantic tags that describe the meaning-bearing components of the strings.

Rules:
- Tags must describe atomic semantic components, not whole strings or whole patterns.
- Do not create tags for separators, punctuation, casing, whitespace, or formatting.
- Split strings into the smallest reusable semantic components needed to explain the supervision pairs.
- Reuse the same tag whenever two components play the same semantic role.
- Do not create synonym tags. If two tags mean the same thing, keep one canonical tag.
- Introduce a new tag only when a component cannot reasonably be represented by an existing tag.
- If distinguishing two components would contradict any label-1 pair, merge them into one broader tag.
- Prefer the smallest tag set that satisfies all label-1 constraints and can explain label-0 differences.
- Use PascalCase or PascalCase_With_Underscores.

Important:
A label-0 pair does not always require new semantic tags. It may differ only by separator, punctuation, order, or formatting.

Pairs:
{supervision_block}

Return only JSON:
{{"tags":["Tag1","Tag2"]}}
""".strip()

    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "semantic_tag_schema",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                    }
                },
                "required": ["tags"],
            },
        },
    }

    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "user", "content": user_prompt},
        ],
        response_format=response_format,
        **get_model_request_options(
            model_name=model_name,
            reasoning_effort=reasoning_effort,
            verbosity=verbosity,
        ),
    )

    message = response.choices[0].message

    refusal = getattr(message, "refusal", None)
    if refusal:
        raise ValueError(f"Model refused schema discovery: {refusal}")

    if not message.content:
        raise ValueError("Model returned empty content.")

    schema = json.loads(message.content)

    tags = validate_tags(schema)
    metrics = extract_usage_metrics(response)

    return tags, metrics


def discover_schema_v2(
    strings,
    model_name: str = "gpt-4o",
    reasoning_effort: str = "low",
    verbosity: str = "low",
    return_usage: bool = False,
):
    """
    Discover semantic tags by analyzing a collection of strings directly.
    
    Args:
        strings: A list, pandas Series, or other iterable of strings to analyze.
        model_name: The model to use for discovering tags (default: "gpt-4o").
        reasoning_effort: The level of reasoning effort to use (default: "low").
        verbosity: The level of verbosity to use (default: "low").
        return_usage: If True, return (tags, usage_metrics) instead of only tags.
    
    Returns:
        A list of descriptive tag names that can be used to annotate the entire dataset.
    """
    # Convert to list if it's a pandas Series
    if isinstance(strings, pd.Series):
        strings = strings.tolist()
    elif not isinstance(strings, list):
        strings = list(strings)
    
    # Format strings for the prompt
    formatted_strings = "\n".join([f"{i+1}. '{s}'" for i, s in enumerate(strings)])
    
    prompt = f"""
    Analyze the following collection of strings and identify the semantic components and patterns present.
    
    Strings to analyze:
    {formatted_strings}
    
    Task:
    1. Examine these strings and identify the smallest semantic components present across them.
    2. Provide a descriptive name for each semantic component (e.g., 'First_Name', 'Country').
    3. Keep tag names consistent and descriptive - do not introduce variations for the same component.
    4. Do not introduce any additional components beyond those identified, and do not introduce any tags for non meaning bearing units.
    5. Return ONLY a JSON object with a single key "tags" containing a list of the unique tag names discovered.
    
    Example output format:
    {{"tags": ["First_Name", "Country"]}}
    """
    
    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        **get_model_request_options(model_name, reasoning_effort, verbosity)
    )
    
    schema = json.loads(response.choices[0].message.content)

    if not return_usage:
        return schema["tags"]

    usage = response.usage
    usage_metrics = {
        "input_total": usage.prompt_tokens,
        "input_cached": getattr(usage.prompt_tokens_details, "cached_tokens", 0),
        "output_total": usage.completion_tokens,
        "reasoning": getattr(usage.completion_tokens_details, "reasoning_tokens", 0),
    }
    return schema["tags"], usage_metrics


async_client = openai.AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# USD per 1M tokens for rough prompt-cost tracking.
DEFAULT_PRICE_PER_1M = {
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-5": {"input": 1.25, "output": 10.00},
    "gpt-5-mini": {"input": 0.25, "output": 2.00},
    "gpt-5-nano": {"input": 0.05, "output": 0.40},
    "gpt-5.4": {"input": 2.50, "output": 15.00},
    "gpt-5.4-mini": {"input": 0.75, "output": 4.50},
    "gpt-5.4-nano": {"input": 0.20, "output": 1.25},
}


def _estimate_cost_usd(model_name: str, input_tokens: int, output_tokens: int, reasoning_tokens: int = 0) -> float:
    price = DEFAULT_PRICE_PER_1M.get(model_name, {"input": 0.0, "output": 0.0})
    # Note: reasoning_tokens are already included in output_tokens (they're a breakdown, not separate)
    # So we only use output_tokens for cost calculation
    return (input_tokens / 1_000_000.0) * float(price["input"]) + (
        output_tokens / 1_000_000.0
    ) * float(price["output"])

import asyncio
import json


def _extract_usage_metrics(response):
    usage = getattr(response, "usage", None)

    if usage is None:
        return {
            "input_total": 0,
            "input_cached": 0,
            "output_total": 0,
            "reasoning": 0,
        }

    prompt_details = getattr(usage, "prompt_tokens_details", None)
    completion_details = getattr(usage, "completion_tokens_details", None)

    return {
        "input_total": getattr(usage, "prompt_tokens", 0),
        "input_cached": getattr(prompt_details, "cached_tokens", 0),
        "output_total": getattr(usage, "completion_tokens", 0),
        "reasoning": getattr(completion_details, "reasoning_tokens", 0),
    }

def _validate_patterns_result(result, expected_rows, tag_count):
    if not isinstance(result, dict):
        raise ValueError("Result must be a dict")

    patterns = result.get("patterns")

    if not isinstance(patterns, list):
        raise ValueError('Result must contain key "patterns" as a list')

    if len(patterns) != expected_rows:
        raise ValueError(f"Expected {expected_rows} patterns, got {len(patterns)}")

    for row_idx, pattern in enumerate(patterns):
        if not isinstance(pattern, list):
            raise ValueError(f"Pattern at row {row_idx} must be a list")

        if not pattern:
            raise ValueError(f"Pattern at row {row_idx} cannot be empty")

        for tag_id in pattern:
            if type(tag_id) is not int:
                raise ValueError(f"Invalid non-integer tag ID at row {row_idx}: {tag_id}")

            if not (0 <= tag_id < tag_count):
                raise ValueError(f"Invalid tag ID at row {row_idx}: {tag_id}")

    return patterns


def _validate_compact_patterns_result(result, expected_rows, tag_count):
    if not isinstance(result, dict):
        raise ValueError("Result must be a dict")

    patterns = result.get("p")

    if not isinstance(patterns, list):
        raise ValueError('Result must contain key "p" as a list')

    if len(patterns) != expected_rows:
        raise ValueError(f"Expected {expected_rows} patterns, got {len(patterns)}")

    for row_idx, pattern in enumerate(patterns):
        if not isinstance(pattern, list):
            raise ValueError(f"Pattern at row {row_idx} must be a list")

        if not pattern:
            raise ValueError(f"Pattern at row {row_idx} cannot be empty")

        for tag_id in pattern:
            if type(tag_id) is not int:
                raise ValueError(f"Invalid non-integer tag ID at row {row_idx}: {tag_id}")

            if not (0 <= tag_id < tag_count):
                raise ValueError(f"Invalid tag ID at row {row_idx}: {tag_id}")

    return patterns


def _compact_response_format(expected_rows, tag_count):
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "tag_patterns",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "p": {
                        "type": "array",
                        "minItems": expected_rows,
                        "maxItems": expected_rows,
                        "items": {
                            "type": "array",
                            "minItems": 1,
                            "items": {
                                "type": "integer",
                                "minimum": 0,
                                "maximum": tag_count - 1,
                            },
                        },
                    }
                },
                "required": ["p"],
            },
        },
    }


async def tag_batch_concise_cheap(
    batch_df,
    tag_list,
    model_name="gpt-4o-mini",
    reasoning_effort="low",
    max_completion_tokens: int | None = 800,
):
    """
    Token-efficient semantic tagging.

    Internally returns:
        {"p": [[0, 1], [2], [1, 0]]}

    Externally returns:
        {"patterns": [[0, 1], [2], [1, 0]]}
    """

    if not tag_list:
        raise ValueError("tag_list cannot be empty")

    batch_texts = batch_df["0"].fillna("").astype(str).tolist()
    expected_rows = len(batch_texts)

    if expected_rows == 0:
        return {"patterns": []}, {
            "input_total": 0,
            "input_cached": 0,
            "output_total": 0,
            "reasoning": 0,
        }

    # Compact tag map.
    # Example:
    # 0|pricing
    # 1|support
    # 2|cancellation
    tag_map_text = "\n".join(
        f"{i}|{tag}" for i, tag in enumerate(tag_list)
    )

    # Short stable system prompt.
    # Put stable content first to improve prompt-cache behavior.
    system_prompt = (
        "Return ordered semantic tag ID patterns for each text.\n"
        "Use broad reusable tags and the smallest meaningful units.\n"
        "Tags:\n"
        f"{tag_map_text}"
    )

    # Compact input. No row IDs.
    user_content = json.dumps(
        batch_texts,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    response = await async_client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        response_format=_compact_response_format(
            expected_rows=expected_rows,
            tag_count=len(tag_list),
        ),
        **get_model_request_options(
            model_name=model_name,
            reasoning_effort=reasoning_effort,
            verbosity="low",
           # max_completion_tokens=max_completion_tokens,
        ),
    )

    message = response.choices[0].message

    refusal = getattr(message, "refusal", None)
    if refusal:
        raise ValueError(f"Model refused the request: {refusal}")

    if not message.content:
        raise ValueError("Model returned empty content")

    raw_result = json.loads(message.content)

    patterns = _validate_compact_patterns_result(
        result=raw_result,
        expected_rows=expected_rows,
        tag_count=len(tag_list),
    )

    metrics = _extract_usage_metrics(response)

    # Keep your original public output shape.
    return {"patterns": patterns}, metrics


async def process_full_dataframe(
    df,
    tag_list,
    batch_size=50,
    model_name="gpt-4o-mini",
    reasoning_effort="low",
    max_concurrency=10,
    max_completion_tokens: int | None = 800,
    fail_on_incomplete=True,
):
    """
    Tags full DataFrame using compact ordered pattern output.

    Adds:
        df["tag_list"]
    """

    df = df.copy()
    df["tag_list"] = None
    df["__row_id__"] = range(len(df))

    tag_col_pos = df.columns.get_loc("tag_list")

    total_metrics = {
        "input_total": 0,
        "input_cached": 0,
        "output_total": 0,
        "reasoning": 0,
    }

    failed_batches = []
    mapping_errors = []
    unresolved_row_ids = set(df["__row_id__"].tolist())

    semaphore = asyncio.Semaphore(max_concurrency)

    async def run_batch(batch, batch_id):
        row_ids = [int(x) for x in batch["__row_id__"].tolist()]

        try:
            async with semaphore:
                result, metrics = await tag_batch_concise_cheap(
                    batch,
                    tag_list,
                    model_name=model_name,
                    reasoning_effort=reasoning_effort,
                    max_completion_tokens=max_completion_tokens,
                )

            return {
                "ok": True,
                "batch_id": batch_id,
                "row_ids": row_ids,
                "result": result,
                "metrics": metrics,
            }

        except Exception as exc:
            return {
                "ok": False,
                "batch_id": batch_id,
                "row_ids": row_ids,
                "error": str(exc),
            }
    tasks = []

    for i in range(0, len(df), batch_size):
        batch = df.iloc[i : i + batch_size].copy()
        batch_id = i // batch_size
        tasks.append(run_batch(batch, batch_id))

    responses = await asyncio.gather(*tasks)

    for response in responses:
        if not response["ok"]:
            failed_batches.append({
                "batch_id": response["batch_id"],
                "row_ids": response["row_ids"],
                "error": response["error"],
            })
            continue

        batch_id = response["batch_id"]
        row_ids = response["row_ids"]
        batch_result = response["result"]
        batch_metrics = response["metrics"]

        for key in total_metrics:
            total_metrics[key] += batch_metrics.get(key, 0)

        try:
            patterns = _validate_patterns_result(
                result=batch_result,
                expected_rows=len(row_ids),
                tag_count=len(tag_list),
            )
        except Exception as exc:
            mapping_errors.append({
                "batch_id": batch_id,
                "error": str(exc),
            })
            continue

        for row_id, pattern_ids in zip(row_ids, patterns):
            try:
                df.iat[row_id, tag_col_pos] = [
                    tag_list[tag_id] for tag_id in pattern_ids
                ]
                unresolved_row_ids.discard(row_id)

            except Exception as exc:
                mapping_errors.append({
                    "batch_id": batch_id,
                    "row_id": row_id,
                    "pattern_ids": pattern_ids,
                    "error": str(exc),
                })

    df.drop(columns=["__row_id__"], inplace=True)

    total_metrics["failed_batches"] = failed_batches
    total_metrics["mapping_errors"] = mapping_errors
    total_metrics["unresolved_row_ids"] = sorted(unresolved_row_ids)
    total_metrics["unresolved_row_count"] = len(unresolved_row_ids)

    if unresolved_row_ids:
        for row_id in unresolved_row_ids:
            df.iat[row_id, tag_col_pos] = []

    if fail_on_incomplete and (
        failed_batches or mapping_errors or unresolved_row_ids
    ):
        raise RuntimeError(
            "Tagging incomplete: "
            f"failed_batches={len(failed_batches)}, "
            f"mapping_errors={len(mapping_errors)}, "
            f"unresolved_rows={len(unresolved_row_ids)}"
        )

    return df, total_metrics


def apply_semantic_patterns_on_df(
    df: pd.DataFrame,
    supervision_pairs: pd.DataFrame,
    schema_model: str = "gpt-4o",
    schema_reasoning_effort: str = "low",
    final_model: str = "gpt-4o-mini",
    final_reasoning_effort: str = "low"
):
    """
    Build semantic tags from supervision pairs, then annotate full df with semantic_pattern.
    Returns (df_with_semantic_pattern, usage_summary) in the same shape expected by ClusteringSystem.
    """
    df_out = df.copy()

    if not {"str1", "str2", "label"}.issubset(supervision_pairs.columns):
        raise ValueError("supervision_pairs must contain columns: str1, str2, label")

    tags = discover_schema(
        supervision_pairs[["str1", "str2", "label"]],
        strings_df=df_out,
        model_name=schema_model,
        reasoning_effort=schema_reasoning_effort
    )

    df_tagged, batch_metrics = asyncio.run(
        process_full_dataframe(df_out, tags, batch_size=30, model_name=final_model, reasoning_effort=final_reasoning_effort, max_completion_tokens=800)
    )

    # Keep the semantic pattern representation consistent with downstream feature functions.
    df_tagged["semantic_pattern"] = df_tagged["tag_list"].apply(
        lambda x: tuple(x) if isinstance(x, list) else tuple()
    )

    input_tokens = int(batch_metrics.get("input_total", 0))
    output_tokens = int(batch_metrics.get("output_total", 0))
    reasoning_tokens = int(batch_metrics.get("reasoning", 0))
    estimated_usd = _estimate_cost_usd(final_model, input_tokens, output_tokens, reasoning_tokens)

    # We only enforce exact-match consistency through the grouping rules, so keep this false.
    usage_summary = {
        "model_used": final_model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "estimated_usd": estimated_usd,
        "consistent_on_label_1_pairs": False,
        "discovered_tags": tags,
        "failed_batches": batch_metrics.get("failed_batches", []),
    }

    return df_tagged, usage_summary



def _semantic_pattern_tuple(pattern):
    if isinstance(pattern, tuple):
        return pattern
    if isinstance(pattern, list):
        return tuple(pattern)
    return tuple()


def feat_semantic_exact_match(r1, r2):
    tags1 = _semantic_pattern_tuple(r1)
    tags2 = _semantic_pattern_tuple(r2)
    return 1.0 if tags1 == tags2 else 0.0


def feat_semantic_jaccard_sim(r1, r2):
    set1 = set(_semantic_pattern_tuple(r1))
    set2 = set(_semantic_pattern_tuple(r2))

    union = set1 | set2
    if not union:
        return 0.0

    inter = set1 & set2
    jaccard_sim = len(inter) / len(union)
    return jaccard_sim


def lcs_length(seq1, seq2):
    """Compute length of Longest Common Subsequence (LCS)"""
    m, n = len(seq1), len(seq2)
    dp = [[0]*(n+1) for _ in range(m+1)]
    for i in range(m):
        for j in range(n):
            if seq1[i] == seq2[j]:
                dp[i+1][j+1] = dp[i][j] + 1
            else:
                dp[i+1][j+1] = max(dp[i][j+1], dp[i+1][j])
    return dp[m][n]

def feat_semantic_common_order_lcs_ratio(r1, r2):
    tags1 = list(_semantic_pattern_tuple(r1))
    tags2 = list(_semantic_pattern_tuple(r2))

    if not tags1 and not tags2:
        return 1.0  # identical (nothing to compare)
    if not tags1 or not tags2:
        return 0.0  # completely different

    # Compare full sequences directly so extra/missing tags reduce the score.
    lcs_len = lcs_length(tags1, tags2)
    max_len = max(len(tags1), len(tags2))

    lcs_ratio = lcs_len / max_len  # 0 = no common order, 1 = perfect order
    return lcs_ratio


def get_ordered_tag_pairs(tags):
    """
    Takse the tag lists and returns all ordered pairs of tags that co-occur in the same 
    pattern, preserving order.

    For example:
    Input: ['A', 'B', 'C']
    Output: [('A', 'B'), ('A', 'C'), ('B', 'C')]
    """
    if not tags:
        return []
    pairs = []
    n = len(tags)

    for i in range(n):
        for j in range(i + 1, n):
            pairs.append((tags[i], tags[j]))

    return pairs


def feat_ordered_tag_pairs_jaccard(r1, r2):
    """
    Compute Jaccard similarity on the set of ordered 
    tag pairs derived from the labels."""

    p1 = set(get_ordered_tag_pairs(r1))
    p2 = set(get_ordered_tag_pairs(r2))

    union = p1 | p2
    if not union:
        return 1.0

    return len(p1 & p2) / len(union)

def feat_ordered_tag_pairs_match_count(r1, r2):
    p1 = set(get_ordered_tag_pairs(r1))
    p2 = set(get_ordered_tag_pairs(r2))
    return len(p1 & p2)


if __name__ == "__main__":
    pass