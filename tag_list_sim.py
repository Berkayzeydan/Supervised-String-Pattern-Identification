from typing import List, Tuple


def exact_match(a: List[str], b: List[str]) -> float:
    a = list(a) if not isinstance(a, list) else a
    b = list(b) if not isinstance(b, list) else b
    return float(a == b) if len(a) == len(b) else 0.0


def lcs_similarity(a: List[str], b: List[str]) -> float:
    max_len = max(len(a), len(b))
    if max_len == 0:
        return 1.0

    n, m = len(a), len(b)
    dp = [0] * (m + 1)

    for i in range(n):
        prev = 0
        for j in range(m):
            temp = dp[j + 1]
            if a[i] == b[j]:
                dp[j + 1] = prev + 1
            else:
                dp[j + 1] = max(dp[j + 1], dp[j])
            prev = temp

    return dp[m] / max_len


def levenshtein_similarity(a: List[str], b: List[str]) -> float:
    n, m = len(a), len(b)
    max_len = max(n, m)
    if max_len == 0:
        return 1.0

    dp = list(range(m + 1))

    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            old = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = old

    return 1.0 - dp[m] / max_len


def tag_pairs_jaccard(a: List[str], b: List[str]) -> float:
    

    set_a = set(a)
    set_b = set(b)

    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0

    return len(set_a & set_b) / len(set_a | set_b)


def position_match(a: List[str], b: List[str]) -> float:
    max_len = max(len(a), len(b))
    if max_len == 0:
        return 1.0

    return sum(x == y for x, y in zip(a, b)) / max_len