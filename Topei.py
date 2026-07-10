from collections import Counter
from itertools import combinations
import re
import string

import pandas as pd
from rapidfuzz import fuzz

#######################################         Topei Type Representation           ################################
def char_symbol(ch:str) -> str:
    if ch.isupper():
        return "A"
    elif ch.islower():
        return "a"
    elif ch.isdigit():
        return "0"
    elif ch == " ":
        return "s"
    return ch

def uncompressed_string(s:str) -> str:
    out = []
    for ch in s:
        out.append(char_symbol(ch))
    return "".join(out)

def compress_strings(seq) -> str:
    if not seq:
        return ""
    out=[]
    non_delimiters = ["A", "a", "0", "s"]

    last_char=None
    for letter in seq:
        if letter!=last_char or letter  not in non_delimiters:
            out.append(letter)
            last_char=letter
    return "".join(out)

def get_topei_rep(s: str) -> str:
    if not s:
        return ""
    mapped = [char_symbol(ch) for ch in s]
    return compress_strings(mapped)

def get_uncompressed_topei(s: str) -> str:
    if not s:
        return ""
    # Map every char: Upper->A, Lower->a, Digit->0, others stay same
    return "".join(char_symbol(ch) for ch in s)

#print(get_topei_rep("31.10.1517"))
#print(get_topei_rep("Europaplatz 1"))
#print(get_topei_rep("DATE@UNIVERSITY.edu"))

###################################################################################################################

def symbol_counts(strings:list[str]):
    return Counter(get_topei_rep(s) for s in strings)

def separators_of_symbol(s:str):
    s = get_uncompressed_topei(s)
    class_symbols = ["A", "a", "0", "s"]
    return [ch for ch in s if ch not in class_symbols]

#print(separators_of_symbol("0.0. 0", True))
#print(separators_of_symbol("Aa 0", True))
#print(separators_of_symbol("A@A.a"), False)

def get_blocks_by_separators(s: str):
    separators = set(separators_of_symbol(s))
    out = []
    current = ""

    for ch in s:
        if ch in separators:
            if current:
                out.append(current)
                current = ""
        else:
            current += ch

    if current:
        out.append(current)

    return out


def get_lengths_of_each_block(blocks:list[str]):
    return [len(block) for block in blocks]


def extract_structure(text):
    seps = separators_of_symbol(text)
    blocks = get_blocks_by_separators(text)

    return pd.Series([seps, blocks, len(blocks)])

def get_block_count(blocks:list[str]):
    return len(blocks)



################# pairwise features and dataset initialization for ML models #################

def get_index_to_cluster(ground_truth_list):
    index_to_cluster = {}
    for cluster_id, cluster in enumerate(ground_truth_list):
        for idx in cluster:
            index_to_cluster[idx] = cluster_id
    return index_to_cluster


def feat_symbol_sim(list1, list2):
    """
    Pairwise syntax feature: separator-pattern similarity between two sequences.

    Similarity is computed as:
        LCS length / max(len(seq1), len(seq2))
    where LCS is the longest common subsequence (order-preserving match).

    Inputs can be rows containing 'separators_of_symbol' or raw separator
    strings/lists.
    """

    seq1 = list1
    seq2 = list2
    max_len = max(len(seq1), len(seq2))

    if max_len == 0:
        return 1.0

    # Classic dynamic-programming LCS length.
    dp = [[0] * (len(seq2) + 1) for _ in range(len(seq1) + 1)]
    for i in range(1, len(seq1) + 1):
        for j in range(1, len(seq2) + 1):
            if seq1[i - 1] == seq2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    lcs_len = dp[len(seq1)][len(seq2)]
    return lcs_len / max_len

from Levenshtein import distance as levenshtein_distance

def symbol_edit_distance(symbol_list_1, symbol_list_2):
    """
    Pairwise syntax feature: edit distance between two sequences of symbols.

    Inputs can be lists of symbols.
    Returns the amount of edits needed.
    """
    str1 = "".join(symbol_list_1)
    str2 = "".join(symbol_list_2)

    return levenshtein_distance(str1, str2)

def edit_distance(str1, str2):
    """
    Pairwise syntax feature: edit distance between two strings.

    Inputs can be raw strings.
    Returns the amount of edits needed.
    """
    return levenshtein_distance(str1, str2)

def feat_compressed_ratio(str1, str2):
    """
    Pairwise syntax feature: similarity ratio on compressed TOPEI strings.

    Expects rows with a 'get_topei_rep' field.
    Returns a normalized score in [0, 1].
    """
    return fuzz.ratio(str1, str2) / 100.0

def symbol_ratio(symbol_list_1, symbol_list_2):
    """
    Pairwise syntax feature: similarity ratio between two sequences of symbols.

    Inputs can be lists of symbols.
    Returns a normalized score in [0, 1].
    """
    str1 = "".join(symbol_list_1)
    str2 = "".join(symbol_list_2)

    return fuzz.ratio(str1, str2) / 100.0


def feat_uncompressed_ratio(str1, str2):
    """
    Pairwise syntax feature: similarity ratio on uncompressed TOPEI strings.

    Expects rows with a 'get_uncompressed_topei' field.
    Returns a normalized score in [0, 1].
    """
    return fuzz.ratio(str1, str2) / 100.0


def get_compress_bigrams(string):
    seq = get_topei_rep(string)
    return [seq[i:i+2] for i in range(len(seq)-1)]

def get_compress_trigrams(string):
    seq = get_topei_rep(string)
    return [seq[i:i+3] for i in range(len(seq)-2)]

def get_uncompress_bigrams(string):
    seq = get_uncompressed_topei(string)
    return [seq[i:i+2] for i in range(len(seq)-1)]

def get_uncompress_trigrams(string):
    seq = get_uncompressed_topei(string)
    return [seq[i:i+3] for i in range(len(seq)-2)]

def get_jaccard_similarity(list1, list2):
    set1 = set(list1)
    set2 = set(list2)

    union = set1 | set2
    if not union:
        return 1.0

    intersection = set1 & set2
    return len(intersection) / len(union)

def get_ngrams(seq, n):
    seq = list(seq)
    return [tuple(seq[i:i+n]) for i in range(len(seq)-n+1)]

if __name__ == "__main__":
    print(get_jaccard_similarity(
        get_compress_bigrams("Mehringdamm 47, 10961 Berlin Germany"), 
        get_compress_bigrams("Mehringdamm 47, 10961 Berlin")
    ))