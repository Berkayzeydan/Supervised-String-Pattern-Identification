"""
NER_POS.py

Four order-preserving tagging functions for structural string abstraction:

1. spaCy NER using en_core_web_trf
2. Flair NER
3. spaCy POS using en_core_web_trf
4. Stanza POS

Each function takes a string and returns a list of tags in the order they appear.

Install dependencies, for example:

    pip install spacy flair stanza
    python -m spacy download en_core_web_trf

For Stanza, run once before first use:

    python -c "import stanza; stanza.download('en')"

Notes:
- spaCy's default English NER label for cities/countries is usually "GPE",
  so this file includes a small helper that tries to refine GPE into CITY/COUNTRY
  using optional GeoNamesCache if installed.
- Without gazetteers or domain-specific NER, most pretrained NER models do not
  reliably distinguish CITY from COUNTRY; they often return GPE/LOC.
"""

from __future__ import annotations

from functools import lru_cache
from typing import List
import pandas as pd


@lru_cache(maxsize=1)
def _flair_device():
    import torch

    return torch.device("cuda:0")






# -----------------------------
# 1. spaCy NER
# -----------------------------

@lru_cache(maxsize=1)
def _spacy_trf():
    import spacy

    return spacy.load("en_core_web_trf")


def spacy_ner_tags(text: str) -> List[str]:
    """
    Return ordered NER tags using spaCy en_core_web_trf.

    Example:
        spacy_ner_tags("Berlin, Germany")
        -> ["CITY", "COUNTRY"] if geonamescache refinement is available,
           otherwise often ["LOCATION", "LOCATION"] or ["GPE", "GPE"].
    """
    doc = _spacy_trf()(text)
    return [
            ent.label_.lower()
            for ent in doc.ents
        ]

# -----------------------------
# 2. Flair NER
# -----------------------------

@lru_cache(maxsize=1)
def _flair_tagger():
    import flair
    from flair.models import SequenceTagger

    flair.device = _flair_device()
    return SequenceTagger.load("ner")


def _flair_sentence_tags(sentence) -> List[str]:
    spans = sentence.get_spans("ner")
    spans = sorted(spans, key=lambda span: span.start_position)

    tags: List[str] = []
    for span in spans:
        raw_label = span.get_label("ner").value
        tags.append(raw_label.lower())

    return tags


def flair_ner_tags(text: str) -> List[str]:
    """
    Return ordered NER tags using Flair.

    Flair's default English NER model commonly emits labels like:
        LOC, PER, ORG, MISC

    Example:
        flair_ner_tags("Berlin, Germany")
        -> ["CITY", "COUNTRY"] if geonamescache refinement is available,
           otherwise likely ["LOCATION", "LOCATION"].
    """
    from flair.data import Sentence

    sentence = Sentence(text)
    tagger = _flair_tagger()
    tagger.predict(sentence)

    return _flair_sentence_tags(sentence)


def flair_ner_tags_batch(
    texts: List[str],
    mini_batch_size: int = 32,
) -> List[List[str]]:
    """
    Return ordered NER tags for multiple texts using Flair batch inference.

    Example:
        flair_ner_tags_batch(["Berlin, Germany", "OpenAI"])
        -> [["loc", "loc"], ["org"]]
    """
    if not texts:
        return []

    from flair.data import Sentence

    sentences = [Sentence(str(text)) for text in texts]
    tagger = _flair_tagger()
    tagger.predict(sentences, mini_batch_size=mini_batch_size)

    return [_flair_sentence_tags(sentence) for sentence in sentences]


def add_flair_tags_per_row(
    df: pd.DataFrame,
    text_col: str = "0",
    output_col: str = "flair_NER_tags",
    mini_batch_size: int = 32,
) -> pd.DataFrame:
    texts = df[text_col].astype(str).tolist()
    flair_tags = flair_ner_tags_batch(
        texts=texts,
        mini_batch_size=mini_batch_size,
    )

    df = df.copy()
    df[output_col] = flair_tags
    return df


# -----------------------------
# 3. spaCy POS
# -----------------------------

def spacy_pos_tags(text: str) -> List[str]:
    """
    Return ordered POS tags using spaCy en_core_web_trf.

    Example:
        spacy_pos_tags("Berlin Germany")
        -> ["propn", "propn"]

    Punctuation is skipped by default.
    """
    doc = _spacy_trf()(text)
    return [token.pos_.lower() for token in doc if not token.is_space and not token.is_punct]


# -----------------------------
# 4. Stanza POS
# -----------------------------

@lru_cache(maxsize=1)
def _stanza_pipeline():
    import stanza

    return stanza.Pipeline(
        lang="en",
        processors="tokenize,pos",
        tokenize_no_ssplit=True,
        verbose=False,
    )


def stanza_pos_tags(text: str) -> List[str]:
    """
    Return ordered POS tags using Stanza.

    Example:
        stanza_pos_tags("Berlin Germany")
        -> ["propn", "propn"]

    Punctuation is skipped by default.
    """
    doc = _stanza_pipeline()(text)

    tags: List[str] = []
    for sentence in doc.sentences:
        for word in sentence.words:
            if word.upos != "PUNCT":
                tags.append(word.upos.lower())

    return tags

# -----------------------------
# 5. GLiNER semantic tags
# -----------------------------

@lru_cache(maxsize=1)
def _gliner_model():
    from gliner import GLiNER

    return GLiNER.from_pretrained(
        "gliner-community/gliner_medium-v2.5",
        map_location="cuda:0",
    )


def gliner_semantic_tags(
    text: str,
    labels: List[str],
    threshold: float = 0.5,
) -> List[str]:
    """
    Return ordered semantic tags using GLiNER with dynamic labels.

    labels should come from your LLM-discovered domain tag set.

    Example:
        labels = ["city", "country", "year"]
        gliner_semantic_tags("Berlin, Germany", labels)
        -> ["city", "country"]
    """
    if not labels:
        return []

    clean_labels = [
        str(label).strip().lower()
        for label in labels
        if str(label).strip()
    ]

    if not clean_labels:
        return []

    model = _gliner_model()

    entities = model.predict_entities(
        text,
        clean_labels,
        threshold=threshold,
    )

    entities = sorted(
        entities,
        key=lambda ent: ent.get("start", 0),
    )

    return [
        str(ent["label"]).lower().replace(" ", "_")
        for ent in entities
    ]


def gliner_semantic_tags_batch(
    texts: List[str],
    labels: List[str],
    threshold: float = 0.5,
) -> List[List[str]]:
    """
    Return ordered semantic tags for multiple texts using GLiNER batch inference.

    Example:
        labels = ["city", "country", "year"]
        gliner_semantic_tags_batch(["Berlin, Germany", "2024"], labels)
        -> [["city", "country"], ["year"]]
    """
    if not texts or not labels:
        return []

    clean_labels = [
        str(label).strip().lower()
        for label in labels
        if str(label).strip()
    ]

    if not clean_labels:
        return []

    model = _gliner_model()

    batched_entities = model.inference(
        texts,
        clean_labels,
        threshold=threshold,
    )

    ordered_tags: List[List[str]] = []
    for entities in batched_entities:
        entities = sorted(
            entities,
            key=lambda ent: ent.get("start", 0),
        )
        ordered_tags.append(
            [
                str(ent["label"]).lower().replace(" ", "_")
                for ent in entities
            ]
        )

    return ordered_tags

def add_gliner_tags_per_row(
    df: pd.DataFrame,
    text_col: str = "0",
    labels: list[str] | None = None,
    threshold: float = 0.5,
) -> pd.DataFrame:
    
    texts = df[text_col].astype(str).tolist()

    gliner_tags = gliner_semantic_tags_batch(
        texts=texts,
        labels=labels,
        threshold=threshold,
    )

    df = df.copy()
    df["gliner_semantic_tags"] = gliner_tags
    return df

if __name__ == "__main__":
    examples = [
        "Berlin Germany",
        "Berlin, Germany",
        "Antalya, Türkiye",
        "OpenAI, San Francisco",
    ]

    # for example in examples:
    #     print(f"\nInput: {example}")
    #     print("spaCy POS: ", spacy_pos_tags(example))
    #     print("spaCy NER: ", spacy_ner_tags(example))

    #     # Uncomment after installing Flair / Stanza models:
    #     print("Flair NER:", flair_ner_tags(example))
    #     print("Stanza POS:", stanza_pos_tags(example))
    #     print("GLiNER Semantic:", gliner_semantic_tags(example, ["city", "country", "organization"]))

    print(
        "GLiNER Semantic Batch:",
        gliner_semantic_tags_batch(
            examples,
            ["city", "country", "organization"],
        ),
    )