import json
from pathlib import Path
import spacy
from transformers import AutoTokenizer, AutoModelForTokenClassification
from src.train_extractor import decode_spans, model_dir as BIO_MODEL_DIR, get_device
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
test_path = ROOT_DIR / "data/processed/test.json"
out_path = ROOT_DIR / "data/processed/extracted_aspects.json"

generic_stop_nouns = {
    "time", "times", "day", "days", "night", "nights", "evening", "morning",
    "afternoon", "week", "month", "year", "today", "yesterday", "tomorrow",
    "thing", "things", "something", "anything", "everything", "nothing",
    "way", "lot", "lots", "bit", "kind", "sort", "type", "part", "rest",
    "people", "person", "friend", "friends", "family", "husband", "wife",
    "guy", "guys", "man", "woman", "everyone", "someone", "one", "ones",
    "minute", "minutes", "hour", "hours", "second", "seconds",
}

opinion_dep_roles = {
    "nsubj",
    "nsubjpass",
    "dobj",
    "attr",
    "conj",
    "appos"
}

def load_spacy_model(model_name: str = "en_core_web_sm"):
    try:
        return spacy.load(model_name)
    except OSError:
        raise RuntimeError(f"Spacy model '{model_name}' not found. Please install it using 'python -m spacy download {model_name}'.")

def expand_compound_noun(token) -> str:
    parts = [token]
    for child in token.lefts:
        if child.dep_ in {"compound", "flat"} and child.pos_ in {"NOUN", "PROPN", "ADJ"}:
            parts.append(child)
    parts.sort(key=lambda x: x.i)
    return " ".join(x.text for x in parts)

def is_opinion_target(token) -> bool:
    for child in token.children:
        if child.dep_ in {"amod", "acl", "relcl"}:
            return True

    if token.dep_ in opinion_dep_roles:
        head = token.head
        if head.pos_ == "ADJ":
            return True
        if head.pos_ in {"VERB", "AUX"}:
            return True

    if token.dep_ == "pobj" and token.head.dep_ == "prep":
        grandparent = token.head.head
        if grandparent.pos_ in {"ADJ", "NOUN"}:
            return True

    return False

def extract_spacy_aspects(sentence: str, nlp) -> list[str]:
    doc = nlp(sentence)
    candidates = []
    consumed_indices = set()

    for token in sorted(doc, key=lambda x: x.i, reverse=True):
        if token.i in consumed_indices:
            continue
        if token.pos_ not in {"NOUN", "PROPN"}:
            continue
        if token.lemma_.lower() in generic_stop_nouns:
            continue

        if is_opinion_target(token):
            for child in token.lefts:
                if child.dep_ in {"compound", "flat"} and child.pos_ in {"NOUN", "PROPN", "ADJ"}:
                    consumed_indices.add(child.i)
            phrase = expand_compound_noun(token).strip()
            if phrase and phrase.lower() not in generic_stop_nouns:
                candidates.append((token.i, phrase))

    candidates.sort(key=lambda x: x[0])
    unique_aspects = []
    seen = set()
    for _, phrase in candidates:
        key = phrase.lower()
        if key not in seen:
            seen.add(key)
            unique_aspects.append(phrase)

    return unique_aspects

IMPLICIT_CUE_TO_ASPECT = {
    # Value/Price
    "expensive": "price", "overpriced": "price", "cheap": "price",
    "pricey": "price", "affordable": "price", "costly": "price",
    "inexpensive": "price", "reasonable": "price",
    # Service
    "slow": "service", "rude": "service", "attentive": "service",
    "friendly": "service", "unfriendly": "service", "helpful": "service",
    "polite": "service", "impolite": "service", "prompt": "service",
    # Taste
    "delicious": "taste", "tasty": "taste", "bland": "taste",
    "yummy": "taste", "salty": "taste", "spicy": "taste",
    "flavorful": "taste", "tasteless": "taste", "overcooked": "taste",
    "undercooked": "taste", "burnt": "taste", "stale": "taste",
    # Cleanliness
    "dirty": "cleanliness", "filthy": "cleanliness", "clean": "cleanliness",
    "spotless": "cleanliness", "hygienic": "cleanliness", "sticky": "cleanliness",
    "greasy": "cleanliness", "messy": "cleanliness",
    # Atmosphere
    "cozy": "atmosphere", "noisy": "atmosphere", "loud": "atmosphere",
    "crowded": "atmosphere", "romantic": "atmosphere", "cramped": "atmosphere",
    # Portion
    "filling": "portion", "skimpy": "portion", "generous": "portion",
}

_bio_tokenizer = None
_bio_model = None
_bio_device = None


def _load_bio_extractor():
    global _bio_tokenizer, _bio_model, _bio_device
    if _bio_model is None and (BIO_MODEL_DIR / "config.json").exists():
        _bio_device = get_device()
        _bio_tokenizer = AutoTokenizer.from_pretrained(BIO_MODEL_DIR, use_fast=True)
        _bio_model = AutoModelForTokenClassification.from_pretrained(BIO_MODEL_DIR).to(_bio_device)
        _bio_model.eval()
    return _bio_tokenizer, _bio_model, _bio_device


def extract_implicit_aspects(doc, existing_terms: list[str]) -> list[str]:
    """Detect implicit aspects from standalone adjectives (e.g. 'Too expensive and slow!')."""
    existing_words = {w for t in existing_terms for w in t.lower().split()}
    implicit = []
    seen = {t.lower() for t in existing_terms}

    for token in doc:
        lemma = token.lemma_.lower()
        if token.pos_ not in {"ADJ", "ADV", "VERB"} or lemma not in IMPLICIT_CUE_TO_ASPECT:
            continue

        # Skip if this adjective already modifies an extracted noun
        head_is_extracted = token.dep_ == "amod" and token.head.text.lower() in existing_words
        subj_is_extracted = any(
            c.dep_ in {"nsubj", "nsubjpass"} and c.text.lower() in existing_words
            for c in token.head.children
        ) or any(
            c.dep_ in {"nsubj", "nsubjpass"} and c.text.lower() in existing_words
            for c in token.children
        )
        if head_is_extracted or subj_is_extracted:
            continue

        aspect = IMPLICIT_CUE_TO_ASPECT[lemma]
        if aspect not in seen:
            seen.add(aspect)
            implicit.append(aspect)

    return implicit


def extract_aspects(sentence: str, nlp=None, include_implicit: bool = False) -> list[str]:
    """Main extractor: uses trained BIO model if available, else spaCy; optionally adds implicit aspects."""
    tokenizer, model, device = _load_bio_extractor()

    if model is not None:
        enc = tokenizer(sentence, truncation=True, max_length=128, return_offsets_mapping=True, return_tensors="pt")
        offsets = enc.pop("offset_mapping")[0].tolist()
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            pred_ids = torch.argmax(model(**enc).logits[0], dim=-1).cpu().tolist()
        terms = decode_spans(sentence, pred_ids, offsets)
    else:
        if nlp is None:
            nlp = load_spacy_model()
        terms = extract_spacy_aspects(sentence, nlp)

    if include_implicit:
        if nlp is None:
            nlp = load_spacy_model()
        doc = nlp(sentence)
        terms.extend(extract_implicit_aspects(doc, terms))

    return terms

def compute_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1

def main() -> None:
    nlp = load_spacy_model()

    with open(test_path, "r", encoding="utf-8") as f:
        test_data = json.load(f)

    tp = fp = fn = 0
    results = []

    for item in test_data:
        text = item["text"]
        gold_aspects = item["aspects"]
        pred_terms = extract_spacy_aspects(text, nlp)

        results.append({
            "id": item["id"],
            "text": text,
            "gold_terms": [a["term"] for a in gold_aspects],
            "extracted_terms": pred_terms
        })

        gold_terms_set = {a["term"].lower() for a in gold_aspects}
        pred_terms_set = {t.lower() for t in pred_terms}

        tp += len(gold_terms_set & pred_terms_set)
        fp += len(pred_terms_set - gold_terms_set)
        fn += len(gold_terms_set - pred_terms_set)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    p, r, f1 = compute_f1(tp, fp, fn)
    print("=== Proposed Extractor (spaCy Dependency Parsing) Results ===")
    print(f"Aspect Extraction -> Precision: {p:.4f} | Recall: {r:.4f} | F1: {f1:.4f}")
    print(f"Saved extracted test aspects to {out_path}")

if __name__ == "__main__":
    main()