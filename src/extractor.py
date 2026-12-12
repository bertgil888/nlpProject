import json
from pathlib import Path
import spacy

test_path = Path("data/processed/test.json")
out_path = Path("data/processed/extracted_aspects.json")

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