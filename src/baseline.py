import json
from pathlib import Path
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

ROOT_DIR = Path(__file__).resolve().parent.parent
test_path = ROOT_DIR / "data/processed/test.json"
predictions_path = ROOT_DIR / "data/processed/baseline_predictions.json"
noun_tags = {"NN", "NNS", "NNP", "NNPS"}

def extract_noun_aspects(sentence: str) -> list[str]:
    """Extract noun aspects from a sentence using NLTK's POS tagging"""
    tokens = nltk.word_tokenize(sentence)
    pos_tags = nltk.pos_tag(tokens)

    aspects = []
    current_chunk = []

    for word, tag in pos_tags:
        if tag in noun_tags:
            current_chunk.append(word)
        else:
            if current_chunk:
                aspects.append(" ".join(current_chunk))
                current_chunk = []

    if current_chunk:
        aspects.append(" ".join(current_chunk))

    seen = set()
    unique_aspects = []
    for asp in aspects:
        key = asp.lower()
        if key not in seen:
            seen.add(key)
            unique_aspects.append(asp)

    return unique_aspects


def classify_vader_sentiment(sentence: str, sia: SentimentIntensityAnalyzer) -> str:
    """Maps VADER sentiment scores to 'positive', 'negative', or 'neutral'"""
    compound = sia.polarity_scores(sentence)["compound"]
    if compound >= 0.05:
        return "positive"
    elif compound <= -0.05:
        return "negative"   
    return "neutral"

def compute_f1(tp: int, fp: int, fn: int)-> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1

def main()-> None:
    with open(test_path, "r", encoding="utf-8") as f:
        test_data = json.load(f)

    sia = SentimentIntensityAnalyzer()
    predictions = []

    asp_tp = asp_fp = asp_fn = 0
    absa_tp = absa_fp = absa_fn = 0

    for item in test_data:
        text = item["text"]
        gold_aspects = item["aspects"]

        pred_terms = extract_noun_aspects(text)
        sent_polarity = classify_vader_sentiment(text, sia)
        pred_aspects = [{"term": t, "polarity": sent_polarity} for t in pred_terms]

        predictions.append({
            "id": item["id"],
            "text": text,
            "gold": gold_aspects,
            "predicted": pred_aspects
        })

        gold_terms_set = {a["term"].lower() for a in gold_aspects}
        pred_terms_set = {a["term"].lower() for a in pred_aspects}

        asp_tp += len(gold_terms_set & pred_terms_set)
        asp_fp += len(pred_terms_set - gold_terms_set)
        asp_fn += len(gold_terms_set - pred_terms_set)

        gold_pairs_set = {(a["term"].lower(), a["polarity"]) for a in gold_aspects}
        pred_pairs_set = {(a["term"].lower(), a["polarity"]) for a in pred_aspects}

        absa_tp += len(gold_pairs_set & pred_pairs_set)
        absa_fp += len(pred_pairs_set - gold_pairs_set)
        absa_fn += len(gold_pairs_set - pred_pairs_set)

    with open(predictions_path, "w", encoding="utf-8") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=4)

    asp_p, asp_r, asp_f1 = compute_f1(asp_tp, asp_fp, asp_fn)
    absa_p, absa_r, absa_f1 = compute_f1(absa_tp, absa_fp, absa_fn)

    print("=== Baseline (NLTK POS Nouns + VADER) Results ===")
    print(f"Aspect Extraction -> Precision: {asp_p:.4f} | Recall: {asp_r:.4f} | F1: {asp_f1:.4f}")
    print(f"End-to-End ABSA   -> Precision: {absa_p:.4f} | Recall: {absa_r:.4f} | F1: {absa_f1:.4f}")


if __name__ == "__main__":
    main()

