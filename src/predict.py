from pathlib import Path
import spacy
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_dir = Path("models/deberta_absa")
id2label = {0: "negative", 1: "neutral", 2: "positive"}

nlp = spacy.load("en_core_web_sm")
tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForSequenceClassification.from_pretrained(model_dir)
model.eval()

def extract_aspects(text: str) -> list[str]:
    doc = nlp(text)
    aspects = []
    seen = set()

    for token in doc:
        if token.pos_ in {"NOUN", "PROPN"} and token.dep_ in {"nsubj", "dobj", "pobj", "attr", "conj", "ROOT"}:
            compounds = [child.text for child in token.lefts if child.dep_ == "compound"]
            phrase = " ".join(compounds + [token.text]).strip()
            key = phrase.lower()
            if key not in seen and not token.is_stop:
                seen.add(key)
                aspects.append(phrase)
    return aspects

def analyze_review(text: str)-> dict:
    text = text.strip()
    if not text:
        return {"text": text, "aspects": [], "overall_sentiment": "neutral"}

    aspects = extract_aspects(text)
    if not aspects:
        return {"text": text, "aspects": [], "overall_sentiment": "neutral"}

    inputs = tokenizer(
        [text] * len(aspects),
        aspects,
        truncation=True,
        padding=True,
        max_length=64,
        return_tensors="pt",
    )

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)
        pred_ids = torch.argmax(probs, dim=-1).tolist()

    results = []
    for term, pred_id, prob_row in zip(aspects, pred_ids, probs.tolist()):
        results.append({
            "term": term,
            "polarity": id2label[pred_id],
            "confidence": round(prob_row[pred_id], 4),
        })

    polarities = {r["polarity"] for r in results}
    if "positive" in polarities and "negative" in polarities:
        overall = "mixed"
    elif "positive" in polarities:
        overall = "positive"
    elif "negative" in polarities:
        overall = "negative"
    else:
        overall = "neutral"

    return {
        "text": text,
        "aspects": results,
        "overall_sentiment": overall,
    }

def main() -> None:
    print("ABSA Interactive CLI Demo (type 'quit' to exit)")
    print("-" * 55)
    while True:
        review = input("\nEnter a restaurant review: ").strip()
        if review.lower() in {"quit", "exit", "q"}:
            break
        output = analyze_review(review)
        if not output["aspects"]:
            print("No clear restaurant aspects detected.")
            continue

        print(f"Overall Sentiment: {output['overall_sentiment'].upper()}")
        for item in output["aspects"]:
            print(f"  - {item['term']:<20} -> {item['polarity'].upper():<8} (conf: {item['confidence']:.2f})")


if __name__ == "__main__":
    main()

