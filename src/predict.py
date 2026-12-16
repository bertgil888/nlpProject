import gc
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from src.extractor import extract_aspects, load_spacy_model
from src.mapper import map_term_to_category
from src.normalizer import normalize_review
from src.train_extractor import get_device

ROOT_DIR = Path(__file__).resolve().parent.parent
model_dir = ROOT_DIR / "models/deberta_absa"
model_source = str(model_dir) if (model_dir / "config.json").exists() else "yangheng/deberta-v3-base-absa-v1.1"

device = get_device()
nlp = load_spacy_model()
tokenizer = AutoTokenizer.from_pretrained(model_source)
model = AutoModelForSequenceClassification.from_pretrained(
    model_source,
    low_cpu_mem_usage=True,
).to(device)
model.eval()
gc.collect()


def analyze_review(text: str) -> dict:
    clean_text = normalize_review(text.strip())
    if not clean_text:
        return {"text": text, "aspects": [], "overall_sentiment": "neutral"}

    aspects = extract_aspects(clean_text, nlp, include_implicit=True)
    if not aspects:
        return {"text": text, "aspects": [], "overall_sentiment": "neutral"}

    doc = nlp(clean_text)

    inputs = tokenizer(
        [clean_text] * len(aspects),
        aspects,
        truncation=True,
        padding=True,
        max_length=256,
        return_tensors="pt",
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).cpu()
        pred_ids = torch.argmax(probs, dim=-1).tolist()

    results = []
    for term, pred_id, prob_row in zip(aspects, pred_ids, probs.tolist()):
        results.append({
            "term": term,
            "category": map_term_to_category(term, doc),
            "polarity": model.config.id2label[pred_id].lower(),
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
            print(f"  - {item['term']:<18} [{item['category']:<11}] -> {item['polarity'].upper():<8} (conf: {item['confidence']:.2f})")


if __name__ == "__main__":
    main()
