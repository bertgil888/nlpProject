import json
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score, f1_score

ROOT_DIR = Path(__file__).resolve().parent.parent
test_path = ROOT_DIR / "data/processed/test.json"
extracted_path = ROOT_DIR / "data/processed/extracted_aspects.json"
out_predictions_path = ROOT_DIR / "data/processed/proposed_predictions.json"

MODEL_NAME = "yangheng/deberta-v3-base-absa-v1.1"


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def compute_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def predict_batch(
    texts: list[str],
    terms: list[str],
    tokenizer,
    model,
    device: torch.device,
    batch_size: int = 32,
) -> list[str]:
    if not texts:
        return []

    model.eval()
    predictions = []

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        batch_terms = terms[i:i + batch_size]

        inputs = tokenizer(
            batch_texts,
            batch_terms,
            truncation=True,
            padding=True,
            max_length=256,
            return_tensors="pt",
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            batch_pred_ids = torch.argmax(outputs.logits, dim=-1).cpu().tolist()
            predictions.extend([model.config.id2label[idx].lower() for idx in batch_pred_ids])

    return predictions


def main() -> None:
    device = get_device()
    print(f"Running on {device} | Model: {MODEL_NAME}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).to(device)

    with open(extracted_path, "r", encoding="utf-8") as f:
        extracted_data = json.load(f)
    with open(test_path, "r", encoding="utf-8") as f:
        test_data = json.load(f)

    # 1. Standalone Sentiment Evaluation on Gold Test Aspects
    gold_texts, gold_terms, gold_labels = [], [], []
    for item in test_data:
        for asp in item["aspects"]:
            gold_texts.append(item["text"])
            gold_terms.append(asp["term"])
            gold_labels.append(asp["polarity"].lower())

    gold_preds = predict_batch(gold_texts, gold_terms, tokenizer, model, device)
    sent_acc = accuracy_score(gold_labels, gold_preds)
    sent_macro_f1 = f1_score(gold_labels, gold_preds, average="macro")
    print(f"Gold-Aspect Sentiment -> Accuracy: {sent_acc:.4f} | Macro-F1: {sent_macro_f1:.4f}")

    # 2. End-to-End ABSA Predictions on spaCy Extracted Aspects
    flat_texts, flat_terms, record_slices = [], [], []
    for rec in extracted_data:
        start_idx = len(flat_texts)
        for term in rec["extracted_terms"]:
            flat_texts.append(rec["text"])
            flat_terms.append(term)
        record_slices.append((start_idx, len(flat_texts)))

    flat_predictions = predict_batch(flat_texts, flat_terms, tokenizer, model, device)

    e2e_tp = e2e_fp = e2e_fn = 0
    proposed_predictions = []

    for rec, test_item, (start_idx, end_idx) in zip(extracted_data, test_data, record_slices):
        pred_aspects = [
            {"term": term, "polarity": pol}
            for term, pol in zip(flat_terms[start_idx:end_idx], flat_predictions[start_idx:end_idx])
        ]

        proposed_predictions.append({
            "id": test_item["id"],
            "text": test_item["text"],
            "gold": test_item["aspects"],
            "predicted": pred_aspects,
        })

        gold_pairs = {(a["term"].lower(), a["polarity"].lower()) for a in test_item["aspects"]}
        pred_pairs = {(a["term"].lower(), a["polarity"].lower()) for a in pred_aspects}

        e2e_tp += len(gold_pairs & pred_pairs)
        e2e_fp += len(pred_pairs - gold_pairs)
        e2e_fn += len(gold_pairs - pred_pairs)

    with open(out_predictions_path, "w", encoding="utf-8") as f:
        json.dump(proposed_predictions, f, ensure_ascii=False, indent=2)

    p, r, f1 = compute_f1(e2e_tp, e2e_fp, e2e_fn)
    print(f"End-to-End ABSA       -> Precision: {p:.4f} | Recall: {r:.4f} | F1: {f1:.4f}")
    print(f"Saved predictions to {out_predictions_path}")


if __name__ == "__main__":
    main()