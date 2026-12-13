import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments, DataCollatorWithPadding

train_path = Path("data/processed/train.json")
val_path = Path("data/processed/val.json")
test_path = Path("data/processed/test.json")
extracted_path = Path("data/processed/extracted_aspects.json")

model_dir = Path("models/deberta_absa")
out_predictions_path = Path("data/processed/proposed_predictions.json")

label2id = {"negative": 0, "neutral": 1, "positive": 2}
id2label = {0: "negative", 1: "neutral", 2: "positive"}

class ABSASentimentDataset(Dataset):
    def __init__(self, pairs: list[dict], tokenizer, max_len: int = 64):
        self.encodings = tokenizer(
            [p["text"] for p in pairs],
            [p["term"] for p in pairs],
            truncation=True,
            max_length=max_len,
        )
        self.labels = [label2id[p["polarity"]] for p in pairs]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item

def build_pairs(json_path: Path) -> list[dict]:
    with open(json_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    pairs = []
    for rec in records:
        for asp in rec["aspects"]:
            pol = asp["polarity"].lower()
            if pol in label2id:
                pairs.append({
                    "text": rec["text"],
                    "term": asp["term"],
                    "polarity": pol,
                })
    return pairs

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    accuracy = (predictions == labels).mean()
    return {"accuracy": float(accuracy)}

def compute_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1

def predict_batch(texts: list[str], terms: list[str], tokenizer, model, device:torch.device) -> list[str]:
    if not texts:
        return []

    model.eval()
    predictions = []
    batch_size = 32

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        batch_terms = terms[i:i + batch_size]

        inputs = tokenizer(
            batch_texts,
            batch_terms,
            truncation=True,
            padding=True,
            max_length=64,
            return_tensors="pt",
        )

        with torch.no_grad():
            outputs = model(**inputs)
            batch_predictions = torch.argmax(outputs.logits, dim=-1).cpu().tolist()
            predictions.extend([id2label[idx] for idx in batch_predictions])

    return predictions

def main() -> None:
    device = torch.device("cpu")
    model_name = "distilbert-base-uncased"
    batch_size = 16
    epochs = 2

    print(f"Running on CPU | Model: {model_name} | Epochs: {epochs} | Batch size: {batch_size}")


    train_pairs = build_pairs(train_path)
    val_pairs = build_pairs(val_path)
    print(f"Train pairs: {len(train_pairs)} | Validation pairs: {len(val_pairs)}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=3,
        id2label=id2label,
        label2id=label2id,
    )

    train_dataset = ABSASentimentDataset(train_pairs, tokenizer)
    val_dataset = ABSASentimentDataset(val_pairs, tokenizer)

    training_args = TrainingArguments(
        output_dir=str(model_dir / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=3e-5,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        weight_decay=0.01,
        max_grad_norm=1.0,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        fp16=False,
        logging_steps=50,
        save_total_limit=1,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()

    model_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(model_dir)
    tokenizer.save_pretrained(model_dir)
    print(f"Saved trained model to {model_dir}")

    with open(extracted_path, "r", encoding="utf-8") as f:
        extracted_data = json.load(f)
    with open(test_path, "r", encoding="utf-8") as f:
        test_data = json.load(f)

    flat_texts, flat_terms, record_slices = [], [], []
    for rec in extracted_data:
        start_idx = len(flat_texts)
        for term in rec["extracted_terms"]:
            flat_texts.append(rec["text"])
            flat_terms.append(term)
        record_slices.append((start_idx, len(flat_texts)))

    flat_predictions = predict_batch(flat_texts, flat_terms, tokenizer, model.to(device), device)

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
            "predicted": pred_aspects
        })

        gold_pairs = {(a["term"].lower(), a["polarity"].lower()) for a in test_item["aspects"]}
        pred_pairs = {(a["term"].lower(), a["polarity"].lower()) for a in pred_aspects}

        e2e_tp += len(gold_pairs & pred_pairs)
        e2e_fp += len(pred_pairs - gold_pairs)
        e2e_fn += len(gold_pairs - pred_pairs)

    with open(out_predictions_path, "w", encoding="utf-8") as f:
        json.dump(proposed_predictions, f, ensure_ascii=False, indent=2)

    p, r, f1 = compute_f1(e2e_tp, e2e_fp, e2e_fn)
    print(f"End-to-end Results - Precision: {p:.4f}, Recall: {r:.4f}, F1: {f1:.4f}")
    print(f"Saved end-to-end predictions to {out_predictions_path}")

if __name__ == "__main__":
    main()

