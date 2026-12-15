import json
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForTokenClassification

ROOT_DIR = Path(__file__).resolve().parent.parent
train_path = ROOT_DIR / "data/processed/train.json"
val_path = ROOT_DIR / "data/processed/val.json"
test_path = ROOT_DIR / "data/processed/test.json"
out_path = ROOT_DIR / "data/processed/extracted_aspects.json"
model_dir = ROOT_DIR / "models/aspect_extractor"

MODEL_NAME = "bert-base-uncased"
LABEL2ID = {"O": 0, "B-ASP": 1, "I-ASP": 2}
ID2LABEL = {0: "O", 1: "B-ASP", 2: "I-ASP"}


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def align_bio_labels(text: str, aspects: list[dict], offsets: list[tuple[int, int]]) -> list[int]:
    spans = sorted((a["from"], a["to"]) for a in aspects if a["from"] >= 0 and a["to"] > a["from"])
    labels = []
    started = set()

    for start, end in offsets:
        if start == end:
            labels.append(-100)
            continue

        tag = LABEL2ID["O"]
        for idx, (s, e) in enumerate(spans):
            if start < e and end > s:
                if idx not in started:
                    tag = LABEL2ID["B-ASP"]
                    started.add(idx)
                else:
                    tag = LABEL2ID["I-ASP"]
                break
        labels.append(tag)
    return labels


def decode_spans(text: str, pred_ids: list[int], offsets: list[tuple[int, int]]) -> list[str]:
    spans = []
    cur_start, cur_end = None, None

    for tag_id, (start, end) in zip(pred_ids, offsets):
        if start == end:
            if cur_start is not None:
                spans.append(text[cur_start:cur_end])
                cur_start, cur_end = None, None
            continue

        if tag_id == LABEL2ID["B-ASP"]:
            if cur_start is not None:
                spans.append(text[cur_start:cur_end])
            cur_start, cur_end = start, end
        elif tag_id == LABEL2ID["I-ASP"]:
            if cur_start is not None:
                cur_end = end
            else:
                cur_start, cur_end = start, end
        else:
            if cur_start is not None:
                spans.append(text[cur_start:cur_end])
                cur_start, cur_end = None, None

    if cur_start is not None:
        spans.append(text[cur_start:cur_end])

    seen, unique = set(), []
    for s in spans:
        cleaned = s.strip(" \t\n.,:;!?\"'()")
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            unique.append(cleaned)
    return unique


class AspectBIODataset(Dataset):
    def __init__(self, records: list[dict], tokenizer, max_length: int = 128):
        self.items = []
        for rec in records:
            enc = tokenizer(
                rec["text"],
                truncation=True,
                max_length=max_length,
                return_offsets_mapping=True,
            )
            labels = align_bio_labels(rec["text"], rec["aspects"], enc["offset_mapping"])
            self.items.append({
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
                "labels": labels,
            })

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        return self.items[idx]


def make_collate_fn(pad_token_id: int):
    def collate(batch: list[dict]) -> dict:
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids, attention_mask, labels = [], [], []
        for x in batch:
            pad = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_token_id] * pad)
            attention_mask.append(x["attention_mask"] + [0] * pad)
            labels.append(x["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
    return collate


def predict_records(records: list[dict], tokenizer, model, device: torch.device) -> tuple[list[list[str]], float, float, float]:
    model.eval()
    all_preds = []
    tp = fp = fn = 0

    for rec in records:
        text = rec["text"]
        enc = tokenizer(text, truncation=True, max_length=128, return_offsets_mapping=True, return_tensors="pt")
        offsets = enc.pop("offset_mapping")[0].tolist()
        enc = {k: v.to(device) for k, v in enc.items()}

        with torch.no_grad():
            logits = model(**enc).logits[0]
            pred_ids = torch.argmax(logits, dim=-1).cpu().tolist()

        pred_terms = decode_spans(text, pred_ids, offsets)
        all_preds.append(pred_terms)

        gold_set = {a["term"].lower() for a in rec["aspects"]}
        pred_set = {t.lower() for t in pred_terms}
        tp += len(gold_set & pred_set)
        fp += len(pred_set - gold_set)
        fn += len(gold_set - pred_set)

    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return all_preds, p, r, f1


def main() -> None:
    device = get_device()
    epochs = 3
    batch_size = 16
    lr = 3e-5
    print(f"Training BIO Aspect Extractor on {device} | Model: {MODEL_NAME} | Epochs: {epochs}")

    train_records = json.load(open(train_path, "r", encoding="utf-8"))
    val_records = json.load(open(val_path, "r", encoding="utf-8"))
    test_records = json.load(open(test_path, "r", encoding="utf-8"))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).to(device)

    train_loader = DataLoader(
        AspectBIODataset(train_records, tokenizer),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=make_collate_fn(tokenizer.pad_token_id),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    best_val_f1 = -1.0
    model_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            if step % 25 == 0 or step == len(train_loader):
                print(f"  Epoch {epoch} | Step {step}/{len(train_loader)} | Loss: {loss.item():.4f}", flush=True)

        _, vp, vr, vf1 = predict_records(val_records, tokenizer, model, device)
        print(f"Epoch {epoch}/{epochs} | Loss: {total_loss / len(train_loader):.4f} | Val P: {vp:.4f} R: {vr:.4f} F1: {vf1:.4f}")

        if vf1 > best_val_f1:
            best_val_f1 = vf1
            model.save_pretrained(model_dir)
            tokenizer.save_pretrained(model_dir)

    print(f"\nLoaded best checkpoint (Val F1: {best_val_f1:.4f}) -> evaluating on Test Set...")
    best_model = AutoModelForTokenClassification.from_pretrained(model_dir).to(device)
    test_preds, tp_p, tp_r, tp_f1 = predict_records(test_records, tokenizer, best_model, device)

    results = [
        {
            "id": rec["id"],
            "text": rec["text"],
            "gold_terms": [a["term"] for a in rec["aspects"]],
            "extracted_terms": preds,
        }
        for rec, preds in zip(test_records, test_preds)
    ]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    print(f"=== BIO Aspect Extractor (Test Set) ===")
    print(f"Precision: {tp_p:.4f} | Recall: {tp_r:.4f} | F1: {tp_f1:.4f}")
    print(f"Saved model to {model_dir} and predictions to {out_path}")


if __name__ == "__main__":
    main()
