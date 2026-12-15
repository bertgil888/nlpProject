import json
from pathlib import Path
from collections import Counter

ROOT_DIR = Path(__file__).resolve().parent.parent
baseline_predictions_path = ROOT_DIR / "data/processed/baseline_predictions.json"
proposed_predictions_path = ROOT_DIR / "data/processed/proposed_predictions.json"
report_output_path = ROOT_DIR / "data/processed/evaluation_report.json"

labels = ["negative", "neutral", "positive"]

def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}

def evaluate_predictions(records: list[dict]) -> dict:
    ext_tp = ext_fp = ext_fn = 0
    e2e_tp = e2e_fp = e2e_fn = 0

    classification_counts = {label: {"tp": 0, "fp": 0, "fn": 0} for label in labels}
    confusion_matrix = {label: {l: 0 for l in labels} for label in labels}

    for record in records:
        gold_aspects = record.get("gold", [])
        pred_aspects = record.get("predicted", [])
        
        gold_terms = {asp["term"].lower() for asp in gold_aspects}
        pred_terms = {asp["term"].lower() for asp in pred_aspects}
        ext_tp += len(gold_terms & pred_terms)
        ext_fp += len(pred_terms - gold_terms)
        ext_fn += len(gold_terms - pred_terms)

        gold_pairs = {
            (asp["term"].lower(), asp["polarity"].lower()) for asp in gold_aspects if asp["polarity"].lower() in labels
        }
        pred_pairs = {
            (asp["term"].lower(), asp["polarity"].lower()) for asp in pred_aspects if asp["polarity"].lower() in labels
        }

        e2e_tp += len(gold_pairs & pred_pairs)
        e2e_fp += len(pred_pairs - gold_pairs)
        e2e_fn += len(gold_pairs - pred_pairs)

        for label in labels:
            g_labels = {term for term, pol in gold_pairs if pol == label}
            p_labels = {term for term, pol in pred_pairs if pol == label}
            classification_counts[label]["tp"] += len(g_labels & p_labels)
            classification_counts[label]["fp"] += len(p_labels - g_labels)
            classification_counts[label]["fn"] += len(g_labels - p_labels)

        gold_map = {asp["term"].lower(): asp["polarity"].lower() for asp in gold_aspects if asp["polarity"].lower() in labels}
        pred_map = {asp["term"].lower(): asp["polarity"].lower() for asp in pred_aspects if asp["polarity"].lower() in labels}
        for term in gold_map.keys() & pred_map.keys():
            confusion_matrix[gold_map[term]][pred_map[term]] += 1

    return {
        "extraction": prf(ext_tp, ext_fp, ext_fn),
        "end_to_end": prf(e2e_tp, e2e_fp, e2e_fn),
        "per_class": {label: prf(**classification_counts[label]) for label in labels},
        "confusion_matrix": confusion_matrix,
    }

def find_case_studies(baseline_records: list[dict], proposed_records: list[dict], limit: int = 5) -> list[dict]:
    wins = []
    for base_rec, prop_rec in zip(baseline_records, proposed_records):
        gold = {(asp["term"].lower(), asp["polarity"].lower()) for asp in prop_rec["gold"] if asp["polarity"].lower() in labels}
        b_pred = {(asp["term"].lower(), asp["polarity"].lower()) for asp in base_rec["predicted"]}
        p_pred = {(asp["term"].lower(), asp["polarity"].lower()) for asp in prop_rec["predicted"]}

        gold_polarities = {pol for _, pol in gold}
        if len(gold_polarities) >= 2 and gold.issubset(p_pred) and not gold.issubset(b_pred):
            wins.append({
                "text": prop_rec["text"],
                "gold": prop_rec["gold"],
                "baseline_predicted": base_rec["predicted"],
                "proposed_predicted": prop_rec["predicted"],
            })
            if len(wins) >= limit:
                break
    return wins

def main() -> None:
    if not baseline_predictions_path.exists() or not proposed_predictions_path.exists():
        raise FileNotFoundError("Make sure both baseline_predictions.json and proposed_predictions.json exist.")

    with open(baseline_predictions_path, "r", encoding="utf-8") as f:
        baseline_recs = json.load(f)
    with open(proposed_predictions_path, "r", encoding="utf-8") as f:
        proposed_recs = json.load(f)

    b_metrics = evaluate_predictions(baseline_recs)
    p_metrics = evaluate_predictions(proposed_recs)

    print("=" * 68)
    print("OVERALL PIPELINE COMPARISON (SemEval-2014 Task 4 Test Set)")
    print("=" * 68)
    print(f"{'Task & Metric':<28} {'Baseline':>12} {'Proposed':>12} {'Delta':>12}")
    print("-" * 68)
    for task_key, label in [("extraction", "Aspect Extraction"), ("end_to_end", "End-to-End ABSA")]:
        for m in ["precision", "recall", "f1"]:
            b_val = b_metrics[task_key][m]
            p_val = p_metrics[task_key][m]
            diff = p_val - b_val
            print(f"{label + ' ' + m.upper():<28} {b_val:>12.4f} {p_val:>12.4f} {diff:>+12.4f}")
        print("-" * 68)

    print("\nPER-CLASS END-TO-END F1 (Proposed vs. Baseline)")
    print("-" * 68)
    for lbl in labels:
        b_f1 = b_metrics["per_class"][lbl]["f1"]
        p_f1 = p_metrics["per_class"][lbl]["f1"]
        print(f"  {lbl.capitalize():<12} | Baseline F1: {b_f1:.4f} | Proposed F1: {p_f1:.4f} ({p_f1 - b_f1:+.4f})")

    print("\nPROPOSED CONFUSION MATRIX (Matched Aspect Terms: Rows=Gold, Cols=Pred)")
    print("-" * 68)
    header = f"{'Gold \\ Pred':<14}" + "".join(f"{lbl:>12}" for lbl in labels)
    print(header)
    for g in labels:
        row = f"{g:<14}" + "".join(f"{p_metrics['confusion_matrix'][g][p]:>12}" for p in labels)
        print(row)

    wins = find_case_studies(baseline_recs, proposed_recs, limit=5)
    print("\nQUALITATIVE WIN EXAMPLES (Mixed-Sentiment Reviews Fixed by Proposed)")
    print("-" * 68)
    for idx, w in enumerate(wins, 1):
        print(f"{idx}. Review: {w['text']}")
        print(f"   Gold     : {[(a['term'], a['polarity']) for a in w['gold']]}")
        print(f"   Baseline : {[(a['term'], a['polarity']) for a in w['baseline_predicted']]}")
        print(f"   Proposed : {[(a['term'], a['polarity']) for a in w['proposed_predicted']]}\n")

    summary = {
        "baseline": b_metrics,
        "proposed": p_metrics,
        "qualitative_wins": wins,
    }
    with open(report_output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"Saved full evaluation summary to {report_output_path}")


if __name__ == "__main__":
    main()