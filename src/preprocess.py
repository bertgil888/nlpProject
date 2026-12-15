import json
import xml.etree.ElementTree as ET
from pathlib import Path
from sklearn.model_selection import train_test_split    

ROOT_DIR = Path(__file__).resolve().parent.parent
raw_data_path = ROOT_DIR / "data/raw"
processed_data_path = ROOT_DIR / "data/processed"
valid_polarities = {"positive", "negative", "neutral"}

def parse_semeval_xml(xml_path: Path) -> list[dict]:
    """Parse SemEval XML file into a clean list of sentence records"""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    records = []
    for sentence in root.findall("sentence"):
        sent_id= sentence.get("id")
        text_element = sentence.find("text")
        if text_element is None or not text_element.text:
            continue

        text = text_element.text.strip()
        aspect_terms = sentence.find("aspectTerms")
        if aspect_terms is None:
            continue

        aspects = []
        for aspect in aspect_terms.findall("aspectTerm"):
            term = aspect.get("term", "").strip()
            polarity = aspect.get("polarity", "").strip().lower()
            start = int(aspect.get("from", -1))
            end = int(aspect.get("to", -1))

            if term and polarity in valid_polarities:
                aspects.append({
                    "term": term,
                    "polarity": polarity,
                    "from": start,
                    "to": end
                })

        if aspects:
            records.append({
                "id": sent_id,
                "text": text,
                "aspects": aspects
            })

    return records

def save_json(data: list[dict], output_path: Path):
    """Save data to a JSON file"""
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


def main() -> None:
    train_xml_path = raw_data_path / "Restaurants_Train_v2.xml"
    test_xml_path = raw_data_path / "Restaurants_Test_Gold.xml"

    train_records = parse_semeval_xml(train_xml_path)
    test_records = parse_semeval_xml(test_xml_path)

    train_data, val_data = train_test_split(train_records, test_size=0.15, random_state=42)

    processed_data_path.mkdir(parents=True, exist_ok=True)
    
    save_json(train_data, processed_data_path / "train.json")
    save_json(val_data, processed_data_path / "val.json")
    save_json(test_records, processed_data_path / "test.json")

    print(f"Saved train.json: {len(train_data)} sentences")
    print(f"Saved val.json: {len(val_data)} sentences")
    print(f"Saved test.json: {len(test_records)} sentences")

if __name__ == "__main__":
    main()