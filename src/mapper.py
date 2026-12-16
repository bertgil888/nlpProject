from difflib import get_close_matches
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

CATEGORIES = [
    "Food",
    "Taste",
    "Portion",
    "Atmosphere",
    "Service",
    "Value/Price",
    "Cleanliness",
]

CATEGORY_KEYWORDS = {
    "Cleanliness": {
        "cleanliness", "hygiene", "sanitation", "bathroom", "restroom", "toilet",
        "washroom", "floor", "kitchen", "utensil", "utensils", "silverware",
        "cutlery", "napkin", "glass", "glasses", "plate", "plates", "dirt",
        "hair", "bug", "roach", "cockroach", "stain", "smell", "odor",
    },
    "Value/Price": {
        "price", "prices", "pricing", "cost", "value", "bill", "check", "tip",
        "deal", "deals", "money", "dollar", "dollars", "budget", "charge",
        "charges", "fee", "discount", "coupon", "worth", "rate", "rates",
    },
    "Portion": {
        "portion", "portions", "size", "sizes", "serving", "servings",
        "amount", "quantity", "plateful", "helping", "helpings", "refill",
        "refills", "ratio",
    },
    "Taste": {
        "taste", "flavor", "flavour", "flavors", "flavours", "seasoning",
        "spice", "spices", "spiciness", "aroma", "aftertaste", "texture",
        "freshness", "saltiness", "sweetness", "sauce", "sauces", "broth",
        "dressing", "marinade", "quality",
    },
    "Service": {
        "service", "waiter", "waiters", "waitress", "waitresses", "server",
        "servers", "staff", "host", "hostess", "manager", "bartender", "chef",
        "owner", "cashier", "employee", "employees", "crew", "wait", "waiting",
        "delivery", "order", "orders", "reservation", "reservations",
        "hospitality", "attitude", "attention", "speed",
    },
    "Atmosphere": {
        "atmosphere", "ambiance", "ambience", "vibe", "vibes", "decor",
        "decoration", "interior", "lighting", "music", "noise", "sound",
        "seating", "seat", "seats", "table", "tables", "booth", "patio",
        "view", "space", "room", "environment", "setting", "place", "spot",
        "location", "crowd", "layout", "design", "style", "mood", "rooftop",
    },
    "Food": {
        # General & Western
        "food", "dish", "dishes", "meal", "meals", "menu", "item", "items",
        "entree", "entrees", "appetizer", "appetizers", "starter", "starters",
        "main", "side", "sides", "dessert", "desserts", "drink", "drinks",
        "beverage", "beverages", "cocktail", "cocktails", "wine", "beer",
        "coffee", "tea", "juice", "water", "pasta", "pizza", "burger", "burgers",
        "steak", "chicken", "beef", "pork", "fish", "seafood", "salad", "bread",
        "fries", "sandwich", "taco", "tacos", "curry", "falafel", "meat",
        "veggies", "vegetables", "cheese", "cake", "pie", "breakfast", "brunch",
        "lunch", "dinner", "buffet", "ingredients", "tiramisu", "croissant",
        "gelato", "risotto", "lasagna", "wings", "ribs", "salmon", "shrimp",
        # Indonesian & Asian dishes
        "sushi", "roll", "rolls", "ramen", "noodle", "noodles", "rice", "soup",
        "bakmi", "mie", "nasi", "rendang", "sate", "satay", "soto", "bakso",
        "martabak", "ayam", "bebek", "pecel", "rawon", "gudeg", "pempek",
        "gado", "tempe", "tahu", "sambal", "kwetiau", "bihun", "capcay",
        "dimsum", "dumpling", "dumplings", "gyoza", "boba", "matcha", "katsu",
        "udon", "teriyaki", "bibimbap", "kimchi", "pho", "pad thai", "biryani",
        "naan", "kebab", "shawarma",
    },
}

CATEGORY_DESCRIPTIONS = {
    "Food": "restaurant food, dish, meal, cuisine, menu item, dessert, drink, pizza, sushi, pasta, noodles, steak",
    "Taste": "food taste, flavor, seasoning, spice, aroma, texture, sweetness, freshness, how the food tastes",
    "Portion": "portion size, serving size, amount of food, generous or small plate, quantity of food",
    "Atmosphere": "restaurant atmosphere, ambiance, vibe, decor, lighting, music, seating, rooftop, interior environment",
    "Service": "restaurant customer service, waiter, server, staff, host, sommelier, manager, hospitality, waiting time",
    "Value/Price": "price, cost, value for money, bill, check, affordable, expensive, overpriced, worth the money",
    "Cleanliness": "restaurant cleanliness, hygiene, sanitation, clean or dirty bathroom, table, floor, kitchen, utensils",
}

CLEANLINESS_MODIFIERS = {
    "clean", "dirty", "filthy", "spotless", "hygienic", "unhygienic",
    "messy", "sticky", "greasy", "sanitary", "unsanitary", "tidy", "grimy",
}
PRICE_MODIFIERS = {
    "cheap", "expensive", "overpriced", "affordable", "pricey", "costly",
    "reasonable", "inexpensive",
}
PORTION_MODIFIERS = {
    "huge", "tiny", "generous", "small", "big", "large", "massive",
    "skimpy", "filling", "meager", "plentiful",
}
TASTE_MODIFIERS = {
    "salty", "bland", "spicy", "sweet", "sour", "bitter", "flavorful",
    "flavourful", "tasteless", "overcooked", "undercooked", "burnt", "stale",
    "soggy", "rubbery", "crispy", "tender", "juicy", "savory", "delicious",
    "tasty", "yummy", "fresh",
}
FOOD_VERBS = {"eat", "order", "taste", "cook", "chew", "drink", "sip", "devour"}

PRIORITY_ORDER = [
    "Cleanliness",
    "Value/Price",
    "Portion",
    "Taste",
    "Service",
    "Atmosphere",
    "Food",
]

_KEYWORD_TO_CATEGORY = {
    kw: cat
    for cat in reversed(PRIORITY_ORDER)
    for kw in CATEGORY_KEYWORDS[cat]
}
_ALL_KEYWORDS = list(_KEYWORD_TO_CATEGORY.keys())

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_embed_tokenizer = None
_embed_model = None
_category_embeddings = None


def _encode(texts: list[str]) -> torch.Tensor:
    inputs = _embed_tokenizer(
        texts, padding=True, truncation=True, max_length=64, return_tensors="pt"
    )
    with torch.no_grad():
        outputs = _embed_model(**inputs)
    mask = inputs["attention_mask"].unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
    pooled = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
    return F.normalize(pooled, p=2, dim=1)


def _load_embedder() -> None:
    global _embed_tokenizer, _embed_model, _category_embeddings
    if _embed_model is None:
        _embed_tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL_NAME)
        _embed_model = AutoModel.from_pretrained(EMBED_MODEL_NAME, low_cpu_mem_usage=True)
        _embed_model.eval()
        _category_embeddings = _encode([CATEGORY_DESCRIPTIONS[c] for c in CATEGORIES])


def get_linked_context(term: str, doc=None) -> tuple[set[str], set[str]]:
    """Return (linked_modifiers, parent_verbs) for an aspect term using spaCy."""
    if doc is None:
        return set(), set()

    head_word = term.lower().split()[-1]
    mods, verbs = set(), set()
    for token in doc:
        if token.text.lower() == head_word or token.lemma_.lower() == head_word:
            if token.head.pos_ == "VERB":
                verbs.add(token.head.lemma_.lower())
            for child in token.children:
                if child.dep_ in {"amod", "compound"}:
                    mods.add(child.lemma_.lower())
            if token.dep_ in {"nsubj", "nsubjpass"}:
                if token.head.pos_ == "ADJ":
                    mods.add(token.head.lemma_.lower())
                for sibling in token.head.children:
                    if sibling.dep_ in {"acomp", "attr", "oprd"}:
                        mods.add(sibling.lemma_.lower())
    return mods, verbs


def semantic_match(term: str, threshold: float = 0.28) -> str:
    _load_embedder()
    scores = torch.matmul(_encode([term]), _category_embeddings.T).squeeze(0)
    best_idx = int(torch.argmax(scores).item())
    if float(scores[best_idx].item()) >= threshold:
        return CATEGORIES[best_idx]
    return "Other"


def map_term_to_category(term: str, doc=None, use_semantic: bool = True) -> str:
    """Map an aspect term to one of the 7 categories (or 'Other')."""
    lower_term = term.lower().strip()
    words = lower_term.split()
    word_set = set(words)
    mods, verbs = get_linked_context(lower_term, doc)

    # 1. Cleanliness override (e.g., "table was dirty", "plate was greasy")
    if mods & CLEANLINESS_MODIFIERS:
        return "Cleanliness"

    # 2. Find base category via exact keyword match
    base_category = None
    for category in PRIORITY_ORDER:
        keywords = CATEGORY_KEYWORDS[category]
        if lower_term in keywords or (word_set & keywords):
            base_category = category
            break

    # 3. Fuzzy typo match if no exact hit (catches 'waitter', 'ambynce', 'pastaa')
    if base_category is None:
        for w in words:
            if len(w) >= 4:
                cutoff = 0.78 if len(w) >= 5 else 0.84
                close = get_close_matches(w, _ALL_KEYWORDS, n=1, cutoff=cutoff)
                if close:
                    base_category = _KEYWORD_TO_CATEGORY[close[0]]
                    break

    # 4. Food vs Taste / Portion / Price modifier routing (Gap 2)
    if base_category == "Food":
        if mods & PRICE_MODIFIERS:
            return "Value/Price"
        if mods & PORTION_MODIFIERS:
            return "Portion"
        if mods & TASTE_MODIFIERS:
            return "Taste"
        return "Food"

    if base_category is not None:
        return base_category

    # 5. Syntactic context fallback for unknown local dishes (Gap 3: e.g. "klepon was delicious" / "ordered klepon")
    if mods & PRICE_MODIFIERS:
        return "Value/Price"
    if mods & PORTION_MODIFIERS:
        return "Portion"
    if mods & TASTE_MODIFIERS:
        return "Taste"
    if verbs & FOOD_VERBS:
        return "Food"

    # 6. Semantic embedding fallback (MiniLM)
    if use_semantic:
        return semantic_match(lower_term)

    return "Other"
