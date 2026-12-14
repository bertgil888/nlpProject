import re

SLANG_MAP = {
    "w8er": "waiter",
    "w8ers": "waiters",
    "w8ress": "waitress",
    "w8": "wait",
    "svc": "service",
    "srvc": "service",
    "srvce": "service",
    "delish": "delicious",
    "resto": "restaurant",
    "ambynce": "ambiance",
    "ambnce": "ambiance",
    "pricy": "pricey",
    "exp": "expensive",
    "bfast": "breakfast",
    "restrm": "restroom",
    "bthrm": "bathroom",
    "fav": "favorite",
    "fave": "favorite",
    # Common Indonesian review terms
    "makanan": "food",
    "pelayanan": "service",
    "harga": "price",
    "porsi": "portion",
    "suasana": "atmosphere",
    "bersih": "clean",
    "kotor": "dirty",
    "enak": "delicious",
    "mahal": "expensive",
    "murah": "cheap",
}

_SLANG_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in SLANG_MAP) + r")\b",
    flags=re.IGNORECASE,
)


def normalize_review(text: str) -> str:
    """Collapse stretched letters (e.g. 'foooood' -> 'food') and expand common slang."""
    # Collapse 3+ repeated letters to 2 (preserves valid doubles like 'food', 'good')
    cleaned = re.sub(r"([a-zA-Z])\1{2,}", r"\1\1", text)
    # Expand slang / abbreviations while keeping punctuation intact
    cleaned = _SLANG_PATTERN.sub(lambda m: SLANG_MAP[m.group(0).lower()], cleaned)
    return cleaned.strip()
