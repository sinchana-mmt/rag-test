import csv
import os
from app.config import settings

_SYNONYMS: dict[str, list[str]] = {}


def load_glossary() -> dict[str, list[str]]:
    global _SYNONYMS
    path = settings.glossary_path
    if not os.path.exists(path):
        _SYNONYMS = _default_glossary()
        return _SYNONYMS

    _SYNONYMS = {}
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            user_term = row.get("user_term", "").strip().lower()
            doc_term = row.get("doc_term", "").strip().lower()
            if user_term and doc_term:
                _SYNONYMS.setdefault(doc_term, []).append(user_term)
    return _SYNONYMS


def _default_glossary() -> dict[str, list[str]]:
    return {
        "reel": ["spool", "roll"],
        "digitrail label": ["sticker", "tag"],
        "bin": ["rack", "location", "shelf"],
        "iqc": ["qc", "quality check", "inspection"],
        "pr": ["grn", "po receipt", "receipt", "purchase receipt"],
        "parts in": ["inward", "capture", "scan in"],
        "pending store": ["put away", "storing", "binning"],
        "push to system": ["send to erp", "sync", "upload to erp"],
        "erp data sync": ["send to erp", "sync", "upload to erp"],
        "pending audits": ["reel audit", "label check", "verification"],
        "label audit verification": ["reel audit", "label check", "verification"],
        "existing stock clearance": ["old stock", "existing stock", "legacy"],
        "old stock upload": ["old stock", "existing stock", "legacy"],
        "kaynes unique id": ["kuid", "kaynes id", "reel id"],
        "msl": ["msd", "moisture"],
        "pick list msd re-audit": ["msd", "moisture"],
    }


def expand_query(query: str) -> str:
    q_lower = query.lower()
    additions = []
    for doc_term, user_terms in _SYNONYMS.items():
        for ut in user_terms:
            if ut in q_lower and doc_term not in q_lower:
                additions.append(doc_term)
                break
        if doc_term in q_lower:
            for ut in user_terms:
                if ut not in q_lower:
                    additions.append(ut)
                    break
    if additions:
        return query + " " + " ".join(additions)
    return query
