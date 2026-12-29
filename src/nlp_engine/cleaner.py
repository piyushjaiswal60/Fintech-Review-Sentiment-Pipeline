"""Unicode-preserving text preparation for Google Play reviews."""

import re
import unicodedata

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
_HTML_RE = re.compile(r"<[^>]+>")
_CONTROL_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
_SPACE_RE = re.compile(r"\s+")


def clean_text(raw_text: str) -> str:
    """Normalize text while retaining Indian scripts, punctuation and emoji.

    The source text in public.reviews is never changed; this is a temporary
    string for classification only.
    """
    if raw_text is None:
        return ""

    text = unicodedata.normalize("NFKC", str(raw_text)).casefold()
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = _HTML_RE.sub(" ", text)
    text = _CONTROL_RE.sub("", text)
    text = text.replace("\r", " ").replace("\n", " ").replace("\t", " ")

    kept = []
    for char in text:
        category = unicodedata.category(char)
        if category[0] in {"L", "M", "N", "P", "S"} or char.isspace():
            kept.append(char)
        else:
            kept.append(" ")

    return _SPACE_RE.sub(" ", "".join(kept)).strip()
