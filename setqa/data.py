"""Loading questions, parsing model lists, and matching answers to the gold set."""
import json
import os
import re
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = ("quest", "qampari", "wikidata")


def load(datasets=DATASETS, split=None):
    items = []
    for d in datasets:
        with open(os.path.join(ROOT, "data", f"{d}.jsonl"), encoding="utf-8") as f:
            items += [json.loads(l) for l in f]
    return [it for it in items if split is None or it["split"] == split]


# ---------------------------------------------------------------------------
# normalization and matching
# ---------------------------------------------------------------------------
def norm(s):
    """Case, accents, punctuation and a leading article do not matter."""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = s.replace("&", " and ")
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"^(the|a|an) ", "", s)


def strip_paren(s):
    return re.sub(r"\s*\([^)]*\)", "", s).strip()


class Matcher:
    """Maps a predicted string to the id of the gold answer it names (or None)."""

    def __init__(self, answers):
        self.index = {}
        for a in answers:
            for s in [a["name"], *a.get("aliases", [])]:
                for v in (s, strip_paren(s)):
                    k = norm(v)
                    if k and k not in self.index:
                        self.index[k] = a["id"]

    def __call__(self, pred):
        cands = [pred, strip_paren(pred)]
        # Fallback: if the model appended an inline gloss after a dash or colon, try the head
        for sep in (" — ", " – ", " - ", ": "):
            if sep in pred:
                head = pred.split(sep)[0].strip()
                cands.extend([head, strip_paren(head)])
        for v in cands:
            k = norm(v)
            if k in self.index:
                return self.index[k]
        return None


# ---------------------------------------------------------------------------
# parsing model output into a list of names
# ---------------------------------------------------------------------------
_BULLET = re.compile(r"^\s*(?:[-*•–]+|\d+[.)])\s*")
_PROB_TAG = re.compile(r"\s*[\(\[]\s*(?:prob(?:ability)?|p|confidence)\s*[:=][^)\]]*[\)\]]\s*$", re.I)
_LOWER_GLOSS = re.compile(r"\s+[-–—]\s+[a-z0-9].*$")


def parse_list(text, truncated=False):
    """One answer per line. If generation was cut by the budget, the last line may be
    incomplete and is dropped. Preserves colons and capitalized subtitles inside real titles
    (e.g. 'Avengers: Endgame', 'Mission: Impossible – Fallout')."""
    lines = text.split("\n")
    if truncated and lines:
        lines = lines[:-1]
    out = []
    for line in lines:
        if not _BULLET.match(line):
            continue                                   # only list items count as answers
        s = _BULLET.sub("", line).replace("**", "").strip()
        s = _PROB_TAG.sub("", s).strip()               # verbalized sampling probability tag
        s = re.sub(r"\s*\([^)]*\)\s*$", "", s).strip() # trailing parenthetical gloss
        s = _LOWER_GLOSS.sub("", s).strip()            # e.g. ' - born 1900'
        s = s.strip(" .,;:*\"'")
        if s and len(s) <= 120:
            out.append(s)
    return out


def dedup(preds, matcher):
    """Unique answers in order of first appearance; two strings naming the same gold entity
    count once. Returns [(string, gold_id_or_None)]."""
    seen, out = set(), []
    for p in preds:
        g = matcher(p)
        if g is None and not norm(p):
            continue
        k = g if g is not None else ("?", norm(p))
        if k not in seen:
            seen.add(k)
            out.append((p, g))
    return out
