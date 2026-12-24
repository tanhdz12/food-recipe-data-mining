"""Phase 2. Ingredient phrases: normalisation and matching of free-text lines."""
import re

DROP = set("""fresh freshly chopped diced sliced minced shredded grated crushed peeled large small medium
boneless skinless lean extra organic uncooked raw cooked cracked coarsely finely thinly coarse fine
of a an the to taste for optional about good quality whole""".split())
KEEP_WHOLE = {"milk", "wheat", "grain", "egg", "eggs", "chicken"}      # "whole milk" is not "milk"
UNITS = set("""cup cups tablespoon tablespoons teaspoon teaspoons tbsp tsp pound pounds lb lbs ounce ounces oz
g kg ml l quart quarts pint pints gallon can cans jar package packages pkg bunch bunches sprig sprigs clove
cloves stick sticks slice slices piece pieces pinch dash inch inches head heads stalk stalks box bag""".split())
IRREGULAR = {"leaves": "leaf", "loaves": "loaf", "halves": "half", "cookies": "cookie", "brownies": "brownie",
             "molasses": "molasses", "hummus": "hummus", "asparagus": "asparagus", "couscous": "couscous",
             "swiss": "swiss", "grits": "grits", "chilies": "chili", "chiles": "chile", "calves": "calf",
             "knives": "knife", "anchovies": "anchovy", "veggies": "veggie", "smoothies": "smoothie"}


def singular(w):
    if w in IRREGULAR:
        return IRREGULAR[w]
    if len(w) <= 3 or w.endswith(("ss", "us", "is")):
        return w
    if w.endswith("ies"):
        return w[:-3] + "y"
    if w.endswith("oes"):
        return w[:-2]
    if w.endswith(("shes", "ches", "xes")):
        return w[:-2]
    return w[:-1] if w.endswith("s") else w


def tokens(text):
    text = re.sub(r"\([^)]*\)", " ", text.lower().replace("&", " and "))
    return re.findall(r"[a-zà-ÿ]+", text.replace("'s", "").replace("'", ""))


def normalize(phrase):
    """'lemons, juice of' -> 'lemon juice', 'fresh ground black pepper' -> 'ground black pepper'."""
    m = re.match(r"^(.*?),\s*(juice|zest|rind|peel)\b", phrase.lower())
    toks = tokens(f"{m.group(1)} {m.group(2)}" if m else phrase)
    out = [t for i, t in enumerate(toks)
           if t not in DROP or (t == "whole" and i + 1 < len(toks) and toks[i + 1] in KEEP_WHOLE)]
    return " ".join(singular(t) for t in out)


def normalize_list(items):
    """Unique normalised phrases in order; 'salt and pepper' counts as two ingredients."""
    seen = {}
    for it in items:
        p = normalize(it)
        if re.fullmatch(r"(\w+ )?salt and (\w+ ){0,2}pepper", p):
            parts = ["salt", "pepper"]
        else:
            parts = [p]
        for q in parts:
            if q:
                seen[q] = None
    return list(seen)


def match_line(line, vocab, max_len=5):
    """Longest known phrases inside a free-text line such as '2 cups chopped onions, divided'."""
    def scan(text):
        toks = normalize(" ".join(t for t in tokens(text) if t not in UNITS)).split()
        found, i = [], 0
        while i < len(toks):
            for n in range(min(max_len, len(toks) - i), 0, -1):
                p = " ".join(toks[i:i + n])
                if p in vocab:
                    found.append(p)
                    i += n
                    break
            else:
                i += 1
        return found
    line = re.sub(r"\([^)]*\)", " ", line)
    return scan(line.split(",")[0]) or scan(line)
