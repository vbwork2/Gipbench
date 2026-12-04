"""Deterministic Vietnamese unaccented syllable lexicon and CS error classifier."""

import json
from pathlib import Path
import re
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple
import unicodedata

REPO_ROOT = Path(__file__).resolve().parents[1]

VI_DIACRITIC_CHARS = set(
    "àáảãạăằắẳẵặâầấẩẫậ"
    "èéẻẽẹêềếểễệ"
    "ìíỉĩị"
    "òóỏõọôồốổỗộơờớởỡợ"
    "ùúủũụưừứửữự"
    "ỳýỷỹỵ"
    "đ"
    "ÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬ"
    "ÈÉẺẼẸÊỀẾỂỄỆ"
    "ÌÍỈĨỊ"
    "ÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢ"
    "ÙÚỦŨỤƯỪỨỬỮỰ"
    "ỲÝỶỸỴ"
    "Đ"
)

# Common English words whose ASCII spelling coincides with valid unaccented Vietnamese syllables.
EN_VI_COLLISION_WHITELIST: Set[str] = {
    "code", "can", "ban", "may", "ten", "cam", "anh", "con", "van", "bin",
    "run", "log", "bug", "git", "ram", "bot", "api", "app", "web", "mac",
    "man", "men", "met", "mat", "map", "max", "min", "mix", "mod", "mon",
    "net", "new", "not", "now", "num", "nut", "pan", "pat", "pay", "pen",
    "pet", "pin", "pop", "pot", "pro", "pub", "put", "rat", "raw", "ray",
    "red", "rep", "rim", "rip", "rob", "rod", "rom", "rot", "row", "rub",
    "rug", "sad", "sat", "say", "sea", "set", "sin", "sip", "sit", "six",
    "son", "sum", "sun", "tab", "tag", "tan", "tap", "tar", "tax", "tea",
    "tie", "tin", "tip", "toe", "ton", "top", "toy", "try", "tub", "van",
    "vat", "vet", "via", "win", "wit", "yen", "yet", "zip",
    "aim", "air", "ale", "all", "and", "ant", "any", "ape", "apt", "arc",
    "are", "arm", "art", "ash", "ate", "awe", "axe", "aye",
    "bad", "bag", "bar", "bat", "bay", "bed", "bee", "bet", "bid", "big",
    "bit", "boa", "bob", "bog", "boo", "bow", "box", "boy", "bud", "bum",
    "bun", "bus", "but", "buy", "bye",
    "cab", "cad", "cap", "car", "cat", "cob", "cod", "cog", "cop", "cot",
    "cow", "cox", "coy", "cry", "cub", "cud", "cue", "cup", "cur", "cut",
    "dab", "dad", "dam", "dan", "day", "den", "dew", "did", "die", "dig",
    "dim", "din", "dip", "doc", "doe", "dog", "don", "dot", "dry", "dub",
    "dud", "due", "dug", "duo", "dye",
    "ear", "eat", "ebb", "ego", "elf", "elk", "elm", "end", "era", "eve",
    "eye", "fan", "far", "fat", "fax", "fed", "fee", "fen", "few", "fig",
    "fin", "fir", "fit", "fix", "fly", "foe", "fog", "for", "fox", "fry",
    "fun", "fur", "gag", "gal", "gap", "gas", "gay", "gel", "gem", "get",
    "gin", "god", "got", "gum", "gun", "gut", "guy", "gym",
    "had", "hag", "ham", "hap", "hat", "hay", "hem", "hen", "her", "hew",
    "hex", "hey", "hid", "him", "hip", "his", "hit", "hob", "hog", "hop",
    "hot", "how", "hub", "hue", "hug", "hum", "hut",
    "ice", "icy", "ill", "imp", "ink", "inn", "ion", "ire", "irk", "its",
    "ivy", "jab", "jag", "jam", "jar", "jaw", "jay", "jet", "jig", "job",
    "jog", "jot", "joy", "jug", "jut",
    "keg", "ken", "key", "kid", "kin", "kit",
    "lab", "lac", "lad", "lag", "lam", "lap", "law", "lax", "lay", "lea",
    "led", "lee", "leg", "let", "lid", "lie", "lip", "lit", "lob", "log",
    "lop", "lot", "low", "lug", "lye",
    "mad", "mag", "mar", "maw", "mid", "mob", "mom", "moo", "mop", "mow",
    "mud", "mug", "mum",
    "nab", "nag", "nap", "nay", "nib", "nil", "nip", "nit", "nod", "nor",
    "now", "nun", "oaf", "oak", "oar", "oat", "odd", "ode", "off", "oft",
    "ohm", "oil", "old", "one", "opt", "orb", "ore", "our", "out", "ova",
    "owe", "owl", "own",
    "pad", "pal", "pap", "par", "paw", "pea", "pee", "peg", "pep", "per",
    "pew", "phi", "pic", "pie", "pig", "pit", "ply", "pod", "poi", "pol",
    "pow", "pry", "pug", "pun", "pup", "pus",
    "qua", "rad", "rag", "ran", "rap", "rat", "rev", "rib", "rid", "rig",
    "roe", "rot", "rue", "rum", "rut", "rye",
    "sac", "sag", "sap", "saw", "sax", "sea", "sec", "see", "sew", "she",
    "shy", "sib", "sir", "sis", "ski", "sky", "sly", "sob", "sod", "son",
    "sop", "sot", "sow", "soy", "spa", "spy", "sty", "sub", "sue", "sup",
    "tad", "tam", "tat", "tea", "ted", "tee", "the", "thy", "tic", "tit",
    "tod", "tom", "too", "tor", "tot", "tow", "toy", "tux", "two",
    "urn", "use", "vee", "vet", "vex", "vie", "vow",
    "wad", "wag", "wan", "war", "was", "wax", "way", "wed", "wee", "wet",
    "who", "why", "wig", "woe", "wok", "won", "woo", "wow", "wry",
    "yak", "yam", "yap", "yaw", "yea", "yes", "yew", "yin", "yip", "you",
    "yow", "zag", "zap", "zed", "zen", "zig", "zit", "zoo",
}


def strip_all_marks(text: str) -> str:
    """Strip all Vietnamese tone and vowel diacritics (NFD) and map đ -> d."""
    s = unicodedata.normalize("NFC", text or "").lower().replace("đ", "d")
    nfd = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def has_vi_diacritic(word: str) -> bool:
    return any(ch in VI_DIACRITIC_CHARS for ch in unicodedata.normalize("NFC", word or ""))


def _build_vietnamese_unaccented_syllables() -> Set[str]:
    """Generate orthographic tone-stripped Vietnamese syllables + corpus VI_MONO vocabulary."""
    syllables: Set[str] = set()

    # Orthographic Vietnamese onsets (stripped of đ -> d)
    onsets = [
        "", "b", "c", "ch", "d", "g", "gh", "gi", "h", "k", "kh", "l", "m",
        "n", "ng", "ngh", "nh", "p", "ph", "qu", "r", "s", "t", "th", "tr", "v", "x",
    ]
    # Standard Vietnamese rimes after stripping vowel diacritics (a/ă/â -> a, e/ê -> e, o/ô/ơ -> o, u/ư -> u)
    rimes = [
        # Open rimes
        "a", "e", "i", "y", "o", "u",
        "ai", "ao", "au", "ay",
        "eo", "eu",
        "ia", "ie", "iu",
        "oa", "oai", "oao", "oay", "oe", "oeo", "oi",
        "ua", "uai", "uay", "ue", "ui", "uo", "uoi", "uou", "uu", "uy", "uya", "uyu",
        "ye", "yeu",
        # Nasal / stop codas
        "ac", "ach", "am", "an", "ang", "anh", "ap", "at",
        "ec", "ech", "em", "en", "eng", "enh", "ep", "et",
        "ic", "ich", "iem", "ien", "iep", "iet", "im", "in", "inh", "ip", "it",
        "oac", "oach", "oam", "oan", "oang", "oanh", "oap", "oat",
        "oc", "oem", "oen", "oet", "om", "on", "ong", "op", "ot",
        "uac", "uan", "uang", "uat", "uc", "uech", "uen", "uet", "um", "un", "ung", "up", "ut",
        "uoc", "uom", "uon", "uong", "uop", "uot",
        "uych", "uyen", "uyet", "uyn", "uynh", "uyp", "uyt",
        "yem", "yen", "yep", "yet",
    ]

    front_vowels = ("e", "i", "y")
    for onset in onsets:
        for rime in rimes:
            if onset in ("k", "gh", "ngh") and not rime.startswith(front_vowels):
                continue
            if onset in ("c", "g", "ng") and rime.startswith(front_vowels):
                continue
            if onset == "qu" and rime.startswith(("u", "o")):
                continue
            if onset == "gi" and rime.startswith(("i", "y")):
                # Vietnamese uses "gi" + "a/e/o/u..." or standalone "gi" (already covered by g + i -> gi)
                continue
            if onset == "p" and rime not in ("a", "an", "ang", "e", "en", "et", "i", "in", "o", "op", "u"):
                # 'p' initial in Vietnamese mostly appears in loanwords / phonetic forms (pin, pa, pe...)
                continue
            syllables.add(onset + rime)

    # Common orthographic / loanword syllables & standalone gi
    syllables.update({"gi", "gin", "gip", "gia", "giao", "giang", "giap", "giat", "giem", "gien", "gieo", "giet", "gio", "gioi", "gion", "giong", "giu", "giua", "giuc", "giup", "giut"})

    # Augment from ground-truth VI_MONO words in locked train.jsonl
    train_split = REPO_ROOT / "exp/deepjoiner/splits/train.jsonl"
    if train_split.is_file():
        tag_re = re.compile(r"<en>.*?</en>", re.DOTALL)
        for line in train_split.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("stratum") == "S_EN_VI_ACCENT":
                continue
            raw = tag_re.sub(" ", row.get("text_tagged") or "")
            for tok in re.findall(r"[a-zA-ZÀ-ỹđĐ]+", raw):
                stripped = strip_all_marks(tok)
                if stripped.isascii() and stripped.isalpha() and len(stripped) <= 7:
                    syllables.add(stripped)

    return syllables


VI_UNACCENTED_SYLLABLES: Set[str] = _build_vietnamese_unaccented_syllables()


def is_vi_unaccented_syllable(word: str) -> bool:
    """Return True if every space/hyphen-split syllable of pure-ASCII word is a valid VI syllable."""
    w = unicodedata.normalize("NFC", (word or "").strip()).lower()
    if not w or not w.isascii():
        return False
    parts = [p for p in re.split(r"[\s-]+", w) if p]
    if not parts:
        return False
    return all(p.isalpha() and p in VI_UNACCENTED_SYLLABLES for p in parts)


def _char_edit_distance(a: str, b: str) -> int:
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[m]


def is_trivial_en_variant(ref_w: str, hyp_w: str) -> bool:
    """Reject trivial English inflections/plurals or 1-char non-VI-phonetic typos."""
    r = (ref_w or "").strip().lower()
    h = (hyp_w or "").strip().lower()
    if not r or not h:
        return False
    if r == h:
        return True

    # Standard English inflections / suffixes
    for suf in ("s", "es", "ed", "d", "ing", "er", "ers", "ly"):
        if h == r + suf or r == h + suf:
            return True
    if r.endswith("y") and h == r[:-1] + "ies":
        return True
    if h.endswith("y") and r == h[:-1] + "ies":
        return True

    # Keep known Vietnamese phonetic simplifications like check -> chec (-ck -> -c)
    if r.endswith("ck") and h == r[:-1]:
        return False

    # Reject 1-character typos (e.g. missing/extra single letter in an English word)
    if _char_edit_distance(r, h) <= 1 and len(r) >= 4 and len(h) >= 4:
        return True

    return False


def classify_cs_error(
    ref_w: str,
    hyp_words_span: Sequence[str],
    sp=None,
    token_taxonomy: Optional[Sequence[str]] = None,
) -> str:
    """Classify an English reference word outcome into CS_PASS or one of 4 CS_FAIL_* buckets."""
    r = (ref_w or "").strip().lower()
    cleaned_hyp = [w.strip().lower() for w in hyp_words_span if w and w.strip()]
    if not cleaned_hyp:
        return "CS_FAIL_DELETION"

    primary_hyp = cleaned_hyp[0]
    if primary_hyp == r:
        return "CS_PASS"

    # 1. Accented Vietnamese diacritics in aligned hyp word or adjacent inserted syllable
    for cw in cleaned_hyp:
        if has_vi_diacritic(cw):
            return "CS_FAIL_PHONETIC_ACCENTED"
        if sp is not None and token_taxonomy is not None:
            # Check raw piece taxonomy if available (respecting case if needed by trying lower/upper)
            ids = sp.encode(cw)
            if any(token_taxonomy[tid] == "VI_DIACRITIC" for tid in ids if 0 <= tid < len(token_taxonomy)):
                return "CS_FAIL_PHONETIC_ACCENTED"

    # 2. Unaccented Vietnamese phonetic approximation (pure ASCII, valid VI syllable(s), not trivial EN inflection/typo)
    joined_hyp = " ".join(cleaned_hyp)
    if (
        primary_hyp != r
        and is_vi_unaccented_syllable(joined_hyp)
        and not is_trivial_en_variant(r, primary_hyp)
    ):
        # If single-word hyp is a different valid English collision word and differs by 1 char, exclude as English subword
        if len(cleaned_hyp) == 1 and primary_hyp in EN_VI_COLLISION_WHITELIST and _char_edit_distance(r, primary_hyp) <= 1:
            return "CS_FAIL_SUBWORD_EN"
        return "CS_FAIL_PHONETIC_UNACCENTED"

    return "CS_FAIL_SUBWORD_EN"


def _run_self_test() -> None:
    assert len(VI_UNACCENTED_SYLLABLES) >= 2000, f"Too few syllables: {len(VI_UNACCENTED_SYLLABLES)}"
    pos_cases = [
        ("code", ["cot"]),
        ("cache", ["ket"]),
        ("file", ["phai"]),
        ("team", ["tim"]),
        ("check", ["chec"]),
        ("deploy", ["di", "loi"]),
    ]
    for r, h in pos_cases:
        res = classify_cs_error(r, h)
        assert res == "CS_FAIL_PHONETIC_UNACCENTED", f"Expected CS_FAIL_PHONETIC_UNACCENTED for {r}->{h}, got {res}"

    neg_cases = [
        ("test", ["tests"]),
        ("code", ["coded"]),
    ]
    for r, h in neg_cases:
        res = classify_cs_error(r, h)
        assert res == "CS_FAIL_SUBWORD_EN", f"Expected CS_FAIL_SUBWORD_EN for {r}->{h}, got {res}"

    assert classify_cs_error("can", ["can"]) == "CS_PASS"
    assert classify_cs_error("deploy", ["đi", "ploi"]) == "CS_FAIL_PHONETIC_ACCENTED"
    assert classify_cs_error("deploy", []) == "CS_FAIL_DELETION"
    print(f"vi_lexicon self-test passed ({len(VI_UNACCENTED_SYLLABLES)} unaccented VI syllables).")


if __name__ == "__main__":
    _run_self_test()
