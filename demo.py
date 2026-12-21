"""
Dyslexia-aware Spanish sentence corrector.

Pipeline
  1. Spelling stage: for every unknown word, generate candidates with
       - SymSpell (edit distance up to 3)
       - a Spanish phonetic key (catches b/v, h, ll/y, c/z/s, g/j, qu/k ...)
     and score them with a dyslexia-weighted edit distance + word frequency.
  2. Context stage: rerank candidates with a Spanish masked LM (BETO).
  3. Grammar stage: run LanguageTool on the already-fixed text.

Run:
  python corrector_app.py
  python corrector_app.py --cli
  python corrector_app.py --no-lm
  python corrector_app.py --distincion
"""

import argparse
import re
import unicodedata

# Tunable settings
LM_NAME = "dccuchile/bert-base-spanish-wwm-cased"
DICT_SIZE = 50_000        # words used as correction candidates
KNOWN_ZIPF_MIN = 2.0      # words at/above this frequency are treated as valid
MAX_EDIT = 3              # SymSpell max edit distance (for longer words)
MAX_COST = 3.0            # never accept a candidate farther than this (weighted)
MAX_CANDS = 8             # candidates passed to the language model
SWEEPS = 2                # LM passes over the sentence

LM_WEIGHT = 1.0
FREQ_WEIGHT = 0.5
COST_WEIGHT = 2.0

# Dyslexia-weighted edit distance
_SUB_COST = {}
for _pairs, _cost in [
    ("bv bd bp dq pq cs cz sz ck qk gj ly yi", 0.4),   # sound/shape confusions
    ("mn", 0.5),
]:
    for _p in _pairs.split():
        _SUB_COST[frozenset(_p)] = _cost
_VOWELS = set("aeiou")
TRANSPOSE_COST = 0.5


def _base(c: str) -> str:
    return unicodedata.normalize("NFD", c)[0]


def _sub(a: str, b: str) -> float:
    if a == b:
        return 0.0
    if _base(a) == _base(b):          # accent / n-ñ difference
        return 0.2
    c = _SUB_COST.get(frozenset((a, b)))
    if c is not None:
        return c
    if a in _VOWELS and b in _VOWELS:
        return 0.7
    return 1.0


def _indel(s: str, k: int) -> float:
    c = s[k]
    if c == "h":                      # silent h is often dropped/added
        return 0.3
    if (k > 0 and s[k - 1] == c) or (k + 1 < len(s) and s[k + 1] == c):
        return 0.5                    # doubled / undoubled letter (rr, ll...)
    return 1.0


def weighted_distance(a: str, b: str) -> float:
    n, m = len(a), len(b)
    d = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0] = d[i - 1][0] + _indel(a, i - 1)
    for j in range(1, m + 1):
        d[0][j] = d[0][j - 1] + _indel(b, j - 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best = min(
                d[i - 1][j - 1] + _sub(a[i - 1], b[j - 1]),
                d[i - 1][j] + _indel(a, i - 1),
                d[i][j - 1] + _indel(b, j - 1),
            )
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                best = min(best, d[i - 2][j - 2] + TRANSPOSE_COST)
            d[i][j] = best
    return d[n][m]

# Phonetic key
def phonetic_key(word: str, seseo: bool = True) -> str:
    s = word.lower().replace("ñ", "N")
    s = "".join(c for c in unicodedata.normalize("NFD", s)
                if unicodedata.category(c) != "Mn")
    s = s.replace("ch", "X").replace("ll", "y").replace("qu", "k")
    s = re.sub(r"gu(?=[ei])", "G", s)
    soft = "s" if seseo else "z"
    s = re.sub(r"c(?=[ei])", soft, s)
    s = s.replace("z", soft).replace("c", "k")
    s = s.replace("h", "").replace("v", "b")
    s = re.sub(r"rr", "R", s)
    s = re.sub(r"^r|(?<=[nls])r", "R", s)
    s = re.sub(r"g(?=[ei])", "j", s).replace("G", "g")
    return re.sub(r"(.)\1+", r"\1", s)

# Helpers
_WORD_RE = re.compile(r"^[^\W\d_]+$")


def match_case(orig: str, cand: str) -> str:
    if len(orig) > 1 and orig.isupper():
        return cand.upper()
    if orig[:1].isupper():
        return cand[:1].upper() + cand[1:]
    return cand


def at_sentence_start(tokens, i) -> bool:
    prev = "".join(tokens[:i]).rstrip(" \t¿¡\"'«(")
    return prev == "" or prev[-1] in ".!?\n"

# Masked-LM context scorer
class ContextScorer:
    MAX_CTX = 100

    def __init__(self, model_name: str = LM_NAME):
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForMaskedLM.from_pretrained(model_name).eval()

    def score(self, left: str, candidates: list, right: str) -> list:
        """Log-probability of each candidate filling the gap between left and right."""
        torch, tok = self.torch, self.tok
        left_ids = tok.encode(left, add_special_tokens=False)[-self.MAX_CTX:]
        right_ids = tok.encode(right, add_special_tokens=False)[: self.MAX_CTX]
        out = []
        with torch.no_grad():
            for cand in candidates:
                cand_ids = tok.encode(cand, add_special_tokens=False)
                if not cand_ids:
                    out.append(-1e9)
                    continue
                k = len(cand_ids)
                ids = ([tok.cls_token_id] + left_ids + [tok.mask_token_id] * k
                       + right_ids + [tok.sep_token_id])
                start = 1 + len(left_ids)
                logits = self.model(torch.tensor([ids])).logits[0]
                logp = torch.log_softmax(logits[start:start + k], dim=-1)
                out.append(sum(logp[t, cand_ids[t]].item() for t in range(k)))
        return out

# Main corrector
class DyslexiaCorrector:
    def __init__(self, use_lm: bool = True, seseo: bool = True):
        import language_tool_python
        from symspellpy import SymSpell
        from wordfreq import top_n_list, zipf_frequency

        self.lt_module = language_tool_python
        self.zipf = lambda w: zipf_frequency(w, "es")
        self.seseo = seseo

        print("Building dictionary...")
        self.sym = SymSpell(max_dictionary_edit_distance=MAX_EDIT, prefix_length=6)
        self.phon = {}
        valid = re.compile(r"^[a-záéíóúüñ]+$")
        added = 0
        for w in top_n_list("es", DICT_SIZE * 3):
            if added >= DICT_SIZE:
                break
            if not valid.match(w) or (len(w) < 2 and w not in "ayoeu"):
                continue
            z = self.zipf(w)
            if z < KNOWN_ZIPF_MIN:
                continue
            self.sym.create_dictionary_entry(w, max(1, int(10 ** z)))
            self.phon.setdefault(phonetic_key(w, seseo), []).append(w)
            added += 1
        for k in self.phon:
            self.phon[k] = sorted(self.phon[k], key=self.zipf, reverse=True)[:15]

        self.lm = None
        if use_lm:
            try:
                print("Loading language model (first run downloads it)...")
                self.lm = ContextScorer()
            except Exception as e:
                print(f"[warning] LM unavailable, using spelling scores only: {e}")

        print("Initializing LanguageTool...")
        self.lt = language_tool_python.LanguageTool("es")

    def close(self):
        self.lt.close()

    # stage 1: candidates
    def _needs_fix(self, tokens, i) -> bool:
        w = tokens[i]
        if len(w) < 2 or not _WORD_RE.match(w):
            return False
        if w[0].isupper() and not w.isupper() and not at_sentence_start(tokens, i):
            return False                          # probably a proper noun
        return self.zipf(w.lower()) < KNOWN_ZIPF_MIN

    def _candidates(self, word: str) -> list:
        from symspellpy import Verbosity

        d = 1 if len(word) <= 3 else 2 if len(word) <= 6 else MAX_EDIT
        cands = {s.term for s in self.sym.lookup(word, Verbosity.ALL, max_edit_distance=d)}
        cands.update(self.phon.get(phonetic_key(word, self.seseo), []))
        scored = []
        for c in cands:
            cost = weighted_distance(word, c)
            if cost <= MAX_COST:
                scored.append((c, cost, self.zipf(c)))
        scored.sort(key=lambda t: FREQ_WEIGHT * t[2] - COST_WEIGHT * t[1], reverse=True)
        return scored[:MAX_CANDS]

    def correct(self, text: str):
        text = unicodedata.normalize("NFC", (text or "").strip())
        if not text:
            return "", [], []

        tokens = re.findall(r"\w+|\W+", text)
        targets = {}
        for i in range(len(tokens)):
            if self._needs_fix(tokens, i):
                cands = self._candidates(tokens[i].lower())
                if cands:
                    targets[i] = cands

        cur = tokens[:]
        ranked_surface = {}
        for i, cands in targets.items():          # initial guess: best non-LM score
            ranked_surface[i] = [match_case(tokens[i], c[0]) for c in cands]
            cur[i] = ranked_surface[i][0]

        # stage 2: rerank with the language model
        if self.lm:
            for _ in range(SWEEPS):
                for i, cands in targets.items():
                    surf = [match_case(tokens[i], c[0]) for c in cands]
                    lm = self.lm.score("".join(cur[:i]), surf, "".join(cur[i + 1:]))
                    ranked = sorted(
                        zip(cands, surf, lm),
                        key=lambda x: -(LM_WEIGHT * x[2] + FREQ_WEIGHT * x[0][2]
                                        - COST_WEIGHT * x[0][1]),
                    )
                    cur[i] = ranked[0][1]
                    ranked_surface[i] = [r[1] for r in ranked]

        changes = [
            (tokens[i], cur[i], ", ".join([s for s in ranked_surface[i] if s != cur[i]][:3]))
            for i in targets if cur[i] != tokens[i]
        ]
        spell_fixed = "".join(cur)

        # stage 3: grammar with LanguageTool
        matches = [m for m in self.lt.check(spell_fixed) if not self._is_spelling(m)]
        notes = [
            f"[{spell_fixed[m.offset:m.offset + m.error_length]}]: {m.message}"
            for m in matches
        ]
        final = self.lt_module.utils.correct(spell_fixed, matches)
        return final, changes, notes

    @staticmethod
    def _is_spelling(match) -> bool:
        rid = getattr(match, "rule_id", None) or getattr(match, "ruleId", "") or ""
        return "MORFOLOGIK" in rid

# Interfaces
def run_cli(corrector):
    print("Type a sentence and press Enter (empty line to quit).\n")
    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            break
        final, changes, notes = corrector.correct(text)
        print(f"Corrected: {final}")
        for orig, new, alts in changes:
            print(f"  {orig} -> {new}" + (f"   (also: {alts})" if alts else ""))
        for n in notes:
            print(f"  grammar {n}")
        print()


def run_web(corrector):
    import gradio as gr

    def fn(text):
        final, changes, notes = corrector.correct(text)
        table = [list(c) for c in changes] or [["-", "-", "No spelling changes"]]
        return final, table, "\n".join(notes) or "No grammar issues found"

    demo = gr.Interface(
        fn=fn,
        inputs=gr.Textbox(label="Type your sentence", lines=3,
                          placeholder="e.g. ayer boy a la tienda para conprar pan"),
        outputs=[
            gr.Textbox(label="Corrected sentence"),
            gr.Dataframe(headers=["You typed", "Corrected to", "Other options"],
                         label="Word fixes"),
            gr.Textbox(label="Grammar notes", lines=3),
        ],
        title="Sentence Corrector",
        description="Type a sentence with spelling or grammar mistakes and get a corrected version.",
        flagging_mode="never",
    )
    demo.launch()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", action="store_true")
    ap.add_argument("--no-lm", action="store_true")
    ap.add_argument("--distincion", action="store_true",
                    help="Spain Spanish: keep z/c(e,i) distinct from s")
    args, unknown = ap.parse_known_args()

    corrector = DyslexiaCorrector(use_lm=not args.no_lm, seseo=not args.distincion)
    try:
        run_cli(corrector) if args.cli else run_web(corrector)
    finally:
        corrector.close()
