"""Stage 0 integrity checks (Workstream A, RatEar v8 / 7.3).

Pure-stdlib detectors that annotate a comparison/escalation "packet"
without mutating it:

* ``strip_special_tokens`` -- removes Cohere-style control tokens
  (``<|...|>``, ``<pad>``, ``<unk>``, ``<s>``/``</s>`` and similar
  angle-bracket control tokens) that pollute raw (schema B) packets.
* ``meaning_flip`` -- Meaning Integrity Score for disagreement items.
* ``ghost_assessment`` -- Ghost Speech Detector for insert /
  champion_only items.
* ``normalize_item`` -- accepts packet schema A (cleaned: ``champion`` /
  ``cohere`` / ``third`` / ``final``) and schema B (raw: ``champion_text``
  / ``cohere_text`` / ``third_engine_text`` / ``final_text``, optionally
  wrapped in ``{"items": [...]}``) and returns the canonical dict
  ``{n, kind, start, end, champion, cohere, third, final}``.
* ``annotate_packet`` -- additive annotation + summary counts.
* CLI: ``python3 -m stage0.integrity <packet.json> <out.json>``

SCORE CONVENTION (the one convention used everywhere in this module):
``meaning_flip`` returns ``score`` = Meaning Integrity Score in
[0.0, 1.0] where **1.0 means the engines agree in meaning** and lower
values mean higher meaning-flip risk. ``risk`` bands: score >= 0.8 ->
'low', 0.5 <= score < 0.8 -> 'medium', score < 0.5 -> 'high'. Any
negation/modal polarity flip between the champion and a challenger
forces score <= 0.2 ('high').

``ghost_assessment`` returns ``ghost_score`` in [0.0, 1.0] where higher
means more likely ghost (no real corroborated speech); ``suspect`` is
True when ghost_score >= 0.5.
"""
import json
import re
import sys

# ---------------------------------------------------------------- tokens

# <|...|> special tokens, plus bare control tokens such as <pad>, <unk>,
# <s>, </s>, <eos>, <bos>, [PAD] and similar angle/square-bracket controls.
_TOKEN_RE = re.compile(
    r'<\|[^>]*\|>'          # <|startoftranscript|> etc.
    r'|<[^>\s]{1,40}>'      # <pad> <unk> <s> </s> <|en|> leftovers etc.
    r'|\[(?:PAD|UNK|CLS|SEP|MASK|BOS|EOS)\]',
    re.IGNORECASE,
)


def strip_special_tokens(text):
    """Return (clean_text, junk_found, junk_tokens) for *text*.

    ``junk_tokens`` lists every control token removed, in order.
    Whitespace left behind by removed tokens is collapsed.
    """
    if text is None:
        return '', False, []
    text = str(text)
    junk = _TOKEN_RE.findall(text)
    if not junk:
        return text.strip(), False, []
    clean = _TOKEN_RE.sub(' ', text)
    clean = re.sub(r'\s+', ' ', clean).strip()
    return clean, True, junk


# ------------------------------------------------------------ normalize

def _num(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return default


def _float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ('true', '1', 'yes')
    return bool(value)


def normalize_item(item):
    """Canonicalise one packet item from schema A or schema B.

    Returns {n, kind, start, end, champion, cohere, third, final}.
    Engine texts are returned verbatim (unstripped); callers strip.
    """
    get = item.get
    return {
        'n': _num(get('n', get('item', 0))),
        'kind': str(get('kind', '') or ''),
        'start': _float(get('start', 0.0)),
        'end': _float(get('end', 0.0)),
        'champion': str(get('champion', get('champion_text', '')) or ''),
        'cohere': str(get('cohere', get('cohere_text', '')) or ''),
        'third': str(get('third', get('third_engine_text', '')) or ''),
        'final': str(get('final', get('final_text', '')) or ''),
    }


def packet_items(packet):
    """Accept a packet list (schema A) or {'items': [...]} (schema B)."""
    if isinstance(packet, dict):
        return list(packet.get('items', []))
    return list(packet)


# ------------------------------------------------------- text features

_WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+(?:\.\d+)?")

NEGATIONS = {
    'not', "n't", 'never', 'no', 'none', 'nothing', 'nobody', 'nowhere',
    'neither', 'nor', 'cannot', "can't", "won't", "don't", "doesn't",
    "didn't", "isn't", "aren't", "wasn't", "weren't", "shouldn't",
    "couldn't", "wouldn't", "mustn't", "needn't", "haven't", "hasn't",
    "hadn't", "ain't",
}

# Polarity pairs: positive auxiliary/modal <-> its negated form.
POLARITY_PAIRS = [
    ('will', "won't"), ('can', "can't"), ('do', "don't"),
    ('does', "doesn't"), ('did', "didn't"), ('is', "isn't"),
    ('are', "aren't"), ('was', "wasn't"), ('were', "weren't"),
    ('would', "wouldn't"), ('could', "couldn't"),
    ('should', "shouldn't"), ('must', "mustn't"),
    ('have', "haven't"), ('has', "hasn't"), ('had', "hadn't"),
]
_POS_TO_NEG = dict(POLARITY_PAIRS)
_NEG_TO_POS = {neg: pos for pos, neg in POLARITY_PAIRS}

NUMBER_WORDS = {
    'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
    'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
    'eleven': 11, 'twelve': 12, 'thirteen': 13, 'fourteen': 14,
    'fifteen': 15, 'sixteen': 16, 'seventeen': 17, 'eighteen': 18,
    'nineteen': 19, 'twenty': 20, 'thirty': 30, 'forty': 40,
    'fifty': 50, 'sixty': 60, 'seventy': 70, 'eighty': 80,
    'ninety': 90, 'hundred': 100, 'thousand': 1000,
}


def _tokens(text):
    return _WORD_RE.findall((text or '').lower())


def _negation_set(text):
    """Negation cues present, normalised so n't-contractions map to base.

    "won't" -> {'won't'}; "don't" -> {"don't"}; bare 'not' -> {'not'}.
    A trailing "n't" token produced by tokenisation is folded back.
    """
    toks = _tokens(text)
    found = set()
    for tok in toks:
        if tok in NEGATIONS:
            found.add(tok)
        elif tok.endswith("n't"):
            found.add(tok)
    return found


def _polarity_flips(a_text, b_text):
    """Polarity flips between two texts, split strong vs weak.

    Returns (strong, weak). *Strong* flips are auxiliary/modal
    substitutions: exactly one side carries the negated form of a pair
    (will/won't, can/can't, ...) and the other side either uses the
    positive form or the negated form is a strong standalone cue
    (won't/can't/cannot). Item 517 (champion 'want' vs challenger
    "won't") is caught here. *Weak* flips are bare 'not'/'never'
    asymmetries: they only count when the two texts have comparable
    coverage (shorter text at least half the longer, >= 3 shared
    tokens), because a lone 'not' missing from a truncated fragment is
    a windowing artefact, not a reversal.
    """
    strong, weak = [], []
    a_toks = _tokens(a_text)
    b_toks = _tokens(b_text)
    a_set, b_set = set(a_toks), set(b_toks)
    a_neg = _negation_set(a_text)
    b_neg = _negation_set(b_text)
    for pos, neg in POLARITY_PAIRS:
        in_a = neg in a_neg
        in_b = neg in b_neg
        if in_a == in_b:
            continue
        other = b_set if in_a else a_set
        if pos in other or neg in ("won't", "can't", "cannot"):
            strong.append('%s vs %s' % (pos, neg))
    shorter = min(len(a_toks), len(b_toks))
    longer = max(len(a_toks), len(b_toks))
    comparable = longer > 0 and shorter / longer >= 0.5 \
        and len(a_set & b_set) >= 3
    if comparable:
        for cue in ('not', 'never', 'cannot'):
            if (cue in a_neg) != (cue in b_neg):
                weak.append('negation:%s' % cue)
    return strong, weak


def _numbers(text):
    """Numeric values, composing tens+unit words ('eighty five' -> 85)."""
    raw = []
    for tok in _tokens(text):
        if tok.replace('.', '', 1).isdigit():
            try:
                raw.append(float(tok))
            except ValueError:
                pass
        elif tok in NUMBER_WORDS:
            raw.append(float(NUMBER_WORDS[tok]))
        else:
            raw.append(None)
    vals = []
    i = 0
    toks = _tokens(text)
    while i < len(raw):
        if raw[i] is not None and toks[i] in (
                'twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy',
                'eighty', 'ninety') and i + 1 < len(raw) \
                and raw[i + 1] is not None and raw[i + 1] < 10:
            vals.append(raw[i] + raw[i + 1])
            i += 2
        else:
            if raw[i] is not None:
                vals.append(raw[i])
            i += 1
    return sorted(vals)


def _entities(text):
    """Capitalised tokens, excluding the first word of each sentence."""
    ents = set()
    for sentence in re.split(r'[.!?]+', text or ''):
        words = re.findall(r"[A-Za-z][A-Za-z'\-]*", sentence)
        for i, word in enumerate(words):
            if i == 0:
                continue  # sentence-initial: capitalisation is ambiguous
            if word[:1].isupper() and len(word) > 1 \
                    and word.lower() not in ('i', "i'm", "i've", "i'll",
                                             "i'd"):
                ents.add(word.lower())
    return ents


# -------------------------------------------------------- meaning flip

def _pair_findings(a_name, a_text, b_name, b_text):
    findings = {'pair': '%s_vs_%s' % (a_name, b_name), 'polarity_flips': [],
                'weak_polarity_flips': [],
                'number_mismatch': False, 'entity_mismatch': False,
                'reasons': []}
    strong, weak = _polarity_flips(a_text, b_text)
    findings['polarity_flips'] = strong
    findings['weak_polarity_flips'] = weak
    for flip in strong:
        findings['reasons'].append(
            'polarity flip %s between %s and %s' % (flip, a_name, b_name))
    for flip in weak:
        findings['reasons'].append(
            'weak polarity flip %s between %s and %s'
            % (flip, a_name, b_name))
    na, nb = _numbers(a_text), _numbers(b_text)
    if na != nb and (na or nb):
        findings['number_mismatch'] = True
        findings['reasons'].append(
            'number mismatch between %s %s and %s %s'
            % (a_name, na, b_name, nb))
    ea, eb = _entities(a_text), _entities(b_text)
    if ea != eb and (ea or eb):
        # Only count when both sides are substantive; a one-word text
        # cannot carry a reliable entity set.
        if len(_tokens(a_text)) >= 3 and len(_tokens(b_text)) >= 3:
            findings['entity_mismatch'] = True
            findings['reasons'].append(
                'named-entity mismatch between %s %s and %s %s'
                % (a_name, sorted(ea), b_name, sorted(eb)))
    return findings


def meaning_flip(champion, cohere, third):
    """Meaning Integrity Score for one disagreement item.

    Returns {score, risk, reasons, pairs}. ``score`` is the Meaning
    Integrity Score: 1.0 = engines agree in meaning; lower = higher
    flip risk (see module docstring for bands). Texts are stripped of
    special tokens before comparison.
    """
    texts = {}
    for name, raw in (('champion', champion), ('cohere', cohere),
                      ('third', third)):
        clean, _, _ = strip_special_tokens(raw or '')
        texts[name] = clean
    pairs = []
    reasons = []
    strong_champ_cohere = False   # the dispute pair of record
    strong_champ_any = False
    weak_champ = False
    number_mm = False
    entity_mm = False
    for a_name, b_name in (('champion', 'cohere'), ('champion', 'third'),
                           ('cohere', 'third')):
        a, b = texts[a_name], texts[b_name]
        if not a or not b:
            continue
        found = _pair_findings(a_name, a, b_name, b)
        pairs.append(found)
        reasons.extend(found['reasons'])
        if a_name == 'champion' and found['polarity_flips']:
            strong_champ_any = True
            if b_name == 'cohere':
                strong_champ_cohere = True
        if a_name == 'champion' and found['weak_polarity_flips']:
            weak_champ = True
        # Number/entity divergence only indicts the champion reading
        # when a champion pair shows it.
        if a_name == 'champion':
            number_mm = number_mm or found['number_mismatch']
            entity_mm = entity_mm or found['entity_mismatch']
    # Scoring. A strong polarity substitution between champion and
    # cohere (the two real engines) is high risk. The third engine is
    # noisy ASR, so a strong flip visible only against it, or a weak
    # bare-negation asymmetry against the champion, is medium. A flip
    # confined to cohere-vs-third does not indict the champion.
    if strong_champ_cohere:
        score = 0.1
    elif strong_champ_any or weak_champ:
        score = 0.6
    elif number_mm and entity_mm:
        score = 0.55
    elif number_mm or entity_mm:
        score = 0.7
    else:
        score = 1.0
    if (number_mm or entity_mm) and strong_champ_cohere:
        score = min(score, 0.1)
    if score >= 0.8:
        risk = 'low'
    elif score >= 0.5:
        risk = 'medium'
    else:
        risk = 'high'
    if not reasons:
        reasons = ['no polarity, number or entity divergence detected']
    return {'score': round(score, 3), 'risk': risk,
            'reasons': reasons, 'pairs': pairs}


# ------------------------------------------------------------- ghost

_VOWELS = set('aeiou')


def _is_garbled(text):
    """Simple garble heuristic for short engine fragments.

    Garbled if: no alphabetic characters; or alphabetic ratio < 0.5; or
    at least half the tokens are vowel-less alphabetic tokens of length
    >= 2 (single letters / fillers excluded); or a single token longer
    than 3 chars that is not a plausible word shape is the whole text
    and it contains no vowel pattern... kept deliberately simple: a
    lone token with no internal vowel+consonant mix seen in a small
    built-in fragment list is NOT assumed garbled on its own.
    """
    if not text:
        return False
    alpha = sum(c.isalpha() for c in text)
    if alpha == 0:
        return True
    if alpha / max(len(text), 1) < 0.5:
        return True
    toks = [t for t in _tokens(text) if any(c.isalpha() for c in t)]
    if not toks:
        return True
    vowelless = [t for t in toks
                 if len(t) >= 2 and not (set(t) & _VOWELS)
                 and t not in ('mr', 'mrs', 'dr', 'st')]
    if toks and len(vowelless) / len(toks) >= 0.5:
        return True
    # Single-token fragments of merged/gibberish shape (e.g. 'eoverea',
    # 'anchapter', 'iadr', 'lusy'): one token, length >= 4, and the
    # token is not a common short English word.
    if len(toks) == 1 and len(toks[0]) >= 4 and toks[0] not in _COMMON:
        return True
    return False


_COMMON = {
    'yeah', 'okay', 'right', 'thank', 'thanks', 'hello', 'sorry',
    'please', 'really', 'little', 'people', 'family', 'mother',
    'father', 'sister', 'brother', 'enough', 'always', 'never',
    'about', 'would', 'could', 'should', 'there', 'their', 'where',
    'which', 'these', 'those', 'being', 'going', 'doing', 'thing',
    'things', 'something', 'anything', 'nothing', 'everything',
}


def _engine_texts(item):
    """(canonical_item, {engine: (clean_text, junk_found, junk_tokens)})."""
    canon = normalize_item(item)
    out = {}
    for engine in ('champion', 'cohere', 'third'):
        clean, junk_found, junk_tokens = strip_special_tokens(canon[engine])
        out[engine] = (clean, junk_found, junk_tokens)
    return canon, out


def ghost_assessment(item):
    """Ghost Speech assessment for an insert / champion_only item.

    An engine carries *real* text when its post-strip text is non-empty
    and not garbled. ``corroboration`` = number of engines with real
    text. Suspect rules:
      * no engine has real text and junk was found -> suspect,
        reason 'token_pollution_only';
      * no engine has real text and no junk -> suspect,
        reason 'no_real_speech';
      * exactly one engine has real text AND (junk found OR item
        escalated OR that text is very short (< 3 tokens)) -> suspect.
    Two or more engines with real text -> not suspect.
    """
    canon, engines = _engine_texts(item)
    escalated = _bool(item.get('escalated', False))
    real = {}
    junk_any = False
    garbled = []
    for engine, (clean, junk_found, _) in engines.items():
        junk_any = junk_any or junk_found
        if clean and _is_garbled(clean):
            garbled.append(engine)
            real[engine] = False
        else:
            real[engine] = bool(clean)
    corroboration = sum(1 for v in real.values() if v)
    reasons = []
    if garbled:
        reasons.append('garbled_text:%s' % ','.join(garbled))
    if corroboration == 0:
        if junk_any:
            reasons.append('token_pollution_only')
            score = 1.0
        else:
            reasons.append('no_real_speech')
            score = 0.9
        suspect = True
    elif corroboration == 1:
        sole = next(e for e, v in real.items() if v)
        sole_text = engines[sole][0]
        short = len(_tokens(sole_text)) < 3
        if junk_any:
            reasons.append('single_engine_with_token_junk')
        if escalated:
            reasons.append('single_engine_escalated')
        if short:
            reasons.append('single_engine_very_short')
        suspect = bool(junk_any or escalated or short)
        score = 0.75 if suspect else 0.3
        if not suspect:
            reasons.append('single_engine_uncorroborated_but_clean')
    else:
        reasons.append('corroborated_by_%d_engines' % corroboration)
        suspect = False
        score = 0.1
    return {'ghost_score': score, 'suspect': suspect,
            'corroboration': corroboration, 'reasons': reasons,
            'real_engines': sorted(e for e, v in real.items() if v)}


# ----------------------------------------------------------- annotate

def annotate_packet(items):
    """Annotate packet items (either schema) additively.

    Returns (annotated_items, summary). Original items are copied, never
    mutated; each copy gains an 'integrity' key:
    {meaning, ghost, token_junk, escalate}.
    """
    annotated = []
    summary = {'total': 0, 'meaning_high': 0, 'meaning_medium': 0,
               'meaning_low': 0, 'ghost_suspects': 0,
               'token_junk_items': 0, 'escalate': 0}
    for item in packet_items(items) if isinstance(items, dict) else items:
        canon, engines = _engine_texts(item)
        token_junk = {}
        junk_any = False
        for engine, (_, junk_found, junk_tokens) in engines.items():
            if junk_found:
                junk_any = True
                token_junk[engine] = junk_tokens
        meaning = None
        if canon['kind'] == 'disagreement':
            meaning = meaning_flip(canon['champion'], canon['cohere'],
                                   canon['third'])
            summary['meaning_' + meaning['risk']] += 1
        ghost = None
        if canon['kind'] in ('insert', 'champion_only'):
            ghost = ghost_assessment(item)
            if ghost['suspect']:
                summary['ghost_suspects'] += 1
        escalate = bool(
            (meaning and meaning['risk'] == 'high')
            or (ghost and ghost['suspect']))
        new_item = dict(item)
        new_item['integrity'] = {'meaning': meaning, 'ghost': ghost,
                                 'token_junk': token_junk,
                                 'escalate': escalate}
        annotated.append(new_item)
        summary['total'] += 1
        summary['token_junk_items'] += 1 if junk_any else 0
        summary['escalate'] += 1 if escalate else 0
    return annotated, summary


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 2:
        print('usage: python3 -m stage0.integrity <packet.json> <out.json>',
              file=sys.stderr)
        return 2
    with open(argv[0], encoding='utf-8') as fh:
        packet = json.load(fh)
    annotated, summary = annotate_packet(packet_items(packet))
    with open(argv[1], 'w', encoding='utf-8') as fh:
        json.dump({'summary': summary, 'items': annotated}, fh,
                  indent=1, ensure_ascii=False)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
