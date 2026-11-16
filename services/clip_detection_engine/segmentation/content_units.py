"""Content units: candidates that follow ideas, not timers or score clusters.

Cycle-5 investigation (docs/VIDEO_INTELLIGENCE_EVALUATION.md, "vlog failure"):
the sentence-run generator only starts candidates inside score clusters and
caps them at 45 s, so whole arguments were never candidates; and its ranking
signals (density, energy) are saturated, so the order came down to pacing.
This module adds the missing unit — a topic block — and judges candidates by
whether they are a complete, self-contained point:

* ``topic_blocks``: sentence ranges that belong together, split where the
  vocabulary changes (lexical cohesion, TextTiling-style), at explicit
  discourse markers ("Which leads me into my next thing", "The second idea")
  and at long pauses. For music, sections split at instrumental gaps and at
  the start of a repeated lyric run (chorus).
* ``unit_spans``: whole blocks, plus alternative starts/ends inside each.
* ``assess``: repairs context before it penalises — extends the start back to
  the sentence that introduces "he/she/they", extends the end to include the
  payoff of a set-up or question — then rewards complete topics and marks
  list-like clips. Every adjustment comes with a reason a creator can read.

Heuristics, not understanding: the reasons say what was measured.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import List, Sequence, Tuple

_WORD = re.compile(r"[a-z']+")
_STOP = set("""a an the and or but so because if then than that this these those it its it's is are was were be been
being am do does did done have has had having i me my mine we us our you your he him his she her they them their
there here what which who whom whose when where why how all any both each few more most other some such no nor not
only own same too very can will just don should now of at by for with about against between into through during
before after above below to from up down in out on off over under again further once also like really kind sort
yeah okay oh um uh know mean think going get got gonna wanna thing things lot little bit way well even still much
many one two would could might must shall may let let's i'm i've you're you've we're they're that's what's don't
doesn't didn't isn't aren't wasn't weren't""".split())
SENTENCE_END = re.compile(r"[.?!][\"')\]’”]*$")
# Explicit "new section" markers at the start of a sentence.
_MARKER = re.compile(
    r"^(which leads (?:me|us) (?:in)?to|(?:the|my|our) (?:first|second|third|fourth|next|last|final|other) "
    r"(?:thing|idea|reason|point|step|part|question|example|story)|another (?:thing|reason|example|point)|"
    r"first of all|moving on|let's talk about|let me tell you|here(?:'s| is) (?:a|an|the|my)|imagine|finally|"
    r"in conclusion|so to (?:sum|wrap) up|now,)",
    re.IGNORECASE,
)
# Sentences that announce what comes next ("Here is a practical example.").
SET_UP = re.compile(r"^(here(?:'s| is| are)|let me|let's|imagine|picture this|for example|consider this|"
                    r"the (?:answer|reason|secret|trick) is|which leads (?:me|us) (?:in)?to)\b[^.!?]{0,60}[.!:]?$",
                    re.IGNORECASE)
_PERSON = re.compile(r"\b(he|she|they|him|her|them)\b", re.IGNORECASE)
# Who a pronoun can refer to inside the clip: a role noun, or a name (a
# capitalised word that is not the first word and not a common word).
_ROLE = re.compile(r"\b(?:my|our|his|her|their|the|a) (?:dad|mom|mum|father|mother|wife|husband|son|daughter|friend|"
                   r"boss|teacher|guest|host|founder|doctor|client|customer|kid|brother|sister|partner|team|people|"
                   r"parents|man|woman|guy|girl)\b", re.IGNORECASE)


def _has_antecedent(text: str) -> bool:
    if _ROLE.search(text):
        return True
    tokens = re.findall(r"[A-Za-z']+", text)
    return any(t[0].isupper() and t.lower() not in _STOP and t.lower() not in {"he", "she", "they"}
               for t in tokens[1:])
_DANGLING = {"and", "but", "so", "because", "which", "then", "also", "or", "plus",
             # ordinals lean on the points before them (real lecture: "Thirdly, linguistics is not...")
             "secondly", "thirdly", "fourthly", "fifthly", "lastly"}
_REASONING = re.compile(r"\b(because|so|but|which means|that's why|the reason|i think|i believe|if|when|instead)\b",
                        re.IGNORECASE)
_HOOK = re.compile(r"(\?$|^(?:i think|i believe|the (?:biggest|best|worst|most|only|real)|nobody|everyone|never|"
                   r"what if|why|how)\b|\b\d+\b)", re.IGNORECASE)

# Content score (0..1) parts. The decider for speech: is this a complete,
# self-contained point? The old engagement score only breaks ties (see
# ClipGenerator._with_content_units, CONTENT_WEIGHT).
BASE = 0.5
WHOLE_TOPIC = 0.25
LANDS_ON_TOPIC_END = 0.12
STARTS_AT_TOPIC_START = 0.08
STARTS_MID_TOPIC = -0.08
MISSING_CONTEXT = -0.2
UNRESOLVED_SET_UP = -0.2
LIST_LIKE = -0.15
HOOK = 0.05
MAX_CONTEXT_STEPS = 2
FIRST_OCCURRENCE = 0.1      # music: the first time a repeated section (chorus) is heard
MOSTLY_INSTRUMENTAL = -0.25  # music: vocals in under half of the clip (intros, fade-outs)


def _bag(text: str) -> Counter:
    out = Counter()
    for w in _WORD.findall(text.lower()):
        if w in _STOP or len(w) < 3:
            continue
        for suffix in ("ing", "ed", "es", "s"):
            if w.endswith(suffix) and len(w) - len(suffix) >= 4:
                w = w[: -len(suffix)]
                break
        out[w] += 1
    return out


def _cosine(a: Counter, b: Counter) -> float:
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na, nb = math.sqrt(sum(v * v for v in a.values())), math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def _norm_line(text: str) -> str:
    return " ".join(_WORD.findall(text.lower()))


# Spoken section headings of scripted videos (real podcast, cycle 5: "Type two.",
# "Tips for handling guests with bad audio.").
_HEADING = re.compile(r"^(?:(?:type|step|part|tip|rule|lesson|chapter|number|level|phase|stage) "
                      r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b|tips? (?:for|on|to)\b)",
                      re.IGNORECASE)
HEADING_MAX_WORDS = 8
MIN_EXPLICIT_HEADINGS = 2   # a video that names its sections at least twice is sectioned


def _heading_kind(text: str, following: str) -> str | None:
    """"explicit" ("Type two."), "echo" (a short title the next sentence repeats), or None."""
    text = text.strip()
    if not text or len(text.split()) > HEADING_MAX_WORDS or text.endswith("?"):
        return None
    if _HEADING.match(text):
        return "explicit"
    own = set(_bag(text))
    return "echo" if own and 2 * len(own & set(_bag(following))) >= len(own) else None


def topic_blocks(sentences: Sequence, *, music: bool = False, window: int = 3,
                 pause: float = 2.0, min_sentences: int = 2) -> List[Tuple[int, int]]:
    """Inclusive sentence-index ranges that belong together.

    A video that names its sections (at least two explicit spoken headings) is
    split at its headings: a section runs from one heading to the next, and only
    long pauses or strong vocabulary shifts split it further. Elsewhere, lexical
    cohesion and discourse markers decide (real podcast, cycle 5: cohesion alone
    cut each section into 2-3 sentence pieces and ranked a piece over the section).
    """
    n = len(sentences)
    if n == 0:
        return []
    breaks = set()
    kinds = [] if music else [_heading_kind(s.text, sentences[i + 1].text if i + 1 < n else "")
                              for i, s in enumerate(sentences)]
    # distinct: a screen reader announcing "Level one." twice is not a sectioned video
    sectioned = len({_norm_line(s.text) for s, k in zip(sentences, kinds) if k == "explicit"}) >= MIN_EXPLICIT_HEADINGS
    if music:
        counts = Counter(_norm_line(s.text) for s in sentences)
        repeated = [counts[_norm_line(s.text)] >= 2 for s in sentences]
        for i in range(1, n):
            gap = sentences[i].start - sentences[i - 1].end
            if gap >= pause or repeated[i] != repeated[i - 1]:
                breaks.add(i)
    else:
        bags = [_bag(s.text) for s in sentences]
        sims = []
        for i in range(1, n):
            left = sum((bags[k] for k in range(max(0, i - window), i)), Counter())
            right = sum((bags[k] for k in range(i, min(n, i + window))), Counter())
            sims.append(_cosine(left, right))
        mean = sum(sims) / len(sims) if sims else 0.0
        sd = math.sqrt(sum((x - mean) ** 2 for x in sims) / len(sims)) if sims else 0.0
        for i in range(1, n):
            s = sims[i - 1]
            local_min = (i < 2 or s <= sims[i - 2]) and (i >= len(sims) or s <= sims[i])
            # shortcut: 1.5 sd inside sections, set on one sectioned podcast (1.0 re-split
            # its sections); a long heading ("The final type ... is X.") is still missed.
            if local_min and s < mean - (1.5 if sectioned else 0.5) * sd:
                breaks.add(i)
            if sentences[i].start - sentences[i - 1].end >= pause:
                breaks.add(i)
            if kinds[i] if sectioned else _MARKER.match(sentences[i].text.strip()):
                breaks.add(i)
        if sectioned:  # a heading opens its section; it never ends the previous one
            breaks -= {i + 1 for i in range(n) if kinds[i]}
    blocks, start = [], 0
    for i in sorted(breaks) + [n]:
        if i - start >= min_sentences:
            blocks.append((start, i - 1))
            start = i
    if start < n:  # a short tail joins the previous block
        blocks = blocks[:-1] + [(blocks[-1][0], n - 1)] if blocks else [(start, n - 1)]
    return blocks


def unit_spans(sentences: Sequence, blocks: Sequence[Tuple[int, int]], lo: float, hi: float) -> List[Tuple[int, int]]:
    """Sentence ranges to try: whole blocks, their longest fitting openings/closings, two-block stories."""
    spans = set()

    def fits(i, j):
        return lo <= sentences[j].end - sentences[i].start <= hi

    for bi, (a, b) in enumerate(blocks):
        if fits(a, b):
            spans.add((a, b))
        else:  # too long: the longest opening and closing of the block that fit
            ends = [j for j in range(a, b + 1) if fits(a, j)]
            if ends:
                spans.add((a, max(ends)))
            starts = [i for i in range(a, b + 1) if fits(i, b)]
            if starts:
                spans.add((min(starts), b))
        if bi + 1 < len(blocks) and fits(a, blocks[bi + 1][1]):
            spans.add((a, blocks[bi + 1][1]))  # a story told across two blocks
    return sorted(spans)


def _block_of(blocks, i):
    return next((k for k, (a, b) in enumerate(blocks) if a <= i <= b), None)


def assess(sentences: Sequence, blocks: Sequence[Tuple[int, int]], i: int, j: int, hi: float,
           *, music: bool = False) -> Tuple[int, int, float, List[str]]:
    """Repair and judge sentence range i..j. Returns (i, j, content score 0..1, reasons)."""
    score, reasons = BASE, []
    if music:
        k = _block_of(blocks, i)
        if k is not None and blocks[k][0] < i:  # starts inside a section (e.g. mid-chorus)
            a = blocks[k][0]
            if sentences[j].end - sentences[a].start <= hi:
                i = a
                reasons.append("starts at the beginning of the section")
            else:
                score += MISSING_CONTEXT
                reasons.append("starts in the middle of a section")
        k = _block_of(blocks, i)
        k_last = _block_of(blocks, j)
        if k is not None and k_last is not None and blocks[k][0] == i and blocks[k_last][1] == j:
            score += WHOLE_TOPIC
            reasons.append(f"whole section{'s' if k_last > k else ''} ({j - i + 1} lines)")
        span = max(0.01, sentences[j].end - sentences[i].start)
        sung = sum(s.end - s.start for s in sentences[i:j + 1]) / span
        if sung < 0.5:
            score += MOSTLY_INSTRUMENTAL
            reasons.append(f"vocals in only {sung:.0%} of the clip")
        lines = {_norm_line(x.text) for x in sentences[i:j + 1]}
        earlier = {_norm_line(x.text) for x in sentences[:i]}
        counts = Counter(_norm_line(x.text) for x in sentences)
        if any(counts[line] >= 2 for line in lines) and not (lines & earlier):
            score += FIRST_OCCURRENCE
            reasons.append("first time this repeated section is heard")
        return i, j, max(0.0, min(1.0, score)), reasons

    # Context: an opening that leans on what came before. Repair first (up to
    # two sentences back, inside the topic), penalise only if that fails.
    def needs_context(k):
        text = sentences[k].text.strip()
        first_word = (_WORD.findall(text.lower()) or [""])[0]
        pronoun = _PERSON.search(" ".join(text.split()[:6]))
        if first_word in _DANGLING:
            return first_word
        if pronoun and not _has_antecedent(text[: pronoun.start()]):
            return pronoun.group(0).lower()
        return None

    missing = needs_context(i)
    steps = 0
    while missing and steps < MAX_CONTEXT_STEPS:
        k = _block_of(blocks, i)
        if not (i > 0 and k is not None and blocks[k][0] <= i - 1 and sentences[j].end - sentences[i - 1].start <= hi):
            break
        i -= 1
        steps += 1
        missing = needs_context(i)
    if steps:
        reasons.append(f"starts {steps} sentence{'s' if steps > 1 else ''} earlier so the opening has its context")
    if missing:
        score += MISSING_CONTEXT
        reasons.append(f'opens with "{missing}" without the context before it')

    # Ending: a set-up or question whose payoff follows.
    last = sentences[j].text.strip()
    if (SET_UP.match(last) or last.endswith("?")) and j + 1 < len(sentences):
        k = _block_of(blocks, j)
        payoff_end = min(j + 2, len(sentences) - 1)
        extended = next((e for e in range(j + 1, payoff_end + 1)
                         if SENTENCE_END.search(sentences[e].text.strip())
                         and not sentences[e].text.strip().endswith("?")
                         and not SET_UP.match(sentences[e].text.strip())
                         and sentences[e].end - sentences[i].start <= hi), None)
        if extended is not None and not last.lower().startswith("which leads"):
            j = extended
            reasons.append("ends after the payoff of its set-up")
        else:
            score += UNRESOLVED_SET_UP
            reasons.append("ends on a set-up whose payoff is outside the clip")

    # Completeness: a content boundary, not just a sentence boundary.
    k_first, k_last = _block_of(blocks, i), _block_of(blocks, j)
    starts_topic = k_first is not None and blocks[k_first][0] == i
    ends_topic = k_last is not None and blocks[k_last][1] == j
    if starts_topic and ends_topic and k_first == k_last:
        score += WHOLE_TOPIC
        reasons.append(f"covers one whole topic ({j - i + 1} sentences)")
    else:
        if ends_topic:
            score += LANDS_ON_TOPIC_END
            reasons.append("ends where the topic ends")
        if starts_topic:
            score += STARTS_AT_TOPIC_START
        elif not steps:
            score += STARTS_MID_TOPIC
            reasons.append("starts in the middle of a topic")

    # Substance: a run of commas with no reasoning is a list, not a point.
    text = " ".join(s.text for s in sentences[i:j + 1])
    words = max(1, len(text.split()))
    if text.count(",") / words > 0.12 and not _REASONING.search(text):
        score += LIST_LIKE
        reasons.append("mostly a list, with no point made")
    if _HOOK.search(sentences[i].text.strip()):
        score += HOOK
        reasons.append("opens with a question, claim or number")
    return i, j, max(0.0, min(1.0, score)), reasons


# Repeats are judged on nearly all words: lyrics live in words a topic
# stop-list would drop ("never going to let you down").
_FILLER = {"the", "and", "you", "your", "for", "that", "this", "with", "are", "was", "but", "have", "has", "had",
           "its", "it's", "i'm", "uh", "um", "yeah", "oh"}


def content_words(text: str) -> set:
    return {w for w in _WORD.findall(text.lower()) if len(w) >= 3 and w not in _FILLER}


def repeated_share(text: str, seen: set) -> float:
    """Share of a clip's content words already heard in the clips selected before it."""
    words = content_words(text)
    return len(words & seen) / len(words) if words else 0.0
