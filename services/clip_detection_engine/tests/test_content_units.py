"""Content units: topic blocks, context repair, payoff, lists, music sections, redundancy.

Each case comes from a real clip the cycle-4/5 benchmark selected and a reader rejected.
"""

from types import SimpleNamespace as S

from services.clip_detection_engine.segmentation.content_units import (
    assess, content_words, repeated_share, topic_blocks, unit_spans,
)


def _sentences(texts, gap=0.4, rate=0.35):
    out, t = [], 0.0
    for text in texts:
        dur = rate * len(text.split())
        out.append(S(start=round(t, 2), end=round(t + dur, 2), text=text))
        t += dur + gap
    return out


CARS = ["My dad used to fix up old muscle cars in the driveway.", "He would swap the engine of a car in a weekend.",
        "Old cars had simple engines you could understand.", "The engine manual showed every engine part step by step."]
STREAMING = ["Which leads me into my next thing.", "Streaming services keep raising their prices every year.",
             "Streaming platforms add more ads to every subscription.", "Owning a record means no streaming service takes it away."]


def test_topics_split_where_the_vocabulary_changes_and_at_explicit_markers():
    sents = _sentences(CARS + STREAMING)
    blocks = topic_blocks(sents)
    assert (0, 3) in blocks and blocks[-1][1] == 7
    assert any(a == 4 for a, _ in blocks)  # "Which leads me into my next thing." starts a new block


def test_an_opening_pronoun_pulls_in_the_sentence_that_introduces_the_person():
    # vlog: a clip opened on "he would buy all these cool muscle cars"
    sents = _sentences(CARS)
    i, j, score, why = assess(sents, [(0, 3)], 1, 3, 60.0)
    assert i == 0 and "starts 1 sentence earlier" in why[0]
    assert "covers one whole topic (4 sentences)" in why


def test_an_unrepairable_opening_is_penalised_not_hidden():
    sents = _sentences(["She says the old model punished loyal customers.", "That is a complete thought."])
    i, j, score, why = assess(sents, [(0, 1)], 0, 1, 60.0)
    assert i == 0 and any('opens with "she"' in r for r in why) and score < 0.75


def test_a_set_up_ending_takes_in_its_payoff_and_a_transition_ending_is_penalised():
    sents = _sentences(["Trust is built by showing the real status.", "Here is a practical example.",
                        "A founder admitted the old pricing punished loyal customers."])
    i, j, _, why = assess(sents, [(0, 2)], 0, 1, 60.0)
    assert j == 2 and "ends after the payoff of its set-up" in why
    sents = _sentences(["Pre-internet things give my mind a break.", "Which leads me into my next thing.",
                        "My dad fixed cars."])
    _, j, score, why = assess(sents, [(0, 1), (2, 2)], 0, 1, 60.0)
    assert j == 1 and "ends on a set-up whose payoff is outside the clip" in why


def test_a_list_without_a_point_scores_lower_than_an_argument():
    # vlog clip #1: "My parents' cassettes, a book of mechanical movements, devices, and a phonograph."
    listy = _sentences(["I have cameras, a rotary phone, records, cassettes, a book, a phonograph, a typewriter."])
    point = _sentences(["I like old things because you can understand how they work and fix them yourself."])
    _, _, s_list, why = assess(listy, [(0, 0)], 0, 0, 60.0)
    _, _, s_point, _ = assess(point, [(0, 0)], 0, 0, 60.0)
    assert "mostly a list, with no point made" in why and s_list < s_point


def test_whole_topics_are_candidates_even_when_long():
    sents = _sentences(CARS + STREAMING)
    blocks = topic_blocks(sents)
    spans = unit_spans(sents, blocks, 5.0, 60.0)
    assert all(b in spans for b in blocks if sents[b[1]].end - sents[b[0]].start >= 5.0)


def test_music_starts_at_the_section_start_prefers_the_first_chorus_and_avoids_fade_outs():
    lines = [S(start=0, end=3, text="verse line one"), S(start=3, end=6, text="verse line two"),
             S(start=6, end=9, text="chorus hook"), S(start=9, end=12, text="chorus answer"),
             S(start=20, end=23, text="chorus hook"), S(start=23, end=26, text="chorus answer"),
             S(start=40, end=42, text="chorus hook")]
    blocks = topic_blocks(lines, music=True)
    i, j, first, why = assess(lines, blocks, 3, 3, 45.0, music=True)  # mid-chorus start
    assert i == 2 and "starts at the beginning of the section" in why
    assert "first time this repeated section is heard" in why
    _, _, later, _ = assess(lines, blocks, 4, 5, 45.0, music=True)
    assert first > later
    fade = [S(start=0, end=3, text="chorus hook"), S(start=20, end=21, text="chorus")]
    _, _, _, why = assess(fade, [(0, 1)], 0, 1, 45.0, music=True)
    assert any("vocals in only" in r for r in why)


def test_a_clip_that_repeats_what_was_already_selected_is_recognised():
    chorus = "never going to give you up never going to let you down"
    heard = content_words(chorus)
    assert repeated_share(chorus + " never going to run around", heard) >= 0.7
    assert repeated_share("we have known each other for so long your heart has been aching", heard) < 0.3


def test_an_ordinal_opening_reaches_back_for_the_list_it_continues():
    # Real lecture (cycle 5): a clip opened on "Thirdly, linguistics is not mainly concerned with..."
    sents = _sentences(["Secondly, linguistics is not the learning of many languages.",
                        "Thirdly, linguistics is not mainly concerned with evaluating language use.",
                        "We describe how people actually speak."])
    i, _, _, why = assess(sents, [(0, 2)], 1, 2, 60.0)
    assert i == 0 and any("earlier so the opening has its context" in r for r in why)


def test_a_video_that_names_its_sections_is_split_at_its_headings():
    # Real scripted podcast (cycle 5): cohesion cut "guests with their own agenda"
    # into 2-3 sentence pieces; "Imagine..." inside a section is not a new topic.
    sents = _sentences(["Type one.", "The spontaneous guest thinks they can wing it.",
                        "Imagine an actor who starts a monologue.", "Gently guide them back to your questions.",
                        "Type two.", "The guest who answers with one word.",
                        "Ask them to share more about that answer.", "Tips for handling one word answers.",
                        "Craft open questions.", "Use follow up phrases."])
    assert topic_blocks(sents) == [(0, 3), (4, 6), (7, 9)]


def test_a_repeated_screen_reader_announcement_is_not_a_section_heading():
    sents = _sentences(["Level one.", "Welcome to the screen reader tutorial for beginners.",
                        "Level one.", "Press the H key to jump between headings on a page.",
                        "Imagine a page with ten headings.", "You press H to hear each one."])
    assert (0, 1) not in topic_blocks(sents)
