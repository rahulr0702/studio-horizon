"""
services/content_type_router/signals.py

Signal analyzers that extract evidence from Video Brain layers.

Each analyzer inspects one or more graph layers and returns typed
evidence that the ContentTypeRouter uses to classify the video.

Analyzers are isolated, stateless, and testable in isolation.
They never raise — all signals are optional and missing data is
handled gracefully by returning empty evidence.

Design:
  - Each analyzer returns a list of SignalContribution.
  - No analyzer depends on another analyzer's output.
  - New analyzers can be added by creating a new function and
    registering it in the router's analyzer list.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from services.video_intelligence_graph.models import GraphMetadata, TranscriptLayer, VideoBrain

from .models import SignalContribution, SignalType


# ── Keyword signatures for content type detection ──────────────────────

_PODCAST_KEYWORDS = [
    "welcome to", "joining us", "in this episode", "subscribe", "podcast",
    "listen to", "episode", "show notes", "thanks for listening",
    "we're joined by", "today we're talking", "let's dive in",
]

_INTERVIEW_KEYWORDS = [
    "interview", "tell us about", "question for", "how did you",
    "what was your", "can you share", "great question", "that's a good question",
    "thanks for coming on", "pleasure to have you",
]

_LECTURE_KEYWORDS = [
    "lecture", "professor", "today we'll cover", "slide", "as we discussed",
    "recall that", "let me explain", "the key concept", "fundamentally",
    "theorem", "definition", "hypothesis", "equation",
]

_TUTORIAL_KEYWORDS = [
    "tutorial", "step by step", "first you", "next you", "finally you",
    "let me show you", "click here", "drag this", "select the",
    "follow along", "you'll need", "let's get started",
]

_CODING_KEYWORDS = [
    "function", "variable", "class", "import", "def ", "return",
    "console.log", "print", "code", "git", "repository", "debug",
    "compile", "syntax", "algorithm", "API", "endpoint",
]

_GAMING_KEYWORDS = [
    "gameplay", "lets play", "walkthrough", "playthrough", "gg",
    "noob", "pro", "boss fight", "level up", "health bar",
    "multiplayer", "twitch", "streaming", "ggwp",
]

_SPORTS_KEYWORDS = [
    "goal", "touchdown", "slam dunk", "home run", "highlight",
    "replay", "match", "tournament", "championship", "final score",
    "quarter", "inning", "period", "overtime",
]

_NEWS_KEYWORDS = [
    "breaking news", "report", "today in", "official says",
    "according to sources", "government", "president", "election",
    "coverage", "live from", "this just in",
]

_REACTION_KEYWORDS = [
    "reaction", "reacting to", "first time watching", "my reaction",
    "let's watch", "i can't believe", "oh my god", "wait what",
    "that's insane", "my face when",
]

_EDUCATIONAL_KEYWORDS = [
    "educational", "learn how", "understand", "explain",
    "what is", "how does", "the science of", "history of",
    "introduction to", "basics of", "course",
]

_EXPLAINER_KEYWORDS = [
    "explained", "how it works", "the reason why", "because",
    "that's why", "here's how", "let me break this down",
    "in simple terms", "put simply",
]

_VLOG_KEYWORDS = [
    "vlog", "daily", "day in the life", "come with me",
    "morning routine", "evening routine", "hey guys",
    "today i'm", "just hanging out",
]

_DOCUMENTARY_KEYWORDS = [
    "documentary", "in-depth", "story of", "the history",
    "rare footage", "exclusive", "investigation",
    "the truth about", "uncovering",
]

_MOVIE_BREAKDOWN_KEYWORDS = [
    "breakdown", "explained", "ending explained", "review",
    "spoiler", "analysis", "easter eggs", "hidden details",
    "director", "cinematography", "score",
]

_MUSIC_KEYWORDS = [
    "music video", "official audio", "lyrics", "song",
    "album", "track", "feat", "remix", "live performance",
    "studio session",
]

_LIVESTREAM_KEYWORDS = [
    "live", "streaming", "going live", "hey chat",
    "thanks for the follow", "like and subscribe", "donation",
    "stream starting", "live now",
]

_COMMENTARY_KEYWORDS = [
    "my thoughts on", "opinion", "i think", "in my opinion",
    "honestly", "frankly", "here's my take", "let's talk about",
    "rant", "discussion",
]

# Map keywords to their associated content type strings
_KEYWORD_SIGNATURES: list[tuple[list[str], str]] = [
    (_PODCAST_KEYWORDS, "podcast"),
    (_INTERVIEW_KEYWORDS, "interview"),
    (_LECTURE_KEYWORDS, "lecture"),
    (_TUTORIAL_KEYWORDS, "tutorial"),
    (_CODING_KEYWORDS, "coding"),
    (_GAMING_KEYWORDS, "gaming"),
    (_SPORTS_KEYWORDS, "sports"),
    (_NEWS_KEYWORDS, "news"),
    (_REACTION_KEYWORDS, "reaction"),
    (_EDUCATIONAL_KEYWORDS, "educational"),
    (_EXPLAINER_KEYWORDS, "explainer"),
    (_VLOG_KEYWORDS, "vlog"),
    (_DOCUMENTARY_KEYWORDS, "documentary"),
    (_MOVIE_BREAKDOWN_KEYWORDS, "movie_breakdown"),
    (_MUSIC_KEYWORDS, "music"),
    (_LIVESTREAM_KEYWORDS, "livestream"),
    (_COMMENTARY_KEYWORDS, "commentary"),
]


def _count_keyword_matches(text: str, keywords: list[str]) -> int:
    """Count case-insensitive keyword matches in text."""
    text_lower = text.lower()
    return sum(1 for kw in keywords if kw.lower() in text_lower)


def _normalize_text(text: str | None) -> str:
    """Safely normalize text for analysis."""
    if text is None:
        return ""
    return text.lower().strip()


# ── Signal Analyzers ───────────────────────────────────────────────────

def analyze_title_metadata(metadata: GraphMetadata | None) -> list[SignalContribution]:
    """
    Analyze video title and description for content type signals.

    Inspects title keywords, description content, and source type.
    Returns SignalContribution list — empty if no metadata.
    """
    contributions: list[SignalContribution] = []
    if metadata is None:
        return contributions

    title = _normalize_text(metadata.title)
    description = _normalize_text(metadata.description)
    source = _normalize_text(metadata.source_type)

    combined = f"{title} {description}"
    evidence_parts: list[str] = []

    # Score each keyword signature against the combined text
    type_scores: dict[str, float] = {}
    for keywords, type_name in _KEYWORD_SIGNATURES:
        matches = _count_keyword_matches(combined, keywords)
        if matches > 0:
            score = min(1.0, matches / max(len(keywords) * 0.3, 1))
            type_scores[type_name] = score
            evidence_parts.append(f"{type_name}: {matches} keywords matched")

    if type_scores:
        best_type = max(type_scores, key=type_scores.get)
        contributions.append(SignalContribution(
            signal=SignalType.METADATA_TITLE,
            weight=0.25,
            evidence=f"Title/description analysis: {'; '.join(evidence_parts[:5])}",
            confidence=min(1.0, sum(type_scores.values()) / max(len(type_scores), 1)),
        ))

    # Source type signal
    if source in ("youtube", "vimeo", "local"):
        contributions.append(SignalContribution(
            signal=SignalType.METADATA_SOURCE_TYPE,
            weight=0.10,
            evidence=f"Source type: {source}",
            confidence=1.0,
        ))

    return contributions


def analyze_transcript(transcript: TranscriptLayer | None) -> list[SignalContribution]:
    """
    Analyze transcript for dialogue structure, vocabulary, and speaking style.

    Extracts signals about whether the video is conversational, lecture-style,
    tutorial-style, etc. based on sentence patterns and vocabulary.
    """
    contributions: list[SignalContribution] = []
    if transcript is None or not transcript.full_text:
        return contributions

    text = _normalize_text(transcript.full_text)
    word_count = transcript.word_count or len(text.split())
    evidence_parts: list[str] = []

    # Dialogue structure analysis
    question_count = len(re.findall(r'\?', text))
    exclamation_count = len(re.findall(r'!', text))
    sentence_count = max(len(re.findall(r'[.!?]+', text)), 1)

    question_ratio = question_count / sentence_count
    exclamation_ratio = exclamation_count / sentence_count

    # Score content types based on transcript patterns
    type_scores: dict[str, float] = {}
    for keywords, type_name in _KEYWORD_SIGNATURES:
        matches = _count_keyword_matches(text, keywords)
        if matches > 0:
            score = min(1.0, matches / max(len(keywords) * 0.2, 1))
            type_scores[type_name] = score

    if type_scores:
        best_type = max(type_scores, key=type_scores.get)
        contributions.append(SignalContribution(
            signal=SignalType.TRANSCRIPT_VOCABULARY,
            weight=0.30,
            evidence=f"Vocabulary analysis: {best_type} dominant ({type_scores[best_type]:.2f})",
            confidence=min(1.0, sum(type_scores.values()) / max(len(type_scores), 1)),
        ))

    # Dialogue structure signal
    if question_ratio > 0.15:
        contributions.append(SignalContribution(
            signal=SignalType.TRANSCRIPT_DIALOGUE_STRUCTURE,
            weight=0.15,
            evidence=f"High question ratio ({question_ratio:.2f}) — likely interview or Q&A",
            confidence=min(1.0, question_ratio * 2),
        ))

    if exclamation_ratio > 0.10:
        contributions.append(SignalContribution(
            signal=SignalType.TRANSCRIPT_SPEAKING_STYLE,
            weight=0.10,
            evidence=f"High exclamation ratio ({exclamation_ratio:.2f}) — energetic content",
            confidence=min(1.0, exclamation_ratio * 3),
        ))

    # Sentence complexity signal
    avg_words_per_sentence = word_count / sentence_count
    if avg_words_per_sentence > 25:
        contributions.append(SignalContribution(
            signal=SignalType.TRANSCRIPT_SENTENCE_COMPLEXITY,
            weight=0.10,
            evidence=f"Complex sentences ({avg_words_per_sentence:.0f} words/sentence) — likely lecture or documentary",
            confidence=min(1.0, avg_words_per_sentence / 50),
        ))
    elif avg_words_per_sentence < 10 and word_count > 100:
        contributions.append(SignalContribution(
            signal=SignalType.TRANSCRIPT_SENTENCE_COMPLEXITY,
            weight=0.10,
            evidence=f"Short sentences ({avg_words_per_sentence:.0f} words/sentence) — likely conversational or tutorial",
            confidence=min(1.0, 1.0 - avg_words_per_sentence / 15),
        ))

    # Language signal
    if transcript.language:
        contributions.append(SignalContribution(
            signal=SignalType.TRANSCRIPT_LANGUAGE,
            weight=0.10,
            evidence=f"Detected language: {transcript.language}",
            confidence=1.0,
        ))

    return contributions


def analyze_features(brain: VideoBrain) -> list[SignalContribution]:
    """
    Analyze feature layer for audio/visual signals.

    Only layers with ``analysis_status`` set to ``completed`` or ``partial``
    are consumed. A transcription-seed or legacy layer without explicit
    analysis metadata may contain synthetic or stale values; treating it as a
    measurement would turn "not analyzed" into a false zero-signal result.

    Currently only audio features; visual feature analysis will be added
    when vision modules are implemented.
    """
    contributions: list[SignalContribution] = []
    features = brain.features
    if features is None or not features.has_usable_analysis:
        return contributions

    evidence_parts: list[str] = []

    # Speech ratio
    if features.speech_ratio is not None:
        contribution = SignalContribution(
            signal=SignalType.FEATURE_SPEECH_RATIO,
            weight=0.15,
            evidence=f"Speech ratio: {features.speech_ratio:.2f}",
            confidence=features.speech_ratio,
        )
        contributions.append(contribution)
        evidence_parts.append(f"speech={features.speech_ratio:.2f}")

    # Music ratio
    if features.music_ratio is not None and features.music_ratio > 0.3:
        contributions.append(SignalContribution(
            signal=SignalType.FEATURE_MUSIC_RATIO,
            weight=0.10,
            evidence=f"Music ratio: {features.music_ratio:.2f} — likely music content or scored video",
            confidence=min(1.0, features.music_ratio),
        ))

    # Silence ratio
    if features.silence_ratio is not None:
        contributions.append(SignalContribution(
            signal=SignalType.FEATURE_SILENCE_RATIO,
            weight=0.05,
            evidence=f"Silence ratio: {features.silence_ratio:.2f}",
            confidence=1.0 - features.silence_ratio,
        ))

    # Audio events
    if features.total_audio_events > 0:
        event_types = set(e.event_type for e in features.audio_events)
        contributions.append(SignalContribution(
            signal=SignalType.FEATURE_AUDIO_EVENTS,
            weight=0.10,
            evidence=f"Audio events: {features.total_audio_events} ({', '.join(event_types)})",
            confidence=min(1.0, features.total_audio_events / 50),
        ))

    return contributions


def analyze_structure(brain: VideoBrain) -> list[SignalContribution]:
    """
    Analyze structure layer for scene frequency and segment type signals.
    """
    contributions: list[SignalContribution] = []
    structure = brain.structure
    if structure is None or structure.total_segments == 0:
        return contributions

    duration = 0.0
    if brain.metadata and brain.metadata.duration_seconds:
        duration = brain.metadata.duration_seconds

    if duration > 0 and structure.total_scene_cuts > 0:
        cuts_per_minute = structure.total_scene_cuts / (duration / 60)
        contributions.append(SignalContribution(
            signal=SignalType.STRUCTURE_SCENE_FREQUENCY,
            weight=0.10,
            evidence=f"Scene cuts: {structure.total_scene_cuts} ({cuts_per_minute:.1f}/min)",
            confidence=min(1.0, cuts_per_minute / 20),
        ))

    # Segment type diversity
    segment_types = set(s.segment_type for s in structure.segments)
    if segment_types:
        contributions.append(SignalContribution(
            signal=SignalType.STRUCTURE_SEGMENT_TYPES,
            weight=0.05,
            evidence=f"Segment types: {', '.join(sorted(segment_types))}",
            confidence=min(1.0, len(segment_types) / 5),
        ))

    return contributions


def analyze_all(brain: VideoBrain) -> list[SignalContribution]:
    """
    Run all signal analyzers against the Video Brain.

    Aggregates contributions from metadata, transcript, features,
    and structure analysis. Missing layers produce empty contributions.
    """
    contributions: list[SignalContribution] = []
    contributions.extend(analyze_title_metadata(brain.metadata))
    contributions.extend(analyze_transcript(brain.transcript))
    contributions.extend(analyze_features(brain))
    contributions.extend(analyze_structure(brain))
    return contributions
