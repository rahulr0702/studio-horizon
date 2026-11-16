"""
tests/test_router.py

Comprehensive tests for the Content Type Router.

Categories:
  1. Model validation — Pydantic field constraints, serialization
  2. Signal analysis — each analyzer in isolation
  3. Classification — every content type, unknown, mixed
  4. Profile building — processing profile per content category
  5. Router integration — full route() with various VideoBrain states
  6. VIG integration — routing on VideoBrain, service save/load
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from services.content_type_router.models import (
    ContentClassification,
    ContentProcessingProfile,
    ContentRoutingResult,
    ContentType,
    NarrativeStyle,
    ProcessingPriority,
    RouterConfig,
    SignalContribution,
    SignalType,
    TopicDetectionStrategy,
)
from services.content_type_router.router import ContentTypeRouter
from services.content_type_router.signals import (
    analyze_all,
    analyze_features,
    analyze_structure,
    analyze_title_metadata,
    analyze_transcript,
)
from services.video_intelligence_graph.models import (
    AudioEvent,
    FeatureLayer,
    GraphMetadata,
    ProsodyPoint,
    SegmentStructure,
    StructureLayer,
    TranscriptLayer,
    TranscriptSegment,
    VideoBrain,
)


# ═══════════════════════════════════════════════════════════════════════
# 1. MODEL VALIDATION
# ═══════════════════════════════════════════════════════════════════════

class TestContentType:
    def test_members(self):
        assert ContentType.PODCAST.value == "podcast"
        assert ContentType.UNKNOWN.value == "unknown"
        assert len(ContentType) == 21

    def test_unknown_is_valid_fallback(self):
        """UNKNOWN must always be representable — it's the pipeline safety net."""
        result = ContentType("unknown")
        assert result == ContentType.UNKNOWN


class TestSignalType:
    def test_signal_count(self):
        assert len(SignalType) == 18

    def test_all_types_string_serializable(self):
        for st in SignalType:
            assert isinstance(st.value, str)


class TestSignalContribution:
    def test_default_weight_zero(self):
        sc = SignalContribution(signal=SignalType.METADATA_TITLE)
        assert sc.weight == 0.0
        assert sc.confidence == 0.0
        assert sc.evidence == ""

    def test_weight_range(self):
        with pytest.raises(ValidationError):
            SignalContribution(signal=SignalType.METADATA_TITLE, weight=-0.1)
        with pytest.raises(ValidationError):
            SignalContribution(signal=SignalType.METADATA_TITLE, weight=1.5)

    def test_confidence_range(self):
        with pytest.raises(ValidationError):
            SignalContribution(signal=SignalType.METADATA_TITLE, confidence=-0.01)
        with pytest.raises(ValidationError):
            SignalContribution(signal=SignalType.METADATA_TITLE, confidence=1.1)


class TestContentClassification:
    def test_defaults(self):
        cc = ContentClassification(primary_type=ContentType.UNKNOWN)
        assert cc.secondary_types == []
        assert cc.confidence_per_type == {}
        assert cc.overall_confidence == 0.0
        assert cc.reasoning == ""
        assert cc.signal_contributions == []
        assert cc.calibration_status == "uncalibrated_heuristic"
        assert (
            cc.confidence_semantics
            == "heuristic_evidence_score_not_probability"
        )

    def test_legacy_classification_json_uses_safe_calibration_defaults(self):
        cc = ContentClassification.model_validate(
            {"primary_type": "podcast", "overall_confidence": 0.2}
        )
        assert cc.calibration_status == "uncalibrated_heuristic"
        assert (
            cc.confidence_semantics
            == "heuristic_evidence_score_not_probability"
        )

    def test_confidence_range(self):
        with pytest.raises(ValidationError):
            ContentClassification(primary_type=ContentType.PODCAST, overall_confidence=1.5)
        with pytest.raises(ValidationError):
            ContentClassification(primary_type=ContentType.PODCAST, overall_confidence=-0.1)

    def test_secondary_types_max_not_enforced_by_pydantic(self):
        """Secondary types limit is enforced by router logic, not model."""
        cc = ContentClassification(
            primary_type=ContentType.PODCAST,
            secondary_types=[ContentType.INTERVIEW, ContentType.COMMENTARY, ContentType.EDUCATIONAL, ContentType.NEWS],
        )
        assert len(cc.secondary_types) == 4


class TestContentProcessingProfile:
    def test_defaults(self):
        p = ContentProcessingProfile()
        assert p.schema_version == 1
        assert p.conversation_weight == 0.5
        assert p.visual_weight == 0.5
        assert p.speaker_tracking_priority == ProcessingPriority.MEDIUM
        assert p.topic_detection_strategy == TopicDetectionStrategy.DEFAULT
        assert p.expected_narrative_style == NarrativeStyle.UNKNOWN

    def test_all_weights_bounded(self):
        p = ContentProcessingProfile()
        for field in ("conversation_weight", "visual_weight", "transcript_weight",
                       "ocr_weight", "scene_weight", "emotion_weight"):
            with pytest.raises(ValidationError):
                ContentProcessingProfile(**{field: -0.1})
            with pytest.raises(ValidationError):
                ContentProcessingProfile(**{field: 1.1})

    def test_schema_version_ge_one(self):
        with pytest.raises(ValidationError):
            ContentProcessingProfile(schema_version=0)

    def test_serialization_round_trip(self):
        p = ContentProcessingProfile(
            conversation_weight=0.85,
            visual_weight=0.20,
            transcript_weight=0.85,
            speaker_tracking_priority=ProcessingPriority.HIGH,
            topic_detection_strategy=TopicDetectionStrategy.CONVERSATION,
            expected_narrative_style=NarrativeStyle.CONVERSATIONAL,
        )
        dumped = p.model_dump(mode="json")
        loaded = ContentProcessingProfile.model_validate(dumped)
        assert loaded.conversation_weight == 0.85
        assert loaded.speaker_tracking_priority == ProcessingPriority.HIGH
        assert loaded.topic_detection_strategy == TopicDetectionStrategy.CONVERSATION


class TestContentRoutingResult:
    def test_defaults(self):
        cc = ContentClassification(primary_type=ContentType.UNKNOWN)
        p = ContentProcessingProfile()
        result = ContentRoutingResult(
            video_id="vid_001",
            classification=cc,
            processing_profile=p,
        )
        assert result.schema_version == 1
        assert result.router_version == "1.0"
        assert result.elapsed_seconds is None
        assert isinstance(result.generated_at, datetime)
        assert result.generated_at.tzinfo is not None

    def test_elapsed_seconds_ge_zero(self):
        cc = ContentClassification(primary_type=ContentType.UNKNOWN)
        p = ContentProcessingProfile()
        with pytest.raises(ValidationError):
            ContentRoutingResult(
                video_id="vid_001", classification=cc, processing_profile=p,
                elapsed_seconds=-0.1,
            )

    def test_generated_at_auto_set(self):
        cc = ContentClassification(primary_type=ContentType.UNKNOWN)
        p = ContentProcessingProfile()
        before = datetime.now(timezone.utc)
        result = ContentRoutingResult(video_id="vid_001", classification=cc, processing_profile=p)
        after = datetime.now(timezone.utc)
        assert before <= result.generated_at <= after

    def test_serialization_round_trip(self):
        cc = ContentClassification(
            primary_type=ContentType.PODCAST,
            overall_confidence=0.85,
            reasoning="Strong podcast signals from metadata and transcript",
        )
        p = ContentProcessingProfile(conversation_weight=0.85)
        result = ContentRoutingResult(
            video_id="vid_001", classification=cc, processing_profile=p,
            router_version="1.0", elapsed_seconds=0.042,
        )
        dumped = result.model_dump(mode="json")
        loaded = ContentRoutingResult.model_validate(dumped)
        assert loaded.video_id == "vid_001"
        assert loaded.classification.primary_type == ContentType.PODCAST
        assert loaded.classification.overall_confidence == 0.85
        assert loaded.processing_profile.conversation_weight == 0.85
        assert loaded.elapsed_seconds == 0.042
        assert loaded.router_version == "1.0"

    def test_schema_version_ge_one(self):
        cc = ContentClassification(primary_type=ContentType.UNKNOWN)
        p = ContentProcessingProfile()
        with pytest.raises(ValidationError):
            ContentRoutingResult(
                video_id="vid_001", classification=cc, processing_profile=p,
                schema_version=0,
            )


class TestRouterConfig:
    def test_defaults(self):
        cfg = RouterConfig()
        assert cfg.enabled is True
        assert cfg.min_confidence_for_primary == 0.3
        assert cfg.min_confidence_for_secondary == 0.15
        assert cfg.unknown_confidence_threshold == 0.2

    def test_confidence_bounds(self):
        for field in ("min_confidence_for_primary", "min_confidence_for_secondary",
                       "unknown_confidence_threshold"):
            with pytest.raises(ValidationError):
                RouterConfig(**{field: -0.1})
            with pytest.raises(ValidationError):
                RouterConfig(**{field: 1.1})


# ═══════════════════════════════════════════════════════════════════════
# 2. SIGNAL ANALYSIS
# ═══════════════════════════════════════════════════════════════════════

class TestAnalyzeTitleMetadata:
    def test_none_metadata_returns_empty(self):
        assert analyze_title_metadata(None) == []

    def test_podcast_title_detection(self):
        meta = GraphMetadata(
            video_id="v1",
            title="Welcome to The Podcast Episode 42",
            description="In this episode we're joined by a special guest. Let's dive in!",
            source_type="youtube",
        )
        contributions = analyze_title_metadata(meta)
        assert len(contributions) >= 1
        assert contributions[0].signal == SignalType.METADATA_TITLE
        assert contributions[0].confidence > 0.0
        assert contributions[0].weight == 0.25

    def test_tutorial_title_detection(self):
        meta = GraphMetadata(
            video_id="v1",
            title="How to Build a Web App — Step by Step Tutorial",
            description="Follow along as I show you how to build a complete web app. First you set up the project...",
            source_type="youtube",
        )
        contributions = analyze_title_metadata(meta)
        assert len(contributions) >= 1
        assert contributions[0].confidence > 0.0

    def test_source_type_signal(self):
        meta = GraphMetadata(video_id="v1", title="Test", source_type="vimeo")
        contributions = analyze_title_metadata(meta)
        source_types = [c for c in contributions if c.signal == SignalType.METADATA_SOURCE_TYPE]
        assert len(source_types) == 1
        assert source_types[0].confidence == 1.0

    def test_unknown_source_type_no_signal(self):
        meta = GraphMetadata(video_id="v1", title="Test", source_type="unknown")
        contributions = analyze_title_metadata(meta)
        source_types = [c for c in contributions if c.signal == SignalType.METADATA_SOURCE_TYPE]
        assert len(source_types) == 0


class TestAnalyzeTranscript:
    def test_none_transcript_returns_empty(self):
        assert analyze_transcript(None) == []

    def test_empty_transcript_returns_empty(self):
        t = TranscriptLayer(full_text="")
        assert analyze_transcript(t) == []

    def test_podcast_transcript_detection(self):
        t = TranscriptLayer(
            full_text="Welcome to the podcast. In this episode we're joined by a guest. "
                       "Today we're talking about AI. Let's dive in. Thanks for listening.",
            word_count=24,
        )
        contributions = analyze_transcript(t)
        vocabulary = [c for c in contributions if c.signal == SignalType.TRANSCRIPT_VOCABULARY]
        assert len(vocabulary) == 1
        assert vocabulary[0].confidence > 0.0

    def test_high_question_ratio_signals_interview(self):
        t = TranscriptLayer(
            full_text="What do you think? How did you start? Can you explain that? "
                       "What was your motivation? Why did you choose this?",
            word_count=20,
        )
        contributions = analyze_transcript(t)
        dialogue = [c for c in contributions if c.signal == SignalType.TRANSCRIPT_DIALOGUE_STRUCTURE]
        assert len(dialogue) >= 1
        assert dialogue[0].confidence > 0.0

    def test_language_signal(self):
        t = TranscriptLayer(full_text="Hello world", word_count=2, language="en")
        contributions = analyze_transcript(t)
        lang = [c for c in contributions if c.signal == SignalType.TRANSCRIPT_LANGUAGE]
        assert len(lang) == 1
        assert lang[0].evidence == "Detected language: en"


class TestAnalyzeFeatures:
    def test_none_features_returns_empty(self):
        brain = VideoBrain.assemble(video_id="v1")
        assert analyze_features(brain) == []

    def test_speech_ratio_signal(self):
        brain = VideoBrain.assemble(video_id="v1")
        brain.features = FeatureLayer(
            speech_ratio=0.75,
            silence_ratio=0.1,
            analysis_status="completed",
        )
        contributions = analyze_features(brain)
        speech = [c for c in contributions if c.signal == SignalType.FEATURE_SPEECH_RATIO]
        assert len(speech) == 1
        assert speech[0].confidence == 0.75

    def test_high_music_ratio_signal(self):
        brain = VideoBrain.assemble(video_id="v1")
        brain.features = FeatureLayer(
            music_ratio=0.6,
            speech_ratio=0.2,
            analysis_status="completed",
        )
        contributions = analyze_features(brain)
        music = [c for c in contributions if c.signal == SignalType.FEATURE_MUSIC_RATIO]
        assert len(music) == 1
        assert music[0].confidence > 0.0

    def test_low_music_ratio_no_signal(self):
        brain = VideoBrain.assemble(video_id="v1")
        brain.features = FeatureLayer(
            music_ratio=0.1,
            speech_ratio=0.8,
            analysis_status="completed",
        )
        contributions = analyze_features(brain)
        music = [c for c in contributions if c.signal == SignalType.FEATURE_MUSIC_RATIO]
        assert len(music) == 0

    def test_audio_events_signal(self):
        brain = VideoBrain.assemble(video_id="v1")
        brain.features = FeatureLayer(
            speech_ratio=0.5,
            audio_events=[AudioEvent(event_type="applause", start=10.0, end=12.0)],
            total_audio_events=1,
            analysis_status="completed",
        )
        contributions = analyze_features(brain)
        events = [c for c in contributions if c.signal == SignalType.FEATURE_AUDIO_EVENTS]
        assert len(events) >= 1

    def test_not_run_features_are_not_measurements(self):
        """A transcription-seed layer must not look like a zero-signal result."""
        brain = VideoBrain.assemble(video_id="v1")
        brain.features = FeatureLayer(
            speech_ratio=1.0,
            total_audio_events=0,
            analysis_status="not_run",
            analysis_method="transcription_seed",
        )

        assert analyze_features(brain) == []

    def test_failed_or_unavailable_features_are_ignored(self):
        for status in ("failed", "unavailable"):
            brain = VideoBrain.assemble(video_id="v1")
            brain.features = FeatureLayer(
                speech_ratio=0.9,
                analysis_status=status,
            )
            assert analyze_features(brain) == []

    def test_legacy_feature_layer_without_status_is_ignored(self):
        """v1 records have no explicit status and must not be trusted blindly."""
        brain = VideoBrain.assemble(video_id="v1")
        brain.features = FeatureLayer(
            schema_version=1,
            speech_ratio=0.9,
            total_audio_events=4,
        )

        assert analyze_features(brain) == []


class TestAnalyzeStructure:
    def test_none_structure_returns_empty(self):
        brain = VideoBrain.assemble(video_id="v1")
        assert analyze_structure(brain) == []

    def test_scene_frequency_signal(self):
        brain = VideoBrain.assemble(video_id="v1")
        brain.metadata = GraphMetadata(video_id="v1", duration_seconds=600.0)
        brain.structure = StructureLayer(
            segments=[SegmentStructure(segment_index=i, start=float(i*30), end=float(i*30+30)) for i in range(20)],
            total_scene_cuts=40,
            total_segments=20,
        )
        contributions = analyze_structure(brain)
        scene = [c for c in contributions if c.signal == SignalType.STRUCTURE_SCENE_FREQUENCY]
        assert len(scene) >= 1
        assert scene[0].confidence > 0.0

    def test_no_duration_skips_scene_frequency(self):
        brain = VideoBrain.assemble(video_id="v1")
        brain.structure = StructureLayer(total_scene_cuts=10, total_segments=5)
        contributions = analyze_structure(brain)
        scene = [c for c in contributions if c.signal == SignalType.STRUCTURE_SCENE_FREQUENCY]
        assert len(scene) == 0


class TestAnalyzeAll:
    def test_empty_brain_returns_empty(self):
        brain = VideoBrain.assemble(video_id="v1")
        assert analyze_all(brain) == []

    def test_with_metadata_only(self):
        brain = VideoBrain.assemble(video_id="v1")
        brain.metadata = GraphMetadata(video_id="v1", title="Test Video")
        contributions = analyze_all(brain)
        assert len(contributions) > 0


# ═══════════════════════════════════════════════════════════════════════
# 3. CLASSIFICATION
# ═══════════════════════════════════════════════════════════════════════

class TestClassify:

    def _make_brain(self, video_id: str = "v1", title: str = "", description: str = "",
                     transcript_text: str = "", duration: float | None = None) -> VideoBrain:
        brain = VideoBrain.assemble(video_id=video_id)
        if title or description:
            brain.metadata = GraphMetadata(
                video_id=video_id, title=title, description=description,
                duration_seconds=duration,
            )
        if transcript_text:
            brain.transcript = TranscriptLayer(
                full_text=transcript_text,
                word_count=len(transcript_text.split()),
            )
        return brain

    def test_unknown_with_no_signals(self):
        router = ContentTypeRouter()
        brain = self._make_brain()
        result = router.route(brain)
        assert result.classification.primary_type == ContentType.UNKNOWN
        assert result.classification.overall_confidence <= 0.2

    def test_podcast_classification(self):
        router = ContentTypeRouter()
        brain = self._make_brain(
            title="Welcome to The Podcast Episode 42",
            description="In this episode we're joined by a special guest. Today we're talking about AI.",
            transcript_text="Welcome to the podcast. Let's dive in. Today we're talking about AI. Thanks for listening. We're joined by an expert.",
        )
        result = router.route(brain)
        assert result.classification.primary_type == ContentType.PODCAST

    def test_interview_classification(self):
        router = ContentTypeRouter()
        brain = self._make_brain(
            title="Interview with John Doe",
            description="An exclusive interview where we ask John about his journey.",
            transcript_text="Tell us about yourself. How did you start? What was your experience? Great question! Thanks for coming on.",
        )
        result = router.route(brain)
        assert result.classification.primary_type == ContentType.INTERVIEW

    def test_tutorial_classification(self):
        router = ContentTypeRouter()
        brain = self._make_brain(
            title="How to Build a Web App — Step by Step Tutorial",
            description="Follow along with this tutorial. First you set up, then you configure.",
            transcript_text="Let me show you how to build this. First you click here, then you select the option. Follow along with this tutorial. Let's get started.",
        )
        result = router.route(brain)
        assert result.classification.primary_type == ContentType.TUTORIAL

    def test_coding_classification(self):
        router = ContentTypeRouter()
        brain = self._make_brain(
            title="Python Tutorial — Learn Functions and Classes",
            transcript_text="In this video we'll write a function. We import the library and define a class. The variable is set and we return the result.",
        )
        result = router.route(brain)
        assert result.classification.primary_type == ContentType.CODING

    def test_gaming_classification(self):
        router = ContentTypeRouter()
        brain = self._make_brain(
            title="Minecraft Lets Play — Gameplay Walkthrough",
            transcript_text="Welcome to the gameplay. Let's play this walkthrough. GG! That boss fight was epic. Time to level up.",
        )
        result = router.route(brain)
        assert result.classification.primary_type == ContentType.GAMING

    def test_news_classification(self):
        router = ContentTypeRouter()
        brain = self._make_brain(
            title="Breaking News: Election Results Today",
            description="Live coverage of today's breaking news. The president speaks. According to sources, this just in.",
            transcript_text="This just in. Breaking news from the government. The president has announced. According to sources, the election results are in.",
        )
        result = router.route(brain)
        assert result.classification.primary_type == ContentType.NEWS

    def test_reaction_classification(self):
        router = ContentTypeRouter()
        brain = self._make_brain(
            title="Reacting to the Latest Movie Trailer",
            description="My reaction to the new trailer. First time watching!",
            transcript_text="Oh my god, I can't believe this. Wait what? My reaction to this scene. That's insane! Let's watch it again. My face when...",
        )
        result = router.route(brain)
        assert result.classification.primary_type == ContentType.REACTION

    def test_educational_classification(self):
        router = ContentTypeRouter()
        brain = self._make_brain(
            title="The Science of Climate Change — Educational Video",
            description="Learn how climate change works. Understand the science behind it.",
            transcript_text="Educational content about climate change. Learn how the greenhouse effect works. What is global warming? Introduction to climate science. The basics of climate modeling.",
        )
        result = router.route(brain)
        assert result.classification.primary_type == ContentType.EDUCATIONAL

    def test_music_classification(self):
        router = ContentTypeRouter()
        brain = self._make_brain(
            title="Official Music Video — New Song 2024",
            description="Official audio for the new track featuring amazing vocals.",
            transcript_text="This is our new song from the album. The track features amazing vocals. Lyrics about life and love. Official music video.",
        )
        result = router.route(brain)
        assert result.classification.primary_type == ContentType.MUSIC

    def test_livestream_classification(self):
        router = ContentTypeRouter()
        brain = self._make_brain(
            title="Live Stream — Gaming Session",
            description="Going live now! Stream starting. Hey chat!",
            transcript_text="Hey chat! Going live now. Thanks for the follow. Donation received! Stream starting in 3, 2, 1. Live now!",
        )
        result = router.route(brain)
        assert result.classification.primary_type == ContentType.LIVESTREAM

    def test_vlog_classification(self):
        router = ContentTypeRouter()
        brain = self._make_brain(
            title="Day in the Life Vlog",
            description="Come with me for a daily vlog. Morning routine and evening routine.",
            transcript_text="Hey guys, today I'm vlogging my day. Come with me for a morning routine. Just hanging out in this daily vlog.",
        )
        result = router.route(brain)
        assert result.classification.primary_type == ContentType.VLOG

    def test_lecture_classification(self):
        router = ContentTypeRouter()
        brain = self._make_brain(
            title="Lecture 5: Quantum Mechanics",
            description="Professor explains the key concepts and theorem. Today we'll cover the hypothesis.",
            transcript_text="Today we'll cover quantum mechanics. Recall that the theorem states... Let me explain the fundamental definition. As we discussed last lecture, the equation is...",
        )
        result = router.route(brain)
        assert result.classification.primary_type == ContentType.LECTURE

    def test_sports_classification(self):
        router = ContentTypeRouter()
        brain = self._make_brain(
            title="Football Highlights: Goal of the Season",
            description="Match highlights with touchdowns and slam dunks. Championship final score.",
            transcript_text="What a goal! Touchdown! That's a home run! The match goes into overtime. Championship final score. Let's watch the replay.",
        )
        result = router.route(brain)
        assert result.classification.primary_type == ContentType.SPORTS

    def test_commentary_classification(self):
        router = ContentTypeRouter()
        brain = self._make_brain(
            title="My Thoughts on the Latest Tech News",
            description="In my opinion, honestly, here's my take on the situation.",
            transcript_text="My thoughts on this: I think the situation is complex. Honestly, in my opinion, here's my take. Let's talk about what happened. Frankly, I believe...",
        )
        result = router.route(brain)
        assert result.classification.primary_type == ContentType.COMMENTARY

    def test_documentary_classification(self):
        router = ContentTypeRouter()
        brain = self._make_brain(
            title="The History of Ancient Civilizations — Documentary",
            description="An in-depth documentary uncovering the truth about ancient civilizations.",
            transcript_text="This documentary explores the story of ancient civilizations. Through rare footage and exclusive investigation, we uncover the history.",
        )
        result = router.route(brain)
        assert result.classification.primary_type == ContentType.DOCUMENTARY

    def test_explainer_classification(self):
        router = ContentTypeRouter()
        brain = self._make_brain(
            title="How Quantum Computers Work — Explained",
            description="Let me break this down in simple terms. Here's how it works.",
            transcript_text="Quantum computing explained. Here's how it works. The reason why quantum computers are faster is because... Let me break this down in simple terms. That's why they're revolutionary.",
        )
        result = router.route(brain)
        assert result.classification.primary_type == ContentType.EXPLAINER

    def test_movie_breakdown_classification(self):
        router = ContentTypeRouter()
        brain = self._make_brain(
            title="Inception Ending Explained — Movie Breakdown",
            description="Spoiler analysis with hidden details and easter eggs. Review of the director's cinematography.",
            transcript_text="Let's break down the ending. Spoiler alert! This analysis covers hidden easter eggs and the director's cinematography. The score and hidden details reveal...",
        )
        result = router.route(brain)
        assert result.classification.primary_type == ContentType.MOVIE_BREAKDOWN

    def test_entertainment_classification(self):
        router = ContentTypeRouter()
        brain = self._make_brain(
            title="Funny Moments Compilation — Entertainment",
            description="Entertainment video with hilarious moments.",
        )
        result = router.route(brain)
        # Weak signals may fall to UNKNOWN — ensure the router doesn't crash
        assert result.classification.primary_type is not None

    def test_mixed_signals_selects_highest_confidence(self):
        router = ContentTypeRouter()
        brain = self._make_brain(
            title="Interview with Professor — Educational Discussion",
            description="Interview with a professor about quantum physics. Educational lecture on advanced topics.",
            transcript_text="Tell us about your research. How did you discover this? What was your breakthrough? In this lecture, we cover the key concepts. The theorem shows that...",
        )
        result = router.route(brain)
        # Both interview and educational keywords present — the classifier picks the dominant one
        assert result.classification.primary_type in (
            ContentType.INTERVIEW, ContentType.EDUCATIONAL, ContentType.LECTURE,
        )

    def test_classification_contains_reasoning_trace(self):
        router = ContentTypeRouter()
        brain = self._make_brain(
            title="Welcome to The Podcast",
            transcript_text="Welcome to the podcast. Today we're talking about AI.",
        )
        result = router.route(brain)
        assert len(result.classification.reasoning) > 0
        assert "podcast" in result.classification.reasoning.lower()

    def test_classification_contains_signal_contributions(self):
        router = ContentTypeRouter()
        brain = self._make_brain(
            title="Tutorial: Learn Python",
            transcript_text="Follow along with this tutorial. First you set up Python.",
        )
        result = router.route(brain)
        assert len(result.classification.signal_contributions) > 0

    def test_classification_returns_unknown_with_reasoning(self):
        router = ContentTypeRouter()
        brain = self._make_brain(video_id="v1")
        result = router.route(brain)
        assert result.classification.primary_type == ContentType.UNKNOWN
        assert len(result.classification.reasoning) > 0
        assert result.classification.overall_confidence <= 0.2

    def test_duration_heuristic_long_form(self):
        router = ContentTypeRouter()
        brain = self._make_brain(
            title="Podcast Episode",
            transcript_text="Welcome to the podcast. Today we're talking about AI. Thanks for listening.",
            duration=3600.0,
        )
        result = router.route(brain)
        assert result.classification.primary_type == ContentType.PODCAST


# ═══════════════════════════════════════════════════════════════════════
# 4. PROFILE BUILDING
# ═══════════════════════════════════════════════════════════════════════

class TestProfileBuilding:
    def _make_and_route(self, title: str, transcript: str = "") -> ContentRoutingResult:
        router = ContentTypeRouter()
        brain = VideoBrain.assemble(video_id="v1")
        brain.metadata = GraphMetadata(video_id="v1", title=title, duration_seconds=600.0)
        if transcript:
            brain.transcript = TranscriptLayer(full_text=transcript, word_count=len(transcript.split()))
        return router.route(brain)

    def test_podcast_profile(self):
        result = self._make_and_route(
            "Welcome to The Podcast Episode 1",
            "Welcome to the podcast. In this episode we discuss AI. Thanks for listening.",
        )
        p = result.processing_profile
        assert p.conversation_weight == 0.85
        assert p.speaker_tracking_priority == ProcessingPriority.HIGH
        assert p.topic_detection_strategy == TopicDetectionStrategy.CONVERSATION
        assert p.expected_narrative_style == NarrativeStyle.CONVERSATIONAL

    def test_coding_profile(self):
        result = self._make_and_route(
            "Python Tutorial — Functions and Classes",
            "In this video we define a function. We import a library and create a class.",
        )
        p = result.processing_profile
        assert p.ocr_weight == 0.80
        assert p.visual_weight == 0.90
        assert p.transcript_weight == 0.40
        assert p.speaker_tracking_priority == ProcessingPriority.LOW
        assert p.scene_detection_priority == ProcessingPriority.HIGH

    def test_educational_profile(self):
        result = self._make_and_route(
            "Introduction to Quantum Physics — Educational",
            "Learn how quantum physics works. Understand the basics of quantum mechanics.",
        )
        p = result.processing_profile
        assert p.conversation_weight == 0.50
        assert p.transcript_weight == 0.85
        assert p.emotion_weight == 0.20
        assert p.expected_highlight_behaviour == "information_dense"

    def test_documentary_profile(self):
        result = self._make_and_route(
            "The Story of Ancient Rome — Documentary",
            "This documentary uncovers the history of ancient Rome through rare footage.",
        )
        p = result.processing_profile
        assert p.scene_weight == 0.75
        assert p.story_detection_strategy == "narrative_arc"
        assert p.expected_narrative_style == NarrativeStyle.DOCUMENTARY
        assert p.expected_clip_style == "story_moments"

    def test_reaction_profile(self):
        result = self._make_and_route(
            "Reacting to the New Movie Trailer",
            "Oh my god! I can't believe this. My reaction to the trailer. That's insane!",
        )
        p = result.processing_profile
        assert p.emotion_weight == 0.75
        assert p.expected_narrative_style == NarrativeStyle.CONVERSATIONAL
        assert p.speaker_tracking_priority == ProcessingPriority.HIGH

    def test_sports_profile(self):
        result = self._make_and_route(
            "Football Highlights: Goal of the Season",
            "What a goal! Touchdown! Championship final score. Let's watch the replay.",
        )
        p = result.processing_profile
        assert p.visual_weight == 0.90  # sports is in is_visual category
        assert p.emotion_weight == 0.70
        assert p.scene_detection_priority == ProcessingPriority.HIGH
        assert p.expected_highlight_behaviour == "action_peaks"  # sports is in is_visual category

    def test_unknown_profile_is_safe_defaults(self):
        result = self._make_and_route("Random Video")
        p = result.processing_profile
        assert 0.0 <= p.conversation_weight <= 1.0
        assert 0.0 <= p.visual_weight <= 1.0
        assert p.speaker_tracking_priority is not None
        assert p.topic_detection_strategy is not None


# ═══════════════════════════════════════════════════════════════════════
# 5. ROUTER INTEGRATION
# ═══════════════════════════════════════════════════════════════════════

class TestRouterIntegration:
    def test_route_returns_strongly_typed_result(self):
        router = ContentTypeRouter()
        brain = VideoBrain.assemble(video_id="v1")
        result = router.route(brain)
        assert isinstance(result, ContentRoutingResult)
        assert isinstance(result.classification, ContentClassification)
        assert isinstance(result.processing_profile, ContentProcessingProfile)

    def test_route_sets_video_id(self):
        router = ContentTypeRouter()
        brain = VideoBrain.assemble(video_id="vid_xyz")
        result = router.route(brain)
        assert result.video_id == "vid_xyz"

    def test_route_sets_elapsed_seconds(self):
        router = ContentTypeRouter()
        brain = VideoBrain.assemble(video_id="v1")
        brain.metadata = GraphMetadata(video_id="v1", title="Test")
        result = router.route(brain)
        assert result.elapsed_seconds is not None
        assert result.elapsed_seconds >= 0.0

    def test_route_sets_generated_at(self):
        router = ContentTypeRouter()
        brain = VideoBrain.assemble(video_id="v1")
        result = router.route(brain)
        assert isinstance(result.generated_at, datetime)
        assert result.generated_at.tzinfo is not None

    def test_router_version_constant(self):
        router = ContentTypeRouter()
        brain = VideoBrain.assemble(video_id="v1")
        result = router.route(brain)
        assert result.router_version == "1.0"

    def test_custom_config(self):
        """Router accepts overridden config."""
        config = RouterConfig(min_confidence_for_secondary=0.3, unknown_confidence_threshold=0.4)
        router = ContentTypeRouter(config=config)
        brain = VideoBrain.assemble(video_id="v1")
        result = router.route(brain)
        assert result.classification.overall_confidence >= 0.0
        # With no signals, unknown confidence should not exceed threshold
        assert result.classification.overall_confidence <= 0.4

    def test_router_ignores_unprocessed_feature_layer(self):
        router = ContentTypeRouter()
        brain = VideoBrain.assemble(video_id="v1")
        brain.features = FeatureLayer(
            speech_ratio=1.0,
            analysis_status="not_run",
            analysis_method="transcription_seed",
        )

        result = router.route(brain)

        assert result.classification.primary_type == ContentType.UNKNOWN
        assert result.classification.signal_contributions == []

    def test_deterministic(self):
        """Same input produces same output."""
        router = ContentTypeRouter()
        brain1 = VideoBrain.assemble(video_id="v1")
        brain1.metadata = GraphMetadata(video_id="v1", title="Podcast Episode")
        brain2 = VideoBrain.assemble(video_id="v1")
        brain2.metadata = GraphMetadata(video_id="v1", title="Podcast Episode")
        r1 = router.route(brain1)
        r2 = router.route(brain2)
        assert r1.classification.primary_type == r2.classification.primary_type
        assert r1.processing_profile.conversation_weight == r2.processing_profile.conversation_weight


# ═══════════════════════════════════════════════════════════════════════
# 6. VIDEO BRAIN INTEGRATION
# ═══════════════════════════════════════════════════════════════════════

class TestVideoBrainIntegration:
    def test_routing_field_accepts_strongly_typed_result(self):
        brain = VideoBrain.assemble(video_id="v1")
        cc = ContentClassification(primary_type=ContentType.PODCAST)
        profile = ContentProcessingProfile()
        routing = ContentRoutingResult(
            video_id="v1", classification=cc, processing_profile=profile,
        )
        brain.routing = routing
        assert isinstance(brain.routing, ContentRoutingResult)
        assert brain.routing.classification.primary_type == ContentType.PODCAST

    def test_routing_in_assemble(self):
        cc = ContentClassification(primary_type=ContentType.TUTORIAL)
        profile = ContentProcessingProfile()
        routing = ContentRoutingResult(video_id="v1", classification=cc, processing_profile=profile)
        brain = VideoBrain.assemble(video_id="v1", routing=routing)
        assert brain.routing is not None
        assert brain.routing.classification.primary_type == ContentType.TUTORIAL

    def test_populated_layers_includes_routing(self):
        brain = VideoBrain.assemble(video_id="v1")
        assert "routing" not in brain.populated_layers

        cc = ContentClassification(primary_type=ContentType.UNKNOWN)
        profile = ContentProcessingProfile()
        brain.routing = ContentRoutingResult(video_id="v1", classification=cc, processing_profile=profile)
        assert "routing" in brain.populated_layers

    def test_is_complete_not_affected_by_routing(self):
        """is_complete only checks the 6 graph layers, not intelligence modules."""
        brain = VideoBrain.assemble(video_id="v1")
        assert brain.is_complete is False  # no layers

        cc = ContentClassification(primary_type=ContentType.UNKNOWN)
        profile = ContentProcessingProfile()
        routing = ContentRoutingResult(video_id="v1", classification=cc, processing_profile=profile)
        brain.routing = routing
        assert brain.is_complete is False  # still missing layers

    def test_routing_serialization_round_trip(self):
        cc = ContentClassification(
            primary_type=ContentType.PODCAST,
            overall_confidence=0.85,
        )
        profile = ContentProcessingProfile(conversation_weight=0.85)
        routing = ContentRoutingResult(
            video_id="v1", classification=cc, processing_profile=profile,
            elapsed_seconds=0.05,
        )
        brain = VideoBrain.assemble(video_id="v1", routing=routing)
        dumped = brain.model_dump(mode="json")
        loaded = VideoBrain.model_validate(dumped)
        assert loaded.routing is not None
        assert loaded.routing.classification.primary_type == ContentType.PODCAST
        assert loaded.routing.processing_profile.conversation_weight == 0.85
        assert loaded.routing.elapsed_seconds == 0.05
        assert loaded.routing.classification.overall_confidence == 0.85


# ═══════════════════════════════════════════════════════════════════════
# 7. CALIBRATION BASELINE
# ═══════════════════════════════════════════════════════════════════════

class TestRoutingCalibration:
    """Measure the current heuristic instead of assuming it is calibrated.

    These are deliberately small, labelled examples. They do not prove
    production accuracy; they make the current uncalibrated behaviour
    measurable and force a future calibration change to update this baseline.
    """

    LABELLED_EXAMPLES = [
        (
            "podcast",
            "Welcome to The Podcast Episode 42",
            "Welcome to the podcast. Let's dive in. Today we're talking "
            "about AI. Thanks for listening. We're joined by an expert.",
            ContentType.PODCAST,
        ),
        (
            "tutorial",
            "How to Build a Web App — Step by Step Tutorial",
            "Let me show you how to build this. First you click here, then "
            "you select the option. Follow along with this tutorial. Let's "
            "get started.",
            ContentType.TUTORIAL,
        ),
        (
            "coding",
            "Python Tutorial — Learn Functions and Classes",
            "In this video we'll write a function. We import the library and "
            "define a class. The variable is set and we return the result.",
            ContentType.CODING,
        ),
        (
            "news",
            "Breaking News: Election Results Today",
            "This just in. Breaking news from the government. The president "
            "has announced. According to sources, the election results are in.",
            ContentType.NEWS,
        ),
        (
            "reaction",
            "Reacting to the Latest Movie Trailer",
            "Oh my god, I can't believe this. Wait what? My reaction to this "
            "scene. That's insane! Let's watch it again. My face when...",
            ContentType.REACTION,
        ),
    ]

    @staticmethod
    def _brain(title: str, transcript: str) -> VideoBrain:
        brain = VideoBrain.assemble(video_id="calibration")
        brain.metadata = GraphMetadata(video_id="calibration", title=title)
        brain.transcript = TranscriptLayer(
            full_text=transcript,
            word_count=len(transcript.split()),
        )
        return brain

    @staticmethod
    def _expected_calibration_error(rows: list[tuple[float, bool]]) -> float:
        """Equal-width ECE over the observed confidence range."""
        if not rows:
            return 0.0
        bins = [(i / 10.0, (i + 1) / 10.0) for i in range(10)]
        total = len(rows)
        ece = 0.0
        for low, high in bins:
            bucket = [
                (confidence, correct)
                for confidence, correct in rows
                if low <= confidence < high or (high == 1.0 and confidence == 1.0)
            ]
            if not bucket:
                continue
            average_confidence = sum(c for c, _ in bucket) / len(bucket)
            accuracy = sum(1 for _, correct in bucket if correct) / len(bucket)
            ece += (len(bucket) / total) * abs(accuracy - average_confidence)
        return ece

    def test_labelled_examples_produce_a_measurable_baseline(self):
        router = ContentTypeRouter()
        rows: list[tuple[float, bool]] = []
        predictions: list[tuple[str, ContentType, ContentType]] = []

        for name, title, transcript, expected in self.LABELLED_EXAMPLES:
            result = router.route(self._brain(title, transcript))
            predicted = result.classification.primary_type
            confidence = result.classification.overall_confidence
            rows.append((confidence, predicted == expected))
            predictions.append((name, predicted, expected))

        accuracy = sum(1 for _, correct in rows if correct) / len(rows)
        ece = self._expected_calibration_error(rows)
        mean_confidence = sum(confidence for confidence, _ in rows) / len(rows)

        assert accuracy >= 0.8, predictions
        assert 0.0 <= ece <= 1.0
        # The current score is not a probability: on this labelled set the
        # heuristic is materially miscalibrated (low confidence, high top-1
        # accuracy). A calibrated replacement must update this assertion.
        assert ece > 0.1, {"accuracy": accuracy, "ece": ece, "mean_confidence": mean_confidence}

    def test_confidence_metadata_is_explicit(self):
        result = ContentTypeRouter().route(
            self._brain(
                "Welcome to The Podcast Episode 42",
                "Welcome to the podcast. Today we're talking about AI.",
            )
        )

        assert result.classification.calibration_status == "uncalibrated_heuristic"
        assert (
            result.classification.confidence_semantics
            == "heuristic_evidence_score_not_probability"
        )
        assert result.classification.overall_confidence < 1.0

    def test_primary_threshold_is_documented_as_unenforced(self):
        """The heuristic router does not silently enforce a probability cutoff."""
        config = RouterConfig(min_confidence_for_primary=0.99)
        result = ContentTypeRouter(config=config).route(
            self._brain(
                "Welcome to The Podcast Episode 42",
                "Welcome to the podcast. Today we're talking about AI.",
            )
        )

        assert result.classification.primary_type == ContentType.PODCAST
        assert result.classification.overall_confidence < 0.99
        assert result.classification.calibration_status == "uncalibrated_heuristic"


# ═══════════════════════════════════════════════════════════════════════
# 8. SERVICE INTEGRATION (requires test database)
# ═══════════════════════════════════════════════════════════════════════

class TestServiceIntegration:

    @pytest.fixture
    def repo_and_service(self, tmp_path):
        from infrastructure.config import InfrastructureConfig
        from infrastructure.database.repository import Repository

        config = InfrastructureConfig()
        config.DATABASE_URL = f"sqlite:///{tmp_path / 'test_router_graph.db'}"
        config.STORAGE_BASE = tmp_path

        repo = Repository(config=config)
        repo.create_job("vid_001", "youtube")
        svc = VideoIntelligenceGraphService(repo=repo)
        return repo, svc

    def test_save_routing(self, repo_and_service):
        _, svc = repo_and_service
        cc = ContentClassification(primary_type=ContentType.PODCAST, overall_confidence=0.85)
        profile = ContentProcessingProfile(conversation_weight=0.85)
        routing = ContentRoutingResult(video_id="vid_001", classification=cc, processing_profile=profile)
        svc.save_routing("vid_001", routing)

        assert svc.layer_exists("vid_001", GraphLayerType.CONTENT_ROUTING) is True

    def test_load_routing(self, repo_and_service):
        _, svc = repo_and_service
        cc = ContentClassification(primary_type=ContentType.TUTORIAL, overall_confidence=0.75)
        profile = ContentProcessingProfile(transcript_weight=0.85)
        routing = ContentRoutingResult(video_id="vid_001", classification=cc, processing_profile=profile)
        svc.save_routing("vid_001", routing)

        loaded = svc.load_routing("vid_001")
        assert loaded is not None
        assert loaded.video_id == "vid_001"
        assert loaded.classification.primary_type == ContentType.TUTORIAL
        assert loaded.classification.overall_confidence == 0.75
        assert loaded.processing_profile.transcript_weight == 0.85

    def test_load_routing_nonexistent_returns_none(self, repo_and_service):
        _, svc = repo_and_service
        assert svc.load_routing("vid_001") is None

    def test_load_all_includes_routing(self, repo_and_service):
        _, svc = repo_and_service
        meta = GraphMetadata(video_id="vid_001", title="Test Video")
        svc.save_metadata("vid_001", meta)

        brain_before = svc.load_all("vid_001")
        assert brain_before.routing is None

        cc = ContentClassification(primary_type=ContentType.PODCAST)
        profile = ContentProcessingProfile()
        routing = ContentRoutingResult(video_id="vid_001", classification=cc, processing_profile=profile)
        svc.save_routing("vid_001", routing)

        brain_after = svc.load_all("vid_001")
        assert brain_after.routing is not None
        assert brain_after.routing.classification.primary_type == ContentType.PODCAST

    def test_delete_graph_removes_routing(self, repo_and_service):
        _, svc = repo_and_service
        cc = ContentClassification(primary_type=ContentType.PODCAST)
        profile = ContentProcessingProfile()
        routing = ContentRoutingResult(video_id="vid_001", classification=cc, processing_profile=profile)
        svc.save_routing("vid_001", routing)
        svc.delete_video_graph("vid_001")
        assert svc.load_routing("vid_001") is None

    def test_save_routing_with_empty_classification(self, repo_and_service):
        _, svc = repo_and_service
        cc = ContentClassification(primary_type=ContentType.UNKNOWN, overall_confidence=0.0)
        profile = ContentProcessingProfile()
        routing = ContentRoutingResult(video_id="vid_001", classification=cc, processing_profile=profile)
        svc.save_routing("vid_001", routing)
        loaded = svc.load_routing("vid_001")
        assert loaded.classification.primary_type == ContentType.UNKNOWN
        assert loaded.classification.overall_confidence == 0.0


# Need to import these for the service tests
from services.video_intelligence_graph.service import VideoIntelligenceGraphService
from services.video_intelligence_graph.versioning import GraphLayerType
