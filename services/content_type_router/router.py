"""
services/content_type_router/router.py

Content Type Router — first intelligent decision-maker in Studio Horizon.

The router inspects all available signals in the Video Brain and produces
a ContentRoutingResult containing:
  1. ContentClassification — multi-label type prediction with confidence
  2. ContentProcessingProfile — processing strategy for downstream modules
  3. Explainability — reasoning trace and per-signal contributions

Design:
  - Stateless: all input comes from the Video Brain, all output goes to
    the ContentRoutingResult (which is then stored in the Video Brain).
  - Deterministic: given the same Video Brain, the router produces the
    same result. No random seeds or non-deterministic ML.
  - Graceful degradation: missing signals produce partial results, never
    errors. Unknown type is always a valid fallback.
  - Extensible: new content types and signal analyzers can be added
    without modifying existing code (Open/Closed principle).

Usage:
    router = ContentTypeRouter()
    brain = graph_service.load_all(video_id)
    result = router.route(brain)
    # Store result in Video Brain
    brain.routing = result
"""

from __future__ import annotations

import logging
import re
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from services.video_intelligence_graph.models import VideoBrain

from .models import (
    ContentClassification,
    ContentProcessingProfile,
    ContentRoutingResult,
    ContentType,
    NarrativeStyle,
    ProcessingPriority,
    RouterConfig,
    SignalContribution,
    TopicDetectionStrategy,
)
from .signals import analyze_all


logger = logging.getLogger(__name__)


class ContentTypeRouter:
    """
    Routes a video to its optimal processing strategy.

    The router is the first intelligent decision-maker in the pipeline.
    It does NOT classify "what is this video" — it answers "HOW should
    we understand this video?"

    All routing logic is deterministic heuristic analysis of available
    signals. A future ML model can replace this class entirely without
    changing downstream modules, because the output contract
    (ContentRoutingResult) is the same.
    """

    def __init__(self, config: RouterConfig | None = None) -> None:
        self._config = config or RouterConfig()

    def route(self, brain: VideoBrain) -> ContentRoutingResult:
        """
        Route a video to its optimal processing strategy.

        Args:
            brain: Assembled Video Brain with available graph layers.

        Returns:
            ContentRoutingResult with classification, profile, and
            explainability metadata.
        """
        start_time = time.monotonic()

        # Step 1: Collect signal contributions from all analyzers
        contributions = analyze_all(brain)

        # Step 2: Classify content type from contributions
        classification = self._classify(brain, contributions)

        # Step 3: Build processing profile from classification
        profile = self._build_profile(classification, contributions)

        elapsed = time.monotonic() - start_time

        logger.info(
            "Routed video=%s type=%s confidence=%.3f elapsed=%.4fs strategy=%s",
            brain.video_id,
            classification.primary_type.value,
            classification.overall_confidence,
            elapsed,
            profile.topic_detection_strategy.value,
        )

        return ContentRoutingResult(
            video_id=brain.video_id,
            classification=classification,
            processing_profile=profile,
            elapsed_seconds=elapsed,
        )

    def _classify(
        self,
        brain: VideoBrain,
        contributions: list[SignalContribution],
    ) -> ContentClassification:
        """
        Classify content type from signal contributions.

        Aggregates weighted evidence from all signals and produces
        a multi-label classification with per-type confidence.
        """
        if not contributions:
            return ContentClassification(
                primary_type=ContentType.UNKNOWN,
                overall_confidence=0.0,
                reasoning="No signals available for classification",
                signal_contributions=[],
            )

        # Aggregate scores per content type from metadata + transcript keywords
        type_scores: dict[str, float] = {}
        type_evidence: dict[str, list[str]] = {}

        for contrib in contributions:
            # Extract type mentions from evidence strings using word-boundary matching
            for type_name in ContentType.__members__.values():
                tname = type_name.value if hasattr(type_name, 'value') else type_name
                if isinstance(tname, str) and re.search(
                    rf"\b{re.escape(tname)}\b",
                    contrib.evidence.lower(),
                ):
                    score = contrib.weight * contrib.confidence
                    type_scores[tname] = type_scores.get(tname, 0.0) + score
                    type_evidence.setdefault(tname, []).append(contrib.evidence)

        # If we have metadata and transcript signals, also use duration-based heuristics
        if brain.metadata and brain.metadata.duration_seconds is not None:
            duration = brain.metadata.duration_seconds
            # Long-form content with conversational signals
            if duration > 1800:  # > 30 min
                if "podcast" in type_scores:
                    type_scores["podcast"] = type_scores.get("podcast", 0.0) + 0.15
            # Short-form content
            if duration < 300:  # < 5 min
                if "news" in type_scores:
                    type_scores["news"] = type_scores.get("news", 0.0) + 0.10
                if "reaction" in type_scores:
                    type_scores["reaction"] = type_scores.get("reaction", 0.0) + 0.10
                if "music" in type_scores:
                    type_scores["music"] = type_scores.get("music", 0.0) + 0.10

        # If no types scored, return UNKNOWN
        if not type_scores:
            reasoning = "No content type signatures matched available signals"
            # Try to infer from high-level metadata
            if brain.metadata:
                title = (brain.metadata.title or "").lower()
                desc = (brain.metadata.description or "").lower()
                combined = f"{title} {desc}"
                # Fallback: check for very basic patterns
                if any(w in combined for w in ["tutorial", "how to", "guide"]):
                    type_scores["tutorial"] = 0.4
                    reasoning = "Weak tutorial signal from metadata"
                elif any(w in combined for w in ["review", "reviewed", "unboxing"]):
                    type_scores["commentary"] = 0.4
                    reasoning = "Weak commentary/review signal from metadata"

            if not type_scores:
                return ContentClassification(
                    primary_type=ContentType.UNKNOWN,
                    overall_confidence=self._config.unknown_confidence_threshold,
                    reasoning=reasoning,
                    signal_contributions=contributions,
                )

        # Sort types by score and determine primary/secondary
        sorted_types = sorted(type_scores.items(), key=lambda x: x[1], reverse=True)
        primary_name, primary_score = sorted_types[0]

        # ``primary_score`` is the sum of weighted keyword-evidence matches,
        # not a probability. The resulting confidence is deliberately left
        # uncalibrated until a labelled calibration set exists.
        # ``RouterConfig.min_confidence_for_primary`` is therefore not applied
        # here: enforcing it against an uncalibrated score would silently turn
        # valid classifications into UNKNOWN.
        primary_confidence = min(1.0, primary_score)

        # Determine secondary types (above threshold but not primary)
        secondary_types: list[ContentType] = []
        secondary_scores: dict[str, float] = {}
        for type_name, score in sorted_types[1:]:
            if score >= self._config.min_confidence_for_secondary:
                try:
                    secondary_types.append(ContentType(type_name))
                except ValueError:
                    continue
                secondary_scores[type_name] = min(1.0, score)

        # Build confidence per type map
        confidence_per_type: dict[str, float] = {
            ContentType.UNKNOWN.value: self._config.unknown_confidence_threshold,
        }
        for type_name, score in sorted_types:
            try:
                ct = ContentType(type_name)
                confidence_per_type[ct.value] = min(1.0, score)
            except ValueError:
                pass

        # Overall confidence is the primary score, adjusted for signal quality
        signal_quality = min(1.0, len(contributions) / 10) if contributions else 0.0
        overall_confidence = primary_confidence * (0.5 + 0.5 * signal_quality)

        # Build reasoning trace
        reasoning_parts: list[str] = []
        for contrib in contributions:
            if contrib.evidence:
                reasoning_parts.append(f"[{contrib.signal.value}] {contrib.evidence}")
        reasoning = "; ".join(reasoning_parts) if reasoning_parts else "Classification based on available signals"

        try:
            primary_type = ContentType(primary_name)
        except ValueError:
            primary_type = ContentType.UNKNOWN

        return ContentClassification(
            primary_type=primary_type,
            secondary_types=secondary_types[:3],  # Max 3 secondary types
            confidence_per_type=confidence_per_type,
            overall_confidence=overall_confidence,
            reasoning=reasoning,
            signal_contributions=contributions,
        )

    def _build_profile(
        self,
        classification: ContentClassification,
        contributions: list[SignalContribution],
    ) -> ContentProcessingProfile:
        """
        Build a ContentProcessingProfile from the classification results.

        Maps content types to processing strategies. Each type has a
        characteristic profile that downstream modules use to configure
        their behaviour.
        """
        primary = classification.primary_type
        secondary_names = [t.value for t in classification.secondary_types]
        is_conversational = primary in (
            ContentType.PODCAST, ContentType.INTERVIEW,
            ContentType.COMMENTARY, ContentType.REACTION,
        )
        is_visual = primary in (
            ContentType.GAMING, ContentType.CODING,
            ContentType.SPORTS, ContentType.MOVIE_BREAKDOWN,
        )
        is_educational = primary in (
            ContentType.LECTURE, ContentType.TUTORIAL,
            ContentType.EDUCATIONAL, ContentType.EXPLAINER,
            ContentType.PRESENTATION,
        )
        is_narrative = primary in (
            ContentType.DOCUMENTARY, ContentType.NEWS,
            ContentType.VLOG, ContentType.ENTERTAINMENT,
        )

        # Base profile with type-appropriate defaults
        profile = ContentProcessingProfile(
            schema_version=1,
        )

        # ── Conversation weight ──
        if is_conversational:
            profile.conversation_weight = 0.85
        elif is_educational:
            profile.conversation_weight = 0.50
        elif is_visual:
            profile.conversation_weight = 0.20
        elif is_narrative:
            profile.conversation_weight = 0.60
        else:
            profile.conversation_weight = 0.50

        # ── Visual weight ──
        if is_visual:
            profile.visual_weight = 0.90
        elif primary == ContentType.PRESENTATION:
            profile.visual_weight = 0.60
        elif primary == ContentType.DOCUMENTARY:
            profile.visual_weight = 0.70
        elif is_conversational:
            profile.visual_weight = 0.20
        else:
            profile.visual_weight = 0.50

        # ── Transcript weight ──
        if is_conversational or is_educational:
            profile.transcript_weight = 0.85
        elif is_visual:
            profile.transcript_weight = 0.40
        else:
            profile.transcript_weight = 0.70

        # ── OCR weight ──
        if primary == ContentType.CODING:
            profile.ocr_weight = 0.80
        elif primary == ContentType.PRESENTATION:
            profile.ocr_weight = 0.50
        elif primary == ContentType.TUTORIAL:
            profile.ocr_weight = 0.40
        elif primary == ContentType.GAMING:
            profile.ocr_weight = 0.30
        else:
            profile.ocr_weight = 0.10

        # ── Scene weight ──
        if is_visual:
            profile.scene_weight = 0.80
        elif primary == ContentType.DOCUMENTARY:
            profile.scene_weight = 0.75
        elif is_narrative:
            profile.scene_weight = 0.60
        elif is_conversational:
            profile.scene_weight = 0.25
        else:
            profile.scene_weight = 0.50

        # ── Emotion weight ──
        if primary in (ContentType.REACTION, ContentType.COMMENTARY):
            profile.emotion_weight = 0.75
        elif primary == ContentType.SPORTS:
            profile.emotion_weight = 0.70
        elif is_conversational:
            profile.emotion_weight = 0.50
        elif primary == ContentType.MOVIE_BREAKDOWN:
            profile.emotion_weight = 0.65
        elif is_educational:
            profile.emotion_weight = 0.20
        else:
            profile.emotion_weight = 0.30

        # ── Speaker tracking priority ──
        if is_conversational:
            profile.speaker_tracking_priority = ProcessingPriority.HIGH
        elif primary == ContentType.LECTURE:
            profile.speaker_tracking_priority = ProcessingPriority.MEDIUM
        elif primary == ContentType.DOCUMENTARY:
            profile.speaker_tracking_priority = ProcessingPriority.MEDIUM
        elif is_visual:
            profile.speaker_tracking_priority = ProcessingPriority.LOW
        else:
            profile.speaker_tracking_priority = ProcessingPriority.MEDIUM

        # ── Scene detection priority ──
        if is_visual or primary in (ContentType.DOCUMENTARY, ContentType.MOVIE_BREAKDOWN):
            profile.scene_detection_priority = ProcessingPriority.HIGH
        elif is_narrative:
            profile.scene_detection_priority = ProcessingPriority.MEDIUM
        elif is_conversational:
            profile.scene_detection_priority = ProcessingPriority.LOW
        else:
            profile.scene_detection_priority = ProcessingPriority.MEDIUM

        # ── Topic detection strategy ──
        if is_conversational:
            profile.topic_detection_strategy = TopicDetectionStrategy.CONVERSATION
        elif primary == ContentType.LECTURE:
            profile.topic_detection_strategy = TopicDetectionStrategy.LECTURE
        elif primary in (ContentType.TUTORIAL, ContentType.EXPLAINER):
            profile.topic_detection_strategy = TopicDetectionStrategy.TUTORIAL
        elif is_narrative:
            profile.topic_detection_strategy = TopicDetectionStrategy.NARRATIVE
        else:
            profile.topic_detection_strategy = TopicDetectionStrategy.DEFAULT

        # ── Story detection strategy ──
        if is_narrative:
            profile.story_detection_strategy = "narrative_arc"
        elif primary == ContentType.LECTURE:
            profile.story_detection_strategy = "chapter_based"
        elif is_conversational:
            profile.story_detection_strategy = "segment_based"
        else:
            profile.story_detection_strategy = "default"

        # ── Narrative style ──
        if is_conversational:
            profile.expected_narrative_style = NarrativeStyle.CONVERSATIONAL
        elif primary == ContentType.LECTURE:
            profile.expected_narrative_style = NarrativeStyle.LECTURE
        elif primary == ContentType.TUTORIAL:
            profile.expected_narrative_style = NarrativeStyle.TUTORIAL
        elif primary == ContentType.DOCUMENTARY:
            profile.expected_narrative_style = NarrativeStyle.DOCUMENTARY
        elif primary == ContentType.NEWS:
            profile.expected_narrative_style = NarrativeStyle.NARRATIVE
        elif primary == ContentType.LIVESTREAM:
            profile.expected_narrative_style = NarrativeStyle.LIVESTREAM
        elif is_visual:
            profile.expected_narrative_style = NarrativeStyle.FAST_PACED
        else:
            profile.expected_narrative_style = NarrativeStyle.UNKNOWN

        # ── Clip style ──
        if is_conversational:
            profile.expected_clip_style = "conversation_highlights"
        elif is_visual:
            profile.expected_clip_style = "action_highlights"
        elif is_educational:
            profile.expected_clip_style = "key_points"
        elif is_narrative:
            profile.expected_clip_style = "story_moments"
        elif primary == ContentType.MUSIC:
            profile.expected_clip_style = "music_performances"
        else:
            profile.expected_clip_style = "default"

        # ── Hook characteristics ──
        hooks: list[str] = []
        if is_conversational:
            hooks.extend(["question", "controversial_statement", "emotional_moment"])
        if is_visual:
            hooks.extend(["action_moment", "stunning_visual", "unexpected_event"])
        if is_educational:
            hooks.extend(["surprising_fact", "key_insight", "problem_statement"])
        if is_narrative:
            hooks.extend(["cliffhanger", "emotional_peak", "revelation"])
        if primary == ContentType.SPORTS:
            hooks.extend(["goal_scored", "record_broken", "final_play"])
        if primary == ContentType.MUSIC:
            hooks.extend(["chorus", "drop", "solo"])
        profile.expected_hook_characteristics = hooks or ["unknown"]

        # ── Ending characteristics ──
        endings: list[str] = []
        if is_conversational:
            endings.extend(["call_to_action", "summary", "next_episode_tease"])
        if is_educational:
            endings.extend(["summary", "key_takeaway", "homework_or_practice"])
        if is_narrative:
            endings.extend(["resolution", "cliffhanger", "reflection"])
        if is_visual:
            endings.extend(["final_score", "result_screen", "outro"])
        profile.expected_ending_characteristics = endings or ["unknown"]

        # ── Highlight behaviour ──
        if is_conversational:
            profile.expected_highlight_behaviour = "conversation_peaks"
        elif is_visual:
            profile.expected_highlight_behaviour = "action_peaks"
        elif is_educational:
            profile.expected_highlight_behaviour = "information_dense"
        elif is_narrative:
            profile.expected_highlight_behaviour = "story_peaks"
        elif primary == ContentType.SPORTS:
            profile.expected_highlight_behaviour = "key_plays"
        else:
            profile.expected_highlight_behaviour = "balanced"

        return profile
