"""
services/candidate_ranking/policies.py

Ranking policies for content-type-aware candidate ranking.

Each policy encodes what "good" means for a category of content types
by assigning weights to evaluation dimensions. Policies are selected
based on the video's content type classification.

Design:
  - Policies are standalone functions that return RankingPolicy objects.
  - Policies are registered in POLICY_REGISTRY for lookup by content type.
  - Each weight includes a rationale explaining why the dimension matters.
  - New policies can be added by creating a new policy function and
    registering it — no engine changes needed.
  - Future ML ranking models should produce the same RankingPolicy contract
    with learned weights and rationales.
  - DEFAULT policy provides sensible fallback when content type is unknown.
"""

from __future__ import annotations

from typing import Optional

from .models import DimensionWeight, RankingPolicy


# ── Dimension name constants ─────────────────────────────────────────────

NARRATIVE_IMPORTANCE = "narrative_importance"
STORY_COHERENCE = "story_coherence"
TOPIC_RELEVANCE = "topic_relevance"
SPEAKER_ENGAGEMENT = "speaker_engagement"
EMOTIONAL_DEPTH = "emotional_depth"
EMOTIONAL_ARC = "emotional_arc"
VISUAL_INTEREST = "visual_interest"
CONTENT_DENSITY = "content_density"
BOUNDARY_QUALITY = "boundary_quality"
SELF_CONTAINMENT = "self_containment"

ALL_DIMENSIONS = [
    NARRATIVE_IMPORTANCE, STORY_COHERENCE, TOPIC_RELEVANCE,
    SPEAKER_ENGAGEMENT, EMOTIONAL_DEPTH, EMOTIONAL_ARC,
    VISUAL_INTEREST, CONTENT_DENSITY, BOUNDARY_QUALITY,
    SELF_CONTAINMENT,
]


def _w(dim: str, weight: float, rationale: str) -> tuple[str, DimensionWeight]:
    return (dim, DimensionWeight(weight=weight, rationale=rationale))


# ═════════════════════════════════════════════════════════════════════
# Default / Unknown Policy
# ═════════════════════════════════════════════════════════════════════

def default_policy() -> RankingPolicy:
    """Balanced policy for unknown or mixed content types.

    All dimensions weighted equally — no specialisation.
    Safe fallback when content type cannot be determined.
    """
    equal_weight = 1.0 / len(ALL_DIMENSIONS)
    return RankingPolicy(
        policy_name="default",
        description="Balanced policy for unknown or mixed content types",
        content_type_hints=["unknown", "mixed"],
        dimension_weights=dict(
            _w(d, equal_weight, "Balanced contribution for unknown content type")
            for d in ALL_DIMENSIONS
        ),
    )


# ═════════════════════════════════════════════════════════════════════
# Podcast Policy
# ═════════════════════════════════════════════════════════════════════

def podcast_policy() -> RankingPolicy:
    """Policy for podcast content.

    Podcasts thrive on conversation dynamics, emotional moments,
    and narrative structure. Visual interest matters less.
    """
    return RankingPolicy(
        policy_name="podcast",
        description="Prioritises speaker dynamics, emotional moments, and narrative structure",
        content_type_hints=["podcast", "commentary", "reaction"],
        dimension_weights=dict([
            _w(NARRATIVE_IMPORTANCE, 1.0, "Podcasts have narrative arcs — hooks, climaxes, resolutions drive engagement"),
            _w(STORY_COHERENCE, 0.7, "Coherent story beats make podcast clips self-contained"),
            _w(TOPIC_RELEVANCE, 0.6, "Focused topic segments produce cleaner podcast clips"),
            _w(SPEAKER_ENGAGEMENT, 1.0, "Speaker dynamics are the core of podcast content"),
            _w(EMOTIONAL_DEPTH, 0.9, "Emotional intensity drives podcast clip shareability"),
            _w(EMOTIONAL_ARC, 0.8, "Emotional progression keeps podcast clips compelling"),
            _w(VISUAL_INTEREST, 0.2, "Podcasts are audio-first — visual variety is secondary"),
            _w(CONTENT_DENSITY, 0.5, "Information density matters for substantive podcast clips"),
            _w(BOUNDARY_QUALITY, 0.7, "Clean boundaries produce professional podcast clips"),
            _w(SELF_CONTAINMENT, 0.8, "Podcast clips must stand alone without full-episode context"),
        ]),
    )


# ═════════════════════════════════════════════════════════════════════
# Interview Policy
# ═════════════════════════════════════════════════════════════════════

def interview_policy() -> RankingPolicy:
    """Policy for interview content.

    Interviews are driven by speaker exchange, narrative reveals,
    and conversational dynamics. Visuals are secondary to content.
    """
    return RankingPolicy(
        policy_name="interview",
        description="Prioritises speaker exchange, narrative reveals, and conversational flow",
        content_type_hints=["interview"],
        dimension_weights=dict([
            _w(NARRATIVE_IMPORTANCE, 0.9, "Interview key moments are narrative turning points"),
            _w(STORY_COHERENCE, 0.6, "Story alignment helps interview clips make sense"),
            _w(TOPIC_RELEVANCE, 0.7, "Topic-focused interview segments are more valuable"),
            _w(SPEAKER_ENGAGEMENT, 1.0, "Guest responses and host-guest exchange drive interview value"),
            _w(EMOTIONAL_DEPTH, 0.8, "Emotional moments (laughter, tension) define interview highlights"),
            _w(EMOTIONAL_ARC, 0.7, "Emotional progression within an interview segment adds depth"),
            _w(VISUAL_INTEREST, 0.3, "Interview visuals are typically static — less important"),
            _w(CONTENT_DENSITY, 0.6, "Substantive interview responses have high information density"),
            _w(BOUNDARY_QUALITY, 0.7, "Clean in/out points are important for interview clips"),
            _w(SELF_CONTAINMENT, 0.9, "Interview clips must work without preceding context"),
        ]),
    )


# ═════════════════════════════════════════════════════════════════════
# Tutorial / Educational Policy
# ═════════════════════════════════════════════════════════════════════

def tutorial_policy() -> RankingPolicy:
    """Policy for tutorial and educational content.

    Tutorials prioritise clear explanations, topic focus, visual
    demonstrations, and self-contained segments.
    """
    return RankingPolicy(
        policy_name="tutorial",
        description="Prioritises topic clarity, visual demonstrations, and self-contained explanations",
        content_type_hints=["tutorial", "educational", "explainer", "lecture"],
        dimension_weights=dict([
            _w(NARRATIVE_IMPORTANCE, 0.6, "Tutorial structure matters but is less narrative-driven"),
            _w(STORY_COHERENCE, 0.7, "Coherent story beats help tutorial segments flow"),
            _w(TOPIC_RELEVANCE, 1.0, "Topic focus is critical for tutorial clip value"),
            _w(SPEAKER_ENGAGEMENT, 0.5, "Speaker clarity matters more than speaker dynamics"),
            _w(EMOTIONAL_DEPTH, 0.4, "Emotion is secondary to information in tutorials"),
            _w(EMOTIONAL_ARC, 0.3, "Emotional progression is less relevant for tutorials"),
            _w(VISUAL_INTEREST, 0.9, "Visual demonstrations (code, products, slides) are core to tutorials"),
            _w(CONTENT_DENSITY, 1.0, "Information density is the primary value of tutorial clips"),
            _w(BOUNDARY_QUALITY, 0.8, "Clean boundaries are essential for step-by-step tutorial clips"),
            _w(SELF_CONTAINMENT, 0.9, "Tutorial clips must be self-contained to teach effectively"),
        ]),
    )


# ═════════════════════════════════════════════════════════════════════
# Gaming Policy
# ═════════════════════════════════════════════════════════════════════

def gaming_policy() -> RankingPolicy:
    """Policy for gaming content.

    Gaming prioritises visual excitement, emotional peaks, and
    self-contained highlight moments. Narrative context is less
    critical than the moment itself.
    """
    return RankingPolicy(
        policy_name="gaming",
        description="Prioritises visual excitement, emotional peaks, and self-contained highlights",
        content_type_hints=["gaming", "livestream"],
        dimension_weights=dict([
            _w(NARRATIVE_IMPORTANCE, 0.5, "Gaming highlights can work without full narrative context"),
            _w(STORY_COHERENCE, 0.3, "Story coherence is less important for gaming clips"),
            _w(TOPIC_RELEVANCE, 0.5, "Topic focus helps but gaming clips are moment-driven"),
            _w(SPEAKER_ENGAGEMENT, 0.7, "Reaction and commentary enhance gaming moments"),
            _w(EMOTIONAL_DEPTH, 0.9, "Emotional intensity drives gaming clip engagement"),
            _w(EMOTIONAL_ARC, 1.0, "Emotional progression (tension→release) is the core of gaming highlights"),
            _w(VISUAL_INTEREST, 1.0, "Visual variety and action are primary gaming clip drivers"),
            _w(CONTENT_DENSITY, 0.3, "Gaming clips are experience-driven, not information-driven"),
            _w(BOUNDARY_QUALITY, 0.6, "Clean boundaries help but gaming clips can start/end abruptly"),
            _w(SELF_CONTAINMENT, 0.8, "Gaming highlights must work as standalone moments"),
        ]),
    )


# ═════════════════════════════════════════════════════════════════════
# Presentation / Lecture Policy
# ═════════════════════════════════════════════════════════════════════

def presentation_policy() -> RankingPolicy:
    """Policy for presentation and conference content.

    Presentations prioritise slide/content changes, speaker authority,
    and information-dense moments.
    """
    return RankingPolicy(
        policy_name="presentation",
        description="Prioritises slide transitions, speaker authority, and information density",
        content_type_hints=["presentation", "lecture"],
        dimension_weights=dict([
            _w(NARRATIVE_IMPORTANCE, 0.7, "Presentations have narrative structure — key moments matter"),
            _w(STORY_COHERENCE, 0.6, "Coherent presentation segments are more digestible"),
            _w(TOPIC_RELEVANCE, 1.0, "Topic focus is critical for presentation clips"),
            _w(SPEAKER_ENGAGEMENT, 0.6, "Speaker presence matters but content is primary"),
            _w(EMOTIONAL_DEPTH, 0.4, "Emotion is secondary to information in presentations"),
            _w(EMOTIONAL_ARC, 0.3, "Emotional progression is less relevant"),
            _w(VISUAL_INTEREST, 0.8, "Slide changes and visual transitions define presentation segments"),
            _w(CONTENT_DENSITY, 1.0, "Information density is the primary value of presentation clips"),
            _w(BOUNDARY_QUALITY, 0.9, "Clean boundaries at slide transitions produce professional clips"),
            _w(SELF_CONTAINMENT, 0.7, "Presentation clips need moderate context"),
        ]),
    )


# ═════════════════════════════════════════════════════════════════════
# Documentary Policy
# ═════════════════════════════════════════════════════════════════════

def documentary_policy() -> RankingPolicy:
    """Policy for documentary and narrative content.

    Documentaries prioritise narrative importance, emotional depth,
    visual interest, and story coherence.
    """
    return RankingPolicy(
        policy_name="documentary",
        description="Prioritises narrative importance, emotional depth, and visual storytelling",
        content_type_hints=["documentary", "movie_breakdown", "entertainment"],
        dimension_weights=dict([
            _w(NARRATIVE_IMPORTANCE, 1.0, "Narrative climax and revelation moments define documentary value"),
            _w(STORY_COHERENCE, 0.9, "Story coherence is essential for documentary segments"),
            _w(TOPIC_RELEVANCE, 0.6, "Topic focus helps but narrative arc is primary"),
            _w(SPEAKER_ENGAGEMENT, 0.6, "Interview moments and narration drive documentary clips"),
            _w(EMOTIONAL_DEPTH, 1.0, "Emotional intensity is core to documentary impact"),
            _w(EMOTIONAL_ARC, 0.9, "Emotional progression creates compelling documentary segments"),
            _w(VISUAL_INTEREST, 0.8, "Visual variety and cinematography enhance documentary clips"),
            _w(CONTENT_DENSITY, 0.5, "Information density varies — pacing matters more"),
            _w(BOUNDARY_QUALITY, 0.7, "Clean boundaries at narrative transitions produce professional clips"),
            _w(SELF_CONTAINMENT, 0.6, "Documentary clips often need surrounding context"),
        ]),
    )


# ═════════════════════════════════════════════════════════════════════
# Vlog Policy
# ═════════════════════════════════════════════════════════════════════

def vlog_policy() -> RankingPolicy:
    """Policy for vlog and personal content.

    Vlogs prioritise speaker engagement, emotional authenticity,
    and self-contained moments. Narrative structure is organic.
    """
    return RankingPolicy(
        policy_name="vlog",
        description="Prioritises speaker authenticity, emotional moments, and self-contained stories",
        content_type_hints=["vlog"],
        dimension_weights=dict([
            _w(NARRATIVE_IMPORTANCE, 0.7, "Vlog moments benefit from narrative context"),
            _w(STORY_COHERENCE, 0.5, "Vlog story structure is loose — less critical"),
            _w(TOPIC_RELEVANCE, 0.5, "Topic focus helps but vlogs are personality-driven"),
            _w(SPEAKER_ENGAGEMENT, 1.0, "Speaker personality and engagement drive vlog value"),
            _w(EMOTIONAL_DEPTH, 0.9, "Emotional authenticity is core to vlog connection"),
            _w(EMOTIONAL_ARC, 0.7, "Emotional progression adds depth to vlog moments"),
            _w(VISUAL_INTEREST, 0.5, "Visual variety helps but personality is primary"),
            _w(CONTENT_DENSITY, 0.4, "Vlogs are experience-driven, not information-driven"),
            _w(BOUNDARY_QUALITY, 0.6, "Boundary quality matters less for casual vlog clips"),
            _w(SELF_CONTAINMENT, 0.8, "Vlog clips should work as standalone moments"),
        ]),
    )


# ═════════════════════════════════════════════════════════════════════
# Coding / Technical Policy
# ═════════════════════════════════════════════════════════════════════

def coding_policy() -> RankingPolicy:
    """Policy for coding and technical content.

    Coding content prioritises visual code demonstrations, information
    density, topic relevance, and clean boundaries.
    """
    return RankingPolicy(
        policy_name="coding",
        description="Prioritises code demonstrations, information density, and visual clarity",
        content_type_hints=["coding"],
        dimension_weights=dict([
            _w(NARRATIVE_IMPORTANCE, 0.4, "Coding clips are solution-driven, not narrative-driven"),
            _w(STORY_COHERENCE, 0.5, "Story coherence helps code walkthrough flow"),
            _w(TOPIC_RELEVANCE, 0.9, "Topic focus is essential for coding clip value"),
            _w(SPEAKER_ENGAGEMENT, 0.5, "Speaker explanation matters but code is primary"),
            _w(EMOTIONAL_DEPTH, 0.2, "Emotion is largely irrelevant for coding clips"),
            _w(EMOTIONAL_ARC, 0.2, "Emotional progression is not relevant for coding"),
            _w(VISUAL_INTEREST, 1.0, "Code editor visuals and screen recording are core"),
            _w(CONTENT_DENSITY, 1.0, "Information density is the primary value of coding clips"),
            _w(BOUNDARY_QUALITY, 0.8, "Clean boundaries at logical code sections produce better clips"),
            _w(SELF_CONTAINMENT, 0.7, "Coding clips need moderate surrounding context"),
        ]),
    )


# ═════════════════════════════════════════════════════════════════════
# Policy Registry
# ═════════════════════════════════════════════════════════════════════

def _build_policy_registry() -> dict[str, RankingPolicy]:
    """Build the policy registry keyed by content type."""
    policies: list[RankingPolicy] = [
        default_policy(),
        podcast_policy(),
        interview_policy(),
        tutorial_policy(),
        gaming_policy(),
        presentation_policy(),
        documentary_policy(),
        vlog_policy(),
        coding_policy(),
    ]
    registry: dict[str, RankingPolicy] = {}
    for policy in policies:
        for hint in policy.content_type_hints:
            if hint not in registry:
                registry[hint] = policy
    return registry


POLICY_REGISTRY: dict[str, RankingPolicy] = _build_policy_registry()


def select_policy(content_type: Optional[str]) -> RankingPolicy:
    """Select the appropriate ranking policy based on content type.

    Falls back to default policy when:
      - content_type is None
      - content_type is not in the registry
      - content_type is "unknown"
    """
    if content_type and content_type in POLICY_REGISTRY:
        return POLICY_REGISTRY[content_type]
    return POLICY_REGISTRY.get("unknown", default_policy())


def list_available_policies() -> list[dict[str, object]]:
    """List all registered policies for inspection and debugging."""
    seen: set[str] = set()
    result: list[dict[str, object]] = []
    for policy in POLICY_REGISTRY.values():
        if policy.policy_name not in seen:
            seen.add(policy.policy_name)
            result.append({
                "name": policy.policy_name,
                "description": policy.description,
                "content_types": list(policy.content_type_hints),
                "dimensions": list(policy.dimension_weights.keys()),
            })
    return result
