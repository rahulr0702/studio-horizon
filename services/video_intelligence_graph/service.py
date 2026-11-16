"""
services/video_intelligence_graph/service.py

High-level service for reading and writing the Video Intelligence Graph.

Wraps the Repository with typed Pydantic model serialization/deserialization
so caller modules work with domain objects, not raw JSON strings.

Usage:
    service = VideoIntelligenceGraphService(repo=repository)
    metadata = GraphMetadata(video_id="abc123", ...)
    service.save_metadata("abc123", metadata)
    loaded = service.load_metadata("abc123")
"""

from __future__ import annotations

import json
from typing import Optional

from infrastructure.database.repository import Repository
from infrastructure.database.repository import default_repository as _default_repo

from services.boundary_refinement.models import BoundaryRefinementLayer
from services.candidate_evaluation.models import CandidateEvaluationLayer
from services.video_intelligence_graph.decision_trace import DecisionTraceLayer
from services.candidate_generation.models import CandidateGenerationLayer
from services.candidate_ranking.models import CandidateRankingLayer
from services.content_type_router.models import ContentRoutingResult
from services.emotion_intelligence.models import EmotionLayer
from services.portfolio_selection.models import PortfolioSelectionLayer
from services.rendering_engine.models import RenderingLayer
from services.scene_intelligence.models import SceneLayer
from services.segment_intelligence.models import SegmentLayer
from services.story_intelligence.models import StoryLayer
from services.topic_intelligence.models import TopicLayer
from services.speaker_intelligence.models import SpeakerLayer

from .models import (
    CandidateLayer,
    FeatureLayer,
    GraphMetadata,
    OutputLayer,
    StructureLayer,
    TranscriptLayer,
    VideoBrain,
)
from .versioning import GraphLayerType, default_schema_registry


class VideoIntelligenceGraphService:
    """
    Typed read/write access to the Video Intelligence Graph layers.

    Each ``save_*`` method serializes the Pydantic model to JSON and
    delegates to the repository. Each ``load_*`` method deserializes
    the stored JSON back to the typed model.

    Design:
      - One ``save_*`` / ``load_*`` pair per layer type.
      - Schema version is read from the model and written to both the
        layer record and the JSON payload.
      - Consumers catch ``DoesNotExistError`` or check existence via
        ``layer_exists()`` before loading.
    """

    def __init__(self, repo: Repository | None = None) -> None:
        self._repo = repo or _default_repo
        self._registry = default_schema_registry

    # ── Existence check ───────────────────────────────────────────────

    def layer_exists(self, video_id: str, layer_type: GraphLayerType) -> bool:
        return self._repo.graph_layer_exists(video_id, layer_type.value)

    def all_layers_exist(self, video_id: str) -> dict[GraphLayerType, bool]:
        return {
            lt: self._repo.graph_layer_exists(video_id, lt.value)
            for lt in GraphLayerType
        }

    # ── Metadata ──────────────────────────────────────────────────────

    def save_metadata(self, video_id: str, metadata: GraphMetadata) -> None:
        raw = metadata.model_dump(mode="json")
        self._repo.save_graph_layer(
            video_id=video_id,
            layer_name=GraphLayerType.METADATA.value,
            data=json.dumps(raw),
            schema_version=metadata.schema_version,
            producer="MediaFingerprinter",
            consumer="analytics, UI",
            population_stage="job_creation",
        )

    def load_metadata(self, video_id: str) -> Optional[GraphMetadata]:
        record = self._repo.get_graph_layer(video_id, GraphLayerType.METADATA.value)
        if record is None:
            return None
        raw = json.loads(record.data)
        return GraphMetadata.model_validate(raw)

    # ── Transcript ────────────────────────────────────────────────────

    def save_transcript(self, video_id: str, transcript: TranscriptLayer) -> None:
        raw = transcript.model_dump(mode="json")
        self._repo.save_graph_layer(
            video_id=video_id,
            layer_name=GraphLayerType.TRANSCRIPT.value,
            data=json.dumps(raw),
            schema_version=transcript.schema_version,
            producer="SubtitleEngine",
            consumer="FeatureLayer, StructureLayer, CandidateLayer",
            population_stage="transcribing",
        )

    def load_transcript(self, video_id: str) -> Optional[TranscriptLayer]:
        record = self._repo.get_graph_layer(video_id, GraphLayerType.TRANSCRIPT.value)
        if record is None:
            return None
        raw = json.loads(record.data)
        return TranscriptLayer.model_validate(raw)

    # ── Features ──────────────────────────────────────────────────────

    def save_features(self, video_id: str, features: FeatureLayer) -> None:
        raw = features.model_dump(mode="json")
        self._repo.save_graph_layer(
            video_id=video_id,
            layer_name=GraphLayerType.FEATURES.value,
            data=json.dumps(raw),
            schema_version=features.schema_version,
            producer="AudioAnalyzer, VisualAnalyzer",
            consumer="StructureLayer, CandidateLayer",
            population_stage="feature_extraction",
        )

    def load_features(self, video_id: str) -> Optional[FeatureLayer]:
        record = self._repo.get_graph_layer(video_id, GraphLayerType.FEATURES.value)
        if record is None:
            return None
        raw = json.loads(record.data)
        return FeatureLayer.model_validate(raw)

    # ── Structure ─────────────────────────────────────────────────────

    def save_structure(self, video_id: str, structure: StructureLayer) -> None:
        raw = structure.model_dump(mode="json")
        self._repo.save_graph_layer(
            video_id=video_id,
            layer_name=GraphLayerType.STRUCTURE.value,
            data=json.dumps(raw),
            schema_version=structure.schema_version,
            producer="SceneAnalyzer",
            consumer="CandidateLayer, OutputLayer",
            population_stage="scene_detection",
        )

    def load_structure(self, video_id: str) -> Optional[StructureLayer]:
        record = self._repo.get_graph_layer(video_id, GraphLayerType.STRUCTURE.value)
        if record is None:
            return None
        raw = json.loads(record.data)
        return StructureLayer.model_validate(raw)

    # ── Candidates ────────────────────────────────────────────────────

    def save_candidates(self, video_id: str, candidates: CandidateLayer) -> None:
        raw = candidates.model_dump(mode="json")
        self._repo.save_graph_layer(
            video_id=video_id,
            layer_name=GraphLayerType.CANDIDATES.value,
            data=json.dumps(raw),
            schema_version=candidates.schema_version,
            producer="ClipDetector",
            consumer="OutputLayer, compat (V1 rendering)",
            population_stage="clip_detection",
        )

    def load_candidates(self, video_id: str) -> Optional[CandidateLayer]:
        record = self._repo.get_graph_layer(video_id, GraphLayerType.CANDIDATES.value)
        if record is None:
            return None
        raw = json.loads(record.data)
        return CandidateLayer.model_validate(raw)

    # ── Output ────────────────────────────────────────────────────────

    def save_output(self, video_id: str, output: OutputLayer) -> None:
        raw = output.model_dump(mode="json")
        self._repo.save_graph_layer(
            video_id=video_id,
            layer_name=GraphLayerType.OUTPUT.value,
            data=json.dumps(raw),
            schema_version=output.schema_version,
            producer="RankingEngine",
            consumer="API, upload_automation, export",
            population_stage="ranking",
        )

    def load_output(self, video_id: str) -> Optional[OutputLayer]:
        record = self._repo.get_graph_layer(video_id, GraphLayerType.OUTPUT.value)
        if record is None:
            return None
        raw = json.loads(record.data)
        return OutputLayer.model_validate(raw)

    # ── Routing ──────────────────────────────────────────────────────

    def save_routing(self, video_id: str, routing: ContentRoutingResult) -> None:
        raw = routing.model_dump(mode="json")
        self._repo.save_graph_layer(
            video_id=video_id,
            layer_name=GraphLayerType.CONTENT_ROUTING.value,
            data=json.dumps(raw),
            schema_version=routing.schema_version,
            producer="ContentTypeRouter",
            consumer="all downstream intelligence modules",
            population_stage="content_routing",
        )

    def load_routing(self, video_id: str) -> Optional[ContentRoutingResult]:
        record = self._repo.get_graph_layer(video_id, GraphLayerType.CONTENT_ROUTING.value)
        if record is None:
            return None
        raw = json.loads(record.data)
        return ContentRoutingResult.model_validate(raw)

    # ── Segments ─────────────────────────────────────────────────────

    def save_segments(self, video_id: str, segments: SegmentLayer) -> None:
        raw = segments.model_dump(mode="json")
        self._repo.save_graph_layer(
            video_id=video_id,
            layer_name=GraphLayerType.SEGMENT.value,
            data=json.dumps(raw),
            schema_version=segments.schema_version,
            producer="SegmentIntelligenceEngine",
            consumer="TopicEngine, SpeakerEngine, SceneEngine, EmotionEngine, StoryEngine, CandidateGeneration, RankingEngine",
            population_stage="segmentation",
        )

    def load_segments(self, video_id: str) -> Optional[SegmentLayer]:
        record = self._repo.get_graph_layer(video_id, GraphLayerType.SEGMENT.value)
        if record is None:
            return None
        raw = json.loads(record.data)
        return SegmentLayer.model_validate(raw)

    # ── Topics ───────────────────────────────────────────────────────

    def save_topics(self, video_id: str, topics: TopicLayer) -> None:
        raw = topics.model_dump(mode="json")
        self._repo.save_graph_layer(
            video_id=video_id,
            layer_name=GraphLayerType.TOPIC.value,
            data=json.dumps(raw),
            schema_version=topics.schema_version,
            producer="TopicIntelligenceEngine",
            consumer="API, analytics, downstream content workflows",
            population_stage="topic_clustering",
        )

    def load_topics(self, video_id: str) -> Optional[TopicLayer]:
        record = self._repo.get_graph_layer(video_id, GraphLayerType.TOPIC.value)
        if record is None:
            return None
        raw = json.loads(record.data)
        return TopicLayer.model_validate(raw)

    # ── Speakers ─────────────────────────────────────────────────────

    def save_speakers(self, video_id: str, speakers: SpeakerLayer) -> None:
        raw = speakers.model_dump(mode="json")
        self._repo.save_graph_layer(
            video_id=video_id,
            layer_name=GraphLayerType.SPEAKER.value,
            data=json.dumps(raw),
            schema_version=speakers.schema_version,
            producer="SpeakerIntelligenceEngine",
            consumer="rendering engine, analytics, smart crop, subtitle styling",
            population_stage="speaker_profiling",
        )

    def load_speakers(self, video_id: str) -> Optional[SpeakerLayer]:
        record = self._repo.get_graph_layer(video_id, GraphLayerType.SPEAKER.value)
        if record is None:
            return None
        raw = json.loads(record.data)
        return SpeakerLayer.model_validate(raw)

    # ── Scenes ───────────────────────────────────────────────────────

    def save_scenes(self, video_id: str, scenes: SceneLayer) -> None:
        raw = scenes.model_dump(mode="json")
        self._repo.save_graph_layer(
            video_id=video_id,
            layer_name=GraphLayerType.SCENE.value,
            data=json.dumps(raw),
            schema_version=scenes.schema_version,
            producer="SceneIntelligenceEngine",
            consumer="rendering engine, thumbnail selection, clip generation, analytics",
            population_stage="scene_classification",
        )

    def load_scenes(self, video_id: str) -> Optional[SceneLayer]:
        record = self._repo.get_graph_layer(video_id, GraphLayerType.SCENE.value)
        if record is None:
            return None
        raw = json.loads(record.data)
        return SceneLayer.model_validate(raw)

    # ── Candidate Generation ─────────────────────────────────────

    def save_candidate_generation(self, video_id: str, cg: CandidateGenerationLayer) -> None:
        raw = cg.model_dump(mode="json")
        self._repo.save_graph_layer(
            video_id=video_id,
            layer_name=GraphLayerType.CANDIDATE_GENERATION.value,
            data=json.dumps(raw),
            schema_version=cg.schema_version,
            producer="CandidateGenerationEngine",
            consumer="Ranking Engine, API, analytics",
            population_stage="candidate_generation",
        )

    def load_candidate_generation(self, video_id: str) -> Optional[CandidateGenerationLayer]:
        record = self._repo.get_graph_layer(video_id, GraphLayerType.CANDIDATE_GENERATION.value)
        if record is None:
            return None
        raw = json.loads(record.data)
        return CandidateGenerationLayer.model_validate(raw)

    # ── Candidate Evaluation ───────────────────────────────────

    def save_candidate_evaluation(self, video_id: str, ce: CandidateEvaluationLayer) -> None:
        raw = ce.model_dump(mode="json")
        self._repo.save_graph_layer(
            video_id=video_id,
            layer_name=GraphLayerType.CANDIDATE_EVALUATION.value,
            data=json.dumps(raw),
            schema_version=ce.schema_version,
            producer="CandidateEvaluationEngine",
            consumer="Ranking Engine, API, analytics",
            population_stage="candidate_evaluation",
        )

    def load_candidate_evaluation(self, video_id: str) -> Optional[CandidateEvaluationLayer]:
        record = self._repo.get_graph_layer(video_id, GraphLayerType.CANDIDATE_EVALUATION.value)
        if record is None:
            return None
        raw = json.loads(record.data)
        return CandidateEvaluationLayer.model_validate(raw)

    # ── Candidate Ranking ──────────────────────────────────────

    def save_candidate_ranking(self, video_id: str, cr: CandidateRankingLayer) -> None:
        raw = cr.model_dump(mode="json")
        self._repo.save_graph_layer(
            video_id=video_id,
            layer_name=GraphLayerType.CANDIDATE_RANKING.value,
            data=json.dumps(raw),
            schema_version=cr.schema_version,
            producer="CandidateRankingEngine",
            consumer="Portfolio Selection, API, analytics",
            population_stage="candidate_ranking",
        )

    def load_candidate_ranking(self, video_id: str) -> Optional[CandidateRankingLayer]:
        record = self._repo.get_graph_layer(video_id, GraphLayerType.CANDIDATE_RANKING.value)
        if record is None:
            return None
        raw = json.loads(record.data)
        return CandidateRankingLayer.model_validate(raw)

    # ── Portfolio Selection ─────────────────────────────────────────
    #
    # These layers already exist in VideoBrain and the version registry;
    # these methods make them persistable through the same typed service
    # contract as the earlier decision layers.

    def save_portfolio_selection(
        self,
        video_id: str,
        portfolio: PortfolioSelectionLayer,
    ) -> None:
        raw = portfolio.model_dump(mode="json")
        self._repo.save_graph_layer(
            video_id=video_id,
            layer_name=GraphLayerType.PORTFOLIO_SELECTION.value,
            data=json.dumps(raw),
            schema_version=portfolio.schema_version,
            producer="PortfolioSelectionEngine",
            consumer=(
                "Boundary Refinement, Rendering Engine, API, analytics"
            ),
            population_stage="portfolio_selection",
        )

    def load_portfolio_selection(
        self,
        video_id: str,
    ) -> Optional[PortfolioSelectionLayer]:
        record = self._repo.get_graph_layer(
            video_id, GraphLayerType.PORTFOLIO_SELECTION.value
        )
        if record is None:
            return None
        raw = json.loads(record.data)
        return PortfolioSelectionLayer.model_validate(raw)

    # ── Boundary Refinement ─────────────────────────────────────────

    def save_boundary_refinement(
        self,
        video_id: str,
        refinement: BoundaryRefinementLayer,
    ) -> None:
        raw = refinement.model_dump(mode="json")
        self._repo.save_graph_layer(
            video_id=video_id,
            layer_name=GraphLayerType.BOUNDARY_REFINEMENT.value,
            data=json.dumps(raw),
            schema_version=refinement.schema_version,
            producer="BoundaryRefinementEngine",
            consumer="Rendering Engine, API, analytics",
            population_stage="boundary_refinement",
        )

    def load_boundary_refinement(
        self,
        video_id: str,
    ) -> Optional[BoundaryRefinementLayer]:
        record = self._repo.get_graph_layer(
            video_id, GraphLayerType.BOUNDARY_REFINEMENT.value
        )
        if record is None:
            return None
        raw = json.loads(record.data)
        return BoundaryRefinementLayer.model_validate(raw)

    # ── Rendering ───────────────────────────────────────────────────

    def save_rendering(
        self,
        video_id: str,
        rendering: RenderingLayer,
    ) -> None:
        raw = rendering.model_dump(mode="json")
        self._repo.save_graph_layer(
            video_id=video_id,
            layer_name=GraphLayerType.RENDERING.value,
            data=json.dumps(raw),
            schema_version=rendering.schema_version,
            producer="RenderingEngine",
            consumer="API, analytics, export pipeline",
            population_stage="rendering",
        )

    def load_rendering(
        self,
        video_id: str,
    ) -> Optional[RenderingLayer]:
        record = self._repo.get_graph_layer(
            video_id, GraphLayerType.RENDERING.value
        )
        if record is None:
            return None
        raw = json.loads(record.data)
        return RenderingLayer.model_validate(raw)

    # ── Decision Trace ───────────────────────────────────────────────

    def save_decision_trace(
        self,
        video_id: str,
        trace: DecisionTraceLayer,
    ) -> None:
        raw = trace.model_dump(mode="json")
        self._repo.save_graph_layer(
            video_id=video_id,
            layer_name=GraphLayerType.DECISION_TRACE.value,
            data=json.dumps(raw),
            schema_version=trace.schema_version,
            producer="DecisionTraceBuilder",
            consumer="API, analytics, audit tooling",
            population_stage="decision_trace",
        )

    def load_decision_trace(
        self,
        video_id: str,
    ) -> Optional[DecisionTraceLayer]:
        record = self._repo.get_graph_layer(
            video_id, GraphLayerType.DECISION_TRACE.value
        )
        if record is None:
            return None
        raw = json.loads(record.data)
        return DecisionTraceLayer.model_validate(raw)

    def get_layer_record(self, video_id: str, layer_type: GraphLayerType):
        """Return the raw persisted record for a layer, if it exists."""
        return self._repo.get_graph_layer(video_id, layer_type.value)

    def clear_production_decision_layers(self, video_id: str) -> int:
        """Remove stale V2 production decision layers for one video.

        Re-running clip detection replaces the production clip set. Leaving an
        older V2 decision chain behind would make the persisted graph describe
        clips that no longer exist. This is scoped to the V2 layers only; it
        does not delete transcript, intelligence, or legacy candidate layers.
        """
        removed = 0
        for layer_type in (
            GraphLayerType.CANDIDATE_GENERATION,
            GraphLayerType.CANDIDATE_EVALUATION,
            GraphLayerType.CANDIDATE_RANKING,
            GraphLayerType.PORTFOLIO_SELECTION,
            GraphLayerType.BOUNDARY_REFINEMENT,
            GraphLayerType.RENDERING,
            GraphLayerType.DECISION_TRACE,
        ):
            if self._repo.delete_graph_layer(video_id, layer_type.value):
                removed += 1
        return removed

    # ── Story ───────────────────────────────────────────────────────

    def save_story(self, video_id: str, story: StoryLayer) -> None:
        raw = story.model_dump(mode="json")
        self._repo.save_graph_layer(
            video_id=video_id,
            layer_name=GraphLayerType.STORY.value,
            data=json.dumps(raw),
            schema_version=story.schema_version,
            producer="StoryIntelligenceEngine",
            consumer="Candidate Generation, Ranking Engine, API, analytics",
            population_stage="narrative_understanding",
        )

    def load_story(self, video_id: str) -> Optional[StoryLayer]:
        record = self._repo.get_graph_layer(video_id, GraphLayerType.STORY.value)
        if record is None:
            return None
        raw = json.loads(record.data)
        return StoryLayer.model_validate(raw)

    # ── Emotions ─────────────────────────────────────────────────────

    def save_emotions(self, video_id: str, emotions: EmotionLayer) -> None:
        raw = emotions.model_dump(mode="json")
        self._repo.save_graph_layer(
            video_id=video_id,
            layer_name=GraphLayerType.EMOTION.value,
            data=json.dumps(raw),
            schema_version=emotions.schema_version,
            producer="EmotionIntelligenceEngine",
            consumer="Story Intelligence, clip generation, rendering engine, analytics",
            population_stage="emotion_estimation",
        )

    def load_emotions(self, video_id: str) -> Optional[EmotionLayer]:
        record = self._repo.get_graph_layer(video_id, GraphLayerType.EMOTION.value)
        if record is None:
            return None
        raw = json.loads(record.data)
        return EmotionLayer.model_validate(raw)

    # ── Bulk operations ───────────────────────────────────────────────

    def load_all(self, video_id: str) -> VideoBrain:
        """
        Load all available layers for a video and assemble a VideoBrain.

        Missing layers are ``None`` on the returned VideoBrain rather
        than raising an error — consumers check populated_layers or
        is_complete as needed.
        """
        return VideoBrain.assemble(
            video_id=video_id,
            metadata=self.load_metadata(video_id),
            transcript=self.load_transcript(video_id),
            features=self.load_features(video_id),
            structure=self.load_structure(video_id),
            candidates=self.load_candidates(video_id),
            output=self.load_output(video_id),
            routing=self.load_routing(video_id),
            segments=self.load_segments(video_id),
            topics=self.load_topics(video_id),
            speakers=self.load_speakers(video_id),
            scenes=self.load_scenes(video_id),
            emotions=self.load_emotions(video_id),
            story=self.load_story(video_id),
            candidate_generation=self.load_candidate_generation(video_id),
            candidate_evaluation=self.load_candidate_evaluation(video_id),
            candidate_ranking=self.load_candidate_ranking(video_id),
            portfolio_selection=self.load_portfolio_selection(video_id),
            boundary_refinement=self.load_boundary_refinement(video_id),
            rendering=self.load_rendering(video_id),
            decision_trace=self.load_decision_trace(video_id),
        )

    def delete_video_graph(self, video_id: str) -> int:
        """Delete all graph layers for a video. Returns count deleted."""
        return self._repo.delete_graph(video_id)
