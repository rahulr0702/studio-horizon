"""
segmentation/clip_generator.py

Generates ClipCandidate objects from scored transcript segments.

Pipeline:
  1. Compute engagement scores for all segments (including new heuristics)
  2. Merge high-scoring segments into clusters (TimestampMerger)
  3. For each cluster, generate MULTI-DURATION sliding-window clips
  4. Generate multiple clip candidates at different target durations
  5. Resolve overlapping clips (OverlapResolver)
  6. Return diverse candidate list
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from ..config import ClipDetectionConfig, default_config
from ..contracts.clip_contracts import (
    ClipCandidate,
    RankingMetadata,
    make_clip_id,
)
from ..logging_config import get_logger
from ..scoring.engagement_scorer import EngagementScorer
from .overlap_resolver import OverlapResolver
from .timestamp_merger import TimestampMerger

logger = get_logger("clip_generator")


class ClipGenerator:
    """Generates diverse clip candidates at multiple durations."""

    def __init__(self, config: ClipDetectionConfig = default_config) -> None:
        self.config = config
        self.scorer = EngagementScorer(config)
        self.merger = TimestampMerger(config)
        self.overlap_resolver = OverlapResolver(config)

    def generate(
        self,
        transcript: Any,
        video_id: str,
    ) -> List[ClipCandidate]:
        """
        Generate diverse clip candidates from a TranscriptResult.

        Generates clips at 15s, 20s, 30s, and 45s target durations
        via sliding windows across high-scoring regions.

        Args:
            transcript: TranscriptResult-like object.
            video_id:   Source video identifier.

        Returns:
            List of ClipCandidate objects (unranked, diverse).
        """
        if not hasattr(transcript, "segments") or not transcript.segments:
            logger.warning(
                "Empty transcript — no clips can be generated",
                extra={"video_id": video_id, "stage": "clip_generation"},
            )
            return []

        segment_timings = [(s.start, s.end) for s in transcript.segments]
        words_per_second = [s.words_per_second for s in transcript.segments]
        texts = [s.text_normalised for s in transcript.segments]
        segment_indices = list(range(len(transcript.segments)))

        engagement_scores, metadata = self.scorer.score_segments_with_metadata(
            segment_timings, words_per_second, texts
        )

        clusters = self.merger.merge(
            segment_timings, engagement_scores, segment_indices
        )

        # Log cluster stats
        cluster_sizes = [len(c) for c in clusters]
        if cluster_sizes:
            logger.info(
                f"Generated {len(clusters)} clusters: sizes={cluster_sizes}, "
                f"total_segments_in_clusters={sum(cluster_sizes)}",
                extra={"video_id": video_id, "stage": "clustering"},
            )

        # Primary clips: one per cluster (standard mode)
        primary_clips = self._clusters_to_clips(
            clusters, transcript, video_id, engagement_scores, metadata
        )

        # Multi-duration clips: sliding windows at each target duration
        multi_dur_clips = self._generate_multi_duration_clips(
            clusters, transcript, video_id, engagement_scores, metadata,
            segment_timings,
        )

        all_clips = primary_clips + multi_dur_clips

        resolved = self.overlap_resolver.resolve(all_clips)

        logger.info(
            f"Generated {len(resolved)} diverse clip candidates "
            f"(primary={len(primary_clips)}, multi_duration={len(multi_dur_clips)}, "
            f"after_resolve={len(resolved)})",
            extra={"video_id": video_id, "stage": "clip_generation"},
        )

        return resolved

    def _clusters_to_clips(
        self,
        clusters: List[List[int]],
        transcript: Any,
        video_id: str,
        engagement_scores: List[float],
        metadata: List[RankingMetadata],
    ) -> List[ClipCandidate]:
        """Convert merged segment clusters into ClipCandidate objects."""
        clips = []

        for cluster in clusters:
            if not cluster:
                continue

            segments = [transcript.segments[i] for i in cluster if i < len(transcript.segments)]
            if not segments:
                continue

            start_time = segments[0].start
            end_time = segments[-1].end
            duration = end_time - start_time

            # Trim to max duration
            if duration > self.config.MAX_CLIP_DURATION:
                end_time = start_time + self.config.MAX_CLIP_DURATION

            # Pad minimally
            padding = self.config.CLIP_PADDING_SECONDS
            start_time = max(0.0, start_time - padding)
            end_time = end_time + padding

            excerpt = " ".join(s.text_normalised for s in segments)

            cluster_scores = [engagement_scores[i] for i in cluster if i < len(engagement_scores)]
            avg_engagement = sum(cluster_scores) / len(cluster_scores) if cluster_scores else 0.0

            cluster_meta = [metadata[i] for i in cluster if i < len(metadata)]

            avg_meta = RankingMetadata()
            if cluster_meta:
                avg_meta = RankingMetadata(
                    density_score=sum(m.density_score for m in cluster_meta) / len(cluster_meta),
                    pacing_score=sum(m.pacing_score for m in cluster_meta) / len(cluster_meta),
                    keyword_score=sum(m.keyword_score for m in cluster_meta) / len(cluster_meta),
                    silence_penalty=sum(m.silence_penalty for m in cluster_meta) / len(cluster_meta),
                    energy_score=sum(m.energy_score for m in cluster_meta) / len(cluster_meta),
                )

            reasons = self._generate_reasons(avg_meta, segments, transcript)

            clip = ClipCandidate(
                clip_id=make_clip_id(video_id, start_time, end_time),
                video_id=video_id,
                start_time=start_time,
                end_time=end_time,
                transcript_excerpt=excerpt[:500],
                engagement_score=avg_engagement,
                reasons=reasons,
                segment_indices=cluster,
                ranking_metadata=avg_meta,
            )
            clips.append(clip)

        return clips

    def _generate_multi_duration_clips(
        self,
        clusters: List[List[int]],
        transcript: Any,
        video_id: str,
        engagement_scores: List[float],
        metadata: List[RankingMetadata],
        segment_timings: List[Tuple[float, float]],
    ) -> List[ClipCandidate]:
        """
        Generate additional clip candidates at multiple target durations
        using sliding windows across each cluster's time range.
        """
        if not clusters:
            return []

        target_durations = self.config.CLIP_DURATIONS
        if not target_durations:
            return []

        overlap = self.config.SLIDING_WINDOW_OVERLAP
        clips = []

        for cluster in clusters:
            if not cluster:
                continue

            segments = [transcript.segments[i] for i in cluster if i < len(transcript.segments)]
            if not segments:
                continue

            cluster_start = segments[0].start
            cluster_end = segments[-1].end
            cluster_duration = cluster_end - cluster_start

            if cluster_duration < min(target_durations):
                continue

            for target_dur in target_durations:
                if target_dur > cluster_duration:
                    continue

                step = target_dur * (1.0 - overlap)
                window_start = cluster_start

                while window_start + target_dur <= cluster_end + 0.5:
                    window_end = window_start + target_dur

                    included_indices = [
                        i for i in cluster
                        if i < len(segment_timings)
                        and segment_timings[i][0] < window_end
                        and segment_timings[i][1] > window_start
                    ]

                    if not included_indices:
                        window_start += step
                        continue

                    included_segs = [
                        transcript.segments[i] for i in included_indices
                        if i < len(transcript.segments)
                    ]

                    excerpt = " ".join(s.text_normalised for s in included_segs) if included_segs else ""

                    win_scores = [
                        engagement_scores[i] for i in included_indices
                        if i < len(engagement_scores)
                    ]
                    avg_score = sum(win_scores) / len(win_scores) if win_scores else 0.0

                    win_meta = [
                        metadata[i] for i in included_indices
                        if i < len(metadata)
                    ]
                    avg_meta = RankingMetadata()
                    if win_meta:
                        avg_meta = RankingMetadata(
                            density_score=sum(m.density_score for m in win_meta) / len(win_meta),
                            pacing_score=sum(m.pacing_score for m in win_meta) / len(win_meta),
                            keyword_score=sum(m.keyword_score for m in win_meta) / len(win_meta),
                            silence_penalty=sum(m.silence_penalty for m in win_meta) / len(win_meta),
                            energy_score=sum(m.energy_score for m in win_meta) / len(win_meta),
                        )

                    clip = ClipCandidate(
                        clip_id=make_clip_id(video_id, window_start, window_end),
                        video_id=video_id,
                        start_time=window_start,
                        end_time=window_end,
                        transcript_excerpt=excerpt[:500],
                        engagement_score=avg_score,
                        reasons=[f"{target_dur:.0f}s candidate"],
                        segment_indices=included_indices,
                        ranking_metadata=avg_meta,
                    )
                    clips.append(clip)
                    window_start += step

        logger.debug(
            f"Multi-duration generation: {len(clips)} clips from {len(clusters)} clusters",
            extra={"stage": "multi_duration_clips"},
        )

        return clips

    def _generate_reasons(
        self,
        meta: RankingMetadata,
        segments: List[Any],
        transcript: Any,
    ) -> List[str]:
        """Generate human-readable reasons for why this clip scored well."""
        reasons = []
        if meta.keyword_score > 0.2:
            reasons.append("contains hook phrases")
        if meta.density_score > 0.6:
            reasons.append("high information density")
        if meta.energy_score > 0.6:
            reasons.append("high energy delivery")
        if meta.silence_penalty < 0.3:
            reasons.append("minimal dead zones")
        if meta.pacing_score > 0.6:
            reasons.append("dynamic pacing")
        if not reasons:
            reasons.append("consistent delivery")
        return reasons
