"""
segmentation/clip_generator.py

Generates ClipCandidate objects from scored transcript segments.

Pipeline:
  1. Compute engagement scores for all segments (including new heuristics)
  2. Merge high-scoring segments into clusters (TimestampMerger)
  3. Snap each cluster to sentence edges (primary clip)
  4. Add whole-sentence runs near each soft target duration
  5. Resolve overlapping clips (OverlapResolver)
  6. Return diverse candidate list
"""

from __future__ import annotations

import re

from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

from services.boundary_refinement.speech import (
    SpeechBoundaryIndex,
    build_speech_boundary_index,
)

from ..config import ClipDetectionConfig, default_config
from ..contracts.clip_contracts import (
    ClipCandidate,
    RankingMetadata,
    make_clip_id,
)
from ..logging_config import get_logger
from ..scoring.engagement_scorer import EngagementScorer
from .content_units import assess, topic_blocks, unit_spans
from .overlap_resolver import OverlapResolver
from .timestamp_merger import TimestampMerger

logger = get_logger("clip_generator")

# A sentence longer than this is split at pauses (lyrics rarely carry punctuation).
_MAX_UNIT_SECONDS = 12.0
_UNIT_SPLIT_PAUSE = 0.5
# Silence longer than this ends a sentence run: it is a natural break.
_MAX_RUN_GAP = 3.0
# Same cap the V2 refinement uses for completing a sentence.
_MAX_SENTENCE_EXTENSION = 8.0
# A whole argument can run longer than the sentence-run targets; the product's
# clip limit is 60 s (capabilities: "Clip range 5-60s").
_MAX_UNIT_DURATION = 60.0
_MUSIC_CLASSES = ("vocals_or_speech_over_music", "instrumental_music")
# Share of the final score that comes from the content assessment. The rest
# is the old engagement score (density/pacing/energy), which on real videos is
# nearly flat and only breaks ties (cycle-5 vlog investigation).
CONTENT_WEIGHT = 0.75
_CONNECTIVES = {"and", "but", "so", "because", "which", "or", "then", "also", "plus"}
_CONNECTIVE_PENALTY = 0.85
# Sentences that announce what comes next ("Here is a practical example.").
_SET_UP = re.compile(r"(here(?:'s| is| are)|let me|let's|imagine|picture this|for example|consider this|"
                     r"the (?:answer|reason|secret|trick) is)\b[^.!?]{0,60}[.!:]?$", re.IGNORECASE)


def _speech_units(
    index: SpeechBoundaryIndex, max_clip: float
) -> List[Tuple[float, float, str, bool, bool, bool]]:
    """Sentence spans as (start, end, text, may_start, may_end, is_phrase).

    Long sentences are split at word pauses. A split piece is only a valid
    clip edge when the whole sentence could never fit in one clip (for
    example unpunctuated lyrics); otherwise clips must start and end on the
    sentence itself.
    """
    units: List[Tuple[float, float, str, bool, bool, bool]] = []
    for sentence in index.sentences:
        words = list(sentence.words)
        if sentence.end - sentence.start <= _MAX_UNIT_SECONDS or len(words) < 2:
            units.append((sentence.start, sentence.end, sentence.text, True, True, False))
            continue
        pieces: List[List[Any]] = [[words[0]]]
        for prev, word in zip(words, words[1:]):
            if word.start - prev.end >= _UNIT_SPLIT_PAUSE:
                pieces.append([])
            pieces[-1].append(word)
        unfittable = sentence.end - sentence.start > max_clip
        for n, piece in enumerate(pieces):
            units.append((
                piece[0].start,
                piece[-1].end,
                " ".join(w.text for w in piece),
                n == 0 or unfittable,
                n == len(pieces) - 1 or unfittable,
                True,
            ))
    return units


def _excerpt(transcript: Any, start: float, end: float) -> str:
    """Every transcript word that starts inside [start, end].

    Uses raw words rather than the validated speech index, which drops
    zero-length words (common in sung audio) and would lose caption text.
    """
    return " ".join(
        str(getattr(w, "word", "")).strip()
        for seg in transcript.segments
        for w in (getattr(seg, "words", None) or [])
        if start - 1e-6 <= getattr(w, "start", -1.0) < end
    ).strip()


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

        Candidates are whole-sentence runs near each soft target duration
        (CLIP_DURATIONS) inside high-scoring regions.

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

        index = build_speech_boundary_index(SimpleNamespace(
            transcript=transcript,
            metadata=SimpleNamespace(
                duration_seconds=getattr(transcript, "duration_seconds", None)
            ),
        ))
        units = _speech_units(index, self.config.MAX_CLIP_DURATION)

        # Primary clips: one per cluster, snapped to sentence edges
        primary_clips = self._clusters_to_clips(
            clusters, transcript, video_id, engagement_scores, metadata, index
        )

        # Alternatives: runs of whole sentences near each target duration
        multi_dur_clips = self._generate_multi_duration_clips(
            clusters, transcript, video_id, engagement_scores, metadata,
            segment_timings, index, units,
        )

        all_clips = primary_clips + multi_dur_clips

        resolved = self.overlap_resolver.resolve(all_clips)
        resolved = self._with_content_units(
            resolved, transcript, video_id, engagement_scores, metadata,
            segment_timings, index, units,
        )

        logger.info(
            f"Generated {len(resolved)} diverse clip candidates "
            f"(primary={len(primary_clips)}, multi_duration={len(multi_dur_clips)}, "
            f"after_resolve={len(resolved)})",
            extra={"video_id": video_id, "stage": "clip_generation"},
        )

        return resolved

    def _with_content_units(
        self,
        clips: List[ClipCandidate],
        transcript: Any,
        video_id: str,
        engagement_scores: List[float],
        metadata: List[RankingMetadata],
        segment_timings: List[Tuple[float, float]],
        index: SpeechBoundaryIndex,
        units: List[Tuple[float, float, str, bool, bool, bool]],
    ) -> List[ClipCandidate]:
        """Add topic-unit candidates and judge every candidate as a content unit.

        Sentence runs come from score clusters; whole arguments outside them
        were never candidates (cycle-5 vlog investigation). Each candidate is
        mapped to its sentences, repaired (missing antecedent, missing payoff,
        mid-chorus start) and re-scored for completeness — see content_units.
        """
        detection = getattr(transcript, "speech_detection", None) or {}
        music = detection.get("classification") in _MUSIC_CLASSES
        if music:
            sentences = [SimpleNamespace(start=u[0], end=u[1], text=u[2]) for u in units]
        else:
            sentences = list(index.sentences)
        if len(sentences) < 4:
            return clips
        blocks = topic_blocks(sentences, music=music)
        lo, hi = self.config.MIN_CLIP_DURATION, max(self.config.MAX_CLIP_DURATION, _MAX_UNIT_DURATION)
        pad = self.config.CLIP_PADDING_SECONDS + 0.05

        def span_of(clip):
            # sentences whose middle lies inside the clip (edges rarely coincide exactly)
            inside = [k for k, s in enumerate(sentences)
                      if clip.start_time - pad <= (s.start + s.end) / 2 <= clip.end_time + pad]
            return (inside[0], inside[-1]) if inside else None

        out: List[ClipCandidate] = []
        seen: set = set()
        tasks = [(span_of(c), c) for c in clips] + [(span, None) for span in unit_spans(sentences, blocks, lo, hi)]
        for span, clip in tasks:
            if span is None:
                out.append(clip)
                continue
            i, j, content, why = assess(sentences, blocks, span[0], span[1], hi, music=music)
            key = (i, j)
            if key in seen:
                continue
            seen.add(key)
            if clip is not None and (i, j) == span:
                updated = clip.model_copy(update={
                    "engagement_score": CONTENT_WEIGHT * content + (1 - CONTENT_WEIGHT) * clip.engagement_score,
                    "reasons": list(clip.reasons) + why,
                })
                out.append(updated)
                continue
            count = j - i + 1
            noun = "line" if music else "sentence"
            built = self._span_to_clip(
                sentences[i].start, sentences[j].end, f"{count} {noun}{'s' if count != 1 else ''}",
                " ".join(s.text for s in sentences[i:j + 1]), transcript, video_id,
                engagement_scores, metadata, segment_timings, index, extra_reasons=why, content=content,
            )
            if built is not None:
                out.append(built)
        logger.info(
            f"Content units: {len(blocks)} topic blocks, {len(out)} candidates after assessment",
            extra={"video_id": video_id, "stage": "content_units"},
        )
        return out

    def _clusters_to_clips(
        self,
        clusters: List[List[int]],
        transcript: Any,
        video_id: str,
        engagement_scores: List[float],
        metadata: List[RankingMetadata],
        index: SpeechBoundaryIndex,
    ) -> List[ClipCandidate]:
        """Convert merged segment clusters into ClipCandidate objects."""
        clips = []

        for cluster in clusters:
            if not cluster:
                continue

            segments = [transcript.segments[i] for i in cluster if i < len(transcript.segments)]
            if not segments:
                continue

            start_time, end_time = self._snap_to_sentences(
                index, segments[0].start, segments[-1].end
            )
            start_time, end_time = self._pad(index, start_time, end_time)

            excerpt = _excerpt(transcript, start_time, end_time) or " ".join(
                s.text_normalised for s in segments
            )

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
            avg_engagement = self._opening_penalty(
                index, start_time, avg_engagement, reasons
            )
            avg_engagement = self._ending_penalty(
                index, end_time, avg_engagement, reasons
            )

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
        index: SpeechBoundaryIndex,
        units: List[Tuple[float, float, str, bool, bool, bool]],
    ) -> List[ClipCandidate]:
        """
        Generate alternative candidates made of whole sentences.

        CLIP_DURATIONS are soft targets: for each sentence that starts inside
        a high-scoring cluster, the run of following sentences whose length
        is closest to each target becomes one candidate. Boundaries therefore
        always fall on sentence (or long-pause) edges, and durations follow
        the content instead of a timer.
        """
        targets = sorted(self.config.CLIP_DURATIONS or ())
        if not clusters or not targets or not units:
            return []

        lo = self.config.MIN_CLIP_DURATION
        hi = self.config.MAX_CLIP_DURATION
        seen: set = set()
        clips: List[ClipCandidate] = []

        for cluster in clusters:
            timed = [segment_timings[i] for i in cluster if i < len(segment_timings)]
            if not timed:
                continue
            cluster_start, cluster_end = timed[0][0], timed[-1][1]
            first_units = [
                i for i, unit in enumerate(units)
                if unit[3] and unit[1] > cluster_start and unit[0] < cluster_end
            ]
            for i in first_units:
                run_start = units[i][0]
                run_ends: List[int] = []
                for j in range(i, len(units)):
                    if j > i and units[j][0] - units[j - 1][1] > _MAX_RUN_GAP:
                        break  # a long silence ends the thought
                    if units[j][1] - run_start > hi:
                        break
                    run_ends.append(j)
                for target in targets:
                    fitting = [
                        j for j in run_ends
                        if units[j][4] and units[j][1] - run_start >= lo
                    ]
                    if not fitting:
                        continue
                    j = min(fitting, key=lambda k: abs(units[k][1] - run_start - target))
                    if (i, j) in seen:
                        continue
                    seen.add((i, j))
                    clip = self._run_to_clip(
                        units, i, j, transcript, video_id, engagement_scores,
                        metadata, segment_timings, index,
                    )
                    if clip is not None:
                        clips.append(clip)

        logger.debug(
            f"Sentence-run generation: {len(clips)} clips from {len(clusters)} clusters",
            extra={"stage": "multi_duration_clips"},
        )
        return clips

    def _run_to_clip(
        self,
        units: List[Tuple[float, float, str, bool, bool, bool]],
        i: int,
        j: int,
        transcript: Any,
        video_id: str,
        engagement_scores: List[float],
        metadata: List[RankingMetadata],
        segment_timings: List[Tuple[float, float]],
        index: SpeechBoundaryIndex,
    ) -> Optional[ClipCandidate]:
        """Build one candidate from sentence units i..j, scored by time overlap."""
        count = j - i + 1
        noun = "line" if any(u[5] for u in units[i:j + 1]) else "complete sentence"
        return self._span_to_clip(
            units[i][0], units[j][1], f"{count} {noun}{'s' if count != 1 else ''}",
            " ".join(u[2] for u in units[i:j + 1]), transcript, video_id,
            engagement_scores, metadata, segment_timings, index,
        )

    def _span_to_clip(
        self,
        speech_start: float,
        speech_end: float,
        label: str,
        fallback_text: str,
        transcript: Any,
        video_id: str,
        engagement_scores: List[float],
        metadata: List[RankingMetadata],
        segment_timings: List[Tuple[float, float]],
        index: SpeechBoundaryIndex,
        extra_reasons: Optional[List[str]] = None,
        content: Optional[float] = None,
    ) -> Optional[ClipCandidate]:
        """One candidate covering speech_start..speech_end, scored by time overlap."""
        weights = {
            k: min(seg_end, speech_end) - max(seg_start, speech_start)
            for k, (seg_start, seg_end) in enumerate(segment_timings)
            if seg_start < speech_end and seg_end > speech_start
        }
        weights = {k: w for k, w in weights.items() if w > 0}
        if not weights:
            return None
        included = sorted(weights)
        total = sum(weights.values())
        score = sum(
            engagement_scores[k] * w for k, w in weights.items()
            if k < len(engagement_scores)
        ) / total

        win_meta = [metadata[k] for k in included if k < len(metadata)]
        avg_meta = RankingMetadata()
        if win_meta:
            avg_meta = RankingMetadata(
                density_score=sum(m.density_score for m in win_meta) / len(win_meta),
                pacing_score=sum(m.pacing_score for m in win_meta) / len(win_meta),
                keyword_score=sum(m.keyword_score for m in win_meta) / len(win_meta),
                silence_penalty=sum(m.silence_penalty for m in win_meta) / len(win_meta),
                energy_score=sum(m.energy_score for m in win_meta) / len(win_meta),
            )

        start_time, end_time = self._pad(index, speech_start, speech_end)
        reasons = [f"{label} ({speech_end - speech_start:.1f}s of speech)"]
        score = self._opening_penalty(index, speech_start, score, reasons)
        score = self._ending_penalty(index, speech_end, score, reasons)
        reasons.extend(extra_reasons or [])
        if content is not None:
            score = CONTENT_WEIGHT * content + (1 - CONTENT_WEIGHT) * score
        excerpt = _excerpt(transcript, start_time, end_time) or fallback_text

        return ClipCandidate(
            clip_id=make_clip_id(video_id, start_time, end_time),
            video_id=video_id,
            start_time=start_time,
            end_time=end_time,
            transcript_excerpt=excerpt[:500],
            engagement_score=score,
            reasons=reasons,
            segment_indices=included,
            ranking_metadata=avg_meta,
        )

    def _snap_to_sentences(
        self, index: SpeechBoundaryIndex, start: float, end: float
    ) -> Tuple[float, float]:
        """Move each edge to a sentence edge: outward if close, else inward.

        When the result is too long, end at the last sentence that fits.
        """
        min_dur = self.config.MIN_CLIP_DURATION
        if index.sentences:
            first = index.containing_sentence(start)
            if first is not None:
                if start - first.start <= _MAX_SENTENCE_EXTENSION:
                    start = first.start
                elif first.end + 0.05 < end - min_dur:
                    later = [s.start for s in index.sentences if s.start >= first.end - 0.05]
                    if later and min(later) <= end - min_dur:
                        start = min(later)
            last = index.containing_sentence(end)
            if last is not None:
                if last.end - end <= _MAX_SENTENCE_EXTENSION:
                    end = last.end
                elif last.start - 0.05 > start + min_dur:
                    earlier = [s.end for s in index.sentences if s.end <= last.start + 0.05]
                    if earlier and max(earlier) >= start + min_dur:
                        end = max(earlier)

        cap = start + self.config.MAX_CLIP_DURATION
        if end > cap:
            fits = [
                s.end for s in index.sentences
                if start < s.end <= cap
                and s.end - start >= self.config.MIN_CLIP_DURATION
            ]
            if not fits:
                # No sentence ends in range: at least stop on a word edge.
                fits = [w.end for w in index.words if start < w.end <= cap]
            end = max(fits) if fits else cap
        return start, end

    def _pad(
        self, index: SpeechBoundaryIndex, start: float, end: float
    ) -> Tuple[float, float]:
        """Add breathing room without pulling in part of a neighbouring word."""
        pad = self.config.CLIP_PADDING_SECONDS
        before = [w.end for w in index.words if w.end <= start + 1e-6]
        after = [w.start for w in index.words if w.start >= end - 1e-6]
        pad_start = min(pad, start - max(before)) if before else pad
        pad_end = min(pad, min(after) - end) if after else pad
        new_end = end + max(0.0, pad_end)
        if index.media_duration:
            new_end = min(new_end, index.media_duration)
        return max(0.0, start - max(0.0, pad_start)), new_end

    @staticmethod
    def _ending_penalty(
        index: SpeechBoundaryIndex,
        speech_end: float,
        score: float,
        reasons: List[str],
    ) -> float:
        """Lower clips that stop on a question or set-up the speaker goes on to answer."""
        ending = [s for s in index.sentences if abs(s.end - speech_end) <= 0.6]
        if not ending:
            return score
        text = ending[-1].text.strip().rstrip(" \"')")
        if text.endswith("?"):
            reason = "ends on a question that is answered next"
        elif text.endswith(":") or _SET_UP.match(text):
            reason = "ends on a set-up that is paid off next"
        else:
            return score
        follow = [s.start for s in index.sentences if s.start >= ending[-1].end - 0.05]
        if follow and min(follow) - ending[-1].end <= _MAX_RUN_GAP:
            reasons.append(reason)
            return score * _CONNECTIVE_PENALTY
        return score

    @staticmethod
    def _opening_penalty(
        index: SpeechBoundaryIndex,
        speech_start: float,
        score: float,
        reasons: List[str],
    ) -> float:
        """Lower clips that open on a connective, which usually needs prior context."""
        opening = next(
            (w.text for w in index.words if w.start >= speech_start - 0.05), ""
        )
        token = opening.strip(" ,.;:!?\"'").lower()
        if token in _CONNECTIVES:
            reasons.append(f'opens with "{token}"; may need earlier context')
            return score * _CONNECTIVE_PENALTY
        return score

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
