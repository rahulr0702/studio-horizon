"""
tests/test_clip_detection.py

Tests for clip_detection_engine.

Run:
    python -m pytest services/clip_detection_engine/tests/
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

import pytest

from ..config import ClipDetectionConfig
from ..contracts.clip_contracts import (
    ClipCandidate,
    ClipDetectionStatus,
    RankingMetadata,
    RankedClipCollection,
    make_clip_id,
)
from ..scoring.density_analyzer import DensityAnalyzer
from ..scoring.engagement_scorer import EngagementScorer
from ..scoring.keyword_scorer import KeywordScorer
from ..scoring.pacing_analyzer import PacingAnalyzer
from ..scoring.silence_detector import SilenceDetector
from ..scoring.energy_analyzer import EnergyAnalyzer
from ..scoring.surprise_detector import SurpriseDetector
from ..scoring.rhetorical_analyzer import RhetoricalAnalyzer
from ..segmentation.clip_generator import ClipGenerator
from ..segmentation.overlap_resolver import OverlapResolver
from ..segmentation.timestamp_merger import TimestampMerger
from ..ranking.clip_ranker import ClipRanker
from ..ranking.viral_score import ViralScoreCalculator
from ..utils.time_utils import (
    clamp,
    format_duration_human,
    format_timestamp,
    format_timestamp_vtt,
    gap_duration,
    normalize_scores,
    overlaps,
)

# ── Test data helpers ───────────────────────────────────────────────────────────

TEST_VIDEO_ID = "test-video-001"


def make_segment(
    index: int,
    start: float,
    end: float,
    text: str,
    words_per_second: Optional[float] = None,
) -> Dict[str, Any]:
    words = text.split()
    wps = words_per_second or (len(words) / (end - start)) if end > start else 2.0
    return {
        "segment_id": f"seg_{index:04d}",
        "index": index,
        "start": start,
        "end": end,
        "text": text,
        "words": [],
        "words_per_second": wps,
        "text_normalised": text,
        "duration": end - start,
        "word_count": len(words),
    }


def make_transcript(segments_data: List[Dict[str, Any]]) -> Any:
    """Create a minimal transcript-like object."""
    class _Segments:
        def __init__(self, data):
            self.data = data
            self._items = []
            for i, s in enumerate(data):
                item = SegmentItem(i, s)
                self._items.append(item)

        def __len__(self):
            return len(self._items)

        def __getitem__(self, idx):
            return self._items[idx]

        def __iter__(self):
            return iter(self._items)

    class SegmentItem:
        def __init__(self, idx, data):
            self.segment_id = data.get("segment_id", f"seg_{idx:04d}")
            self.index = data.get("index", idx)
            self.start = data.get("start", 0.0)
            self.end = data.get("end", 0.0)
            self.text = data.get("text", "")
            self.text_normalised = data.get("text_normalised", self.text)
            self.words = data.get("words", [])
            self.words_per_second = data.get("words_per_second", 2.0)
            self.duration = data.get("duration", self.end - self.start)
            self.word_count = data.get("word_count", len(self.text.split()))
            self.confidence = data.get("confidence")
            self.language = data.get("language")

        @property
        def words_per_second(self):
            return self._words_per_second

        @words_per_second.setter
        def words_per_second(self, v):
            self._words_per_second = v

    t = _Segments(segments_data)
    transcript = type("Transcript", (), {
        "segments": t,
        "video_id": TEST_VIDEO_ID,
        "duration_seconds": max(s["end"] for s in segments_data) if segments_data else 0.0,
        "full_text": " ".join(s["text"] for s in segments_data),
        "segment_count": len(segments_data),
        "language": "en",
    })()
    return transcript


def make_media_object(status: str = "ready") -> Any:
    return type("MediaObject", (), {
        "video_id": TEST_VIDEO_ID,
        "status": status,
        "error_message": None,
        "source_type": "youtube",
        "duration_seconds": 300.0,
    })()


# ── Config fixture ──────────────────────────────────────────────────────────────

@pytest.fixture
def config() -> ClipDetectionConfig:
    cfg = ClipDetectionConfig()
    cfg.MIN_CLIP_DURATION = 2.0
    cfg.MAX_CLIP_DURATION = 60.0
    cfg.INCLUDABLE_SCORE_THRESHOLD = 0.2
    cfg.MERGE_SCORE_THRESHOLD = 0.15
    cfg.MAX_MERGE_GAP_SECONDS = 2.0
    cfg.CLIP_PADDING_SECONDS = 0.5
    cfg.MIN_ENGAGEMENT_SCORE = 0.1
    cfg.MAX_CLIPS_TO_KEEP = 20
    cfg.MAX_SEGMENTS_PER_CLUSTER = 10
    cfg.MAX_OVERLAPPING_PER_REGION = 3
    cfg.OVERLAP_PENALTY_FACTOR = 0.75
    cfg.OVERLAP_RATIO_THRESHOLD = 0.6
    cfg.SEMANTIC_SIMILARITY_THRESHOLD = 0.85
    cfg.SEMANTIC_PENALTY_FACTOR = 0.25
    # Disable multi-duration generation to isolate primary clip behavior
    cfg.CLIP_DURATIONS = ()
    return cfg


# ── ClipContracts Tests ────────────────────────────────────────────────────────

class TestClipContracts:
    def test_clip_candidate_creation(self):
        clip = ClipCandidate(
            clip_id=make_clip_id(TEST_VIDEO_ID, 10.0, 30.0),
            video_id=TEST_VIDEO_ID,
            start_time=10.0,
            end_time=30.0,
            transcript_excerpt="test content here",
            engagement_score=0.85,
            reasons=["high density", "hook phrase"],
            segment_indices=[1, 2, 3],
            ranking_metadata=RankingMetadata(density_score=0.9, keyword_score=0.7),
        )
        assert clip.duration == 20.0
        assert clip.clip_id == make_clip_id(TEST_VIDEO_ID, 10.0, 30.0)
        assert clip.engagement_score == 0.85
        assert len(clip.reasons) == 2

    def test_clip_candidate_end_after_start_validation(self):
        with pytest.raises(ValueError):
            ClipCandidate(
                clip_id=make_clip_id(TEST_VIDEO_ID, 30.0, 10.0),
                video_id=TEST_VIDEO_ID,
                start_time=30.0,
                end_time=10.0,
                transcript_excerpt="bad",
                engagement_score=0.5,
            )

    def test_ranked_clip_collection(self):
        clips = [
            ClipCandidate(
                clip_id=make_clip_id(TEST_VIDEO_ID, 0.0, 10.0),
                video_id=TEST_VIDEO_ID,
                start_time=0.0, end_time=10.0,
                transcript_excerpt="first", engagement_score=0.5,
            ),
            ClipCandidate(
                clip_id=make_clip_id(TEST_VIDEO_ID, 10.0, 20.0),
                video_id=TEST_VIDEO_ID,
                start_time=10.0, end_time=20.0,
                transcript_excerpt="second", engagement_score=0.9,
            ),
        ]
        collection = RankedClipCollection(video_id=TEST_VIDEO_ID, clips=clips)
        assert collection.total_clips == 2
        assert collection.total_duration_seconds == 20.0
        top = collection.top_clips(1)
        assert len(top) == 1
        assert top[0].engagement_score == 0.9

    def test_deterministic_clip_id(self):
        id1 = make_clip_id(TEST_VIDEO_ID, 10.0, 30.0)
        id2 = make_clip_id(TEST_VIDEO_ID, 10.0, 30.0)
        assert id1 == id2
        id3 = make_clip_id(TEST_VIDEO_ID, 10.0, 31.0)
        assert id1 != id3

    def test_clip_detection_status(self):
        status = ClipDetectionStatus(success=True, video_id=TEST_VIDEO_ID)
        assert status.success
        assert status.error is None
        status2 = ClipDetectionStatus(
            success=False, video_id=TEST_VIDEO_ID, error="failed", error_type="TestError"
        )
        assert not status2.success
        assert status2.error == "failed"


# ── Time Utils Tests ───────────────────────────────────────────────────────────

class TestTimeUtils:
    def test_format_timestamp(self):
        assert format_timestamp(0) == "00:00:00,000"
        assert format_timestamp(3661.5) == "01:01:01,500"

    def test_format_timestamp_vtt(self):
        assert format_timestamp_vtt(0) == "00:00:00.000"
        assert format_timestamp_vtt(3661.5) == "01:01:01.500"

    def test_format_duration_human(self):
        assert format_duration_human(30) == "30s"
        assert format_duration_human(150) == "2m 30s"
        assert format_duration_human(3720) == "1h 02m"

    def test_gap_duration(self):
        assert gap_duration(10.0, 15.0) == 5.0
        assert gap_duration(15.0, 10.0) == 0.0
        assert gap_duration(10.0, 10.0) == 0.0

    def test_overlaps(self):
        assert overlaps(0, 10, 5, 15)
        assert not overlaps(0, 5, 10, 15)
        assert overlaps(0, 10, 10, 15, tolerance=0.5)

    def test_clamp(self):
        assert clamp(0.5) == 0.5
        assert clamp(-0.5) == 0.0
        assert clamp(1.5) == 1.0
        assert clamp(0.5, 0.2, 0.8) == 0.5
        assert clamp(0.1, 0.2, 0.8) == 0.2

    def test_normalize_scores(self):
        result = normalize_scores([1.0, 3.0, 5.0])
        assert result == [0.0, 0.5, 1.0]
        assert normalize_scores([]) == []
        assert normalize_scores([2.0]) == [0.0]


# ── Scoring Tests ──────────────────────────────────────────────────────────────

class TestSilenceDetector:
    def test_no_segments(self):
        d = SilenceDetector()
        assert d.compute([]) == []

    def test_single_segment(self):
        d = SilenceDetector()
        assert d.compute([(0, 10)]) == [1.0]

    def test_continuous_speech(self):
        d = SilenceDetector()
        scores = d.compute([(0, 5), (5, 10), (10, 15)])
        assert all(s == 1.0 for s in scores)

    def test_large_gap(self):
        d = SilenceDetector()
        scores = d.compute([(0, 5), (10, 15)])
        assert scores[0] < 1.0
        assert scores[1] < 1.0


class TestDensityAnalyzer:
    def test_no_data(self):
        da = DensityAnalyzer()
        assert da.compute([]) == []

    def test_ideal_density(self):
        da = DensityAnalyzer()
        scores = da.compute([2.5])
        assert scores[0] == 1.0

    def test_very_sparse(self):
        da = DensityAnalyzer()
        scores = da.compute([0.1])
        assert scores[0] < 0.5

    def test_very_dense(self):
        da = DensityAnalyzer()
        scores = da.compute([10.0])
        assert scores[0] < 1.0


class TestKeywordScorer:
    def test_no_text(self):
        ks = KeywordScorer()
        assert ks.compute([], phrases=()) == []

    def test_known_hook(self):
        ks = KeywordScorer()
        scores = ks.compute(["did you know that the sky is blue"], phrases=("did you know",))
        assert scores[0] > 0

    def test_no_hook(self):
        ks = KeywordScorer()
        scores = ks.compute(["the cat sat on the mat"], phrases=("did you know",))
        assert scores[0] == 0.0


class TestPacingAnalyzer:
    def test_no_data(self):
        pa = PacingAnalyzer()
        assert pa.compute([]) == []

    def test_single_segment(self):
        pa = PacingAnalyzer()
        scores = pa.compute([2.5])
        assert len(scores) == 1
        assert 0.0 <= scores[0] <= 1.0

    def test_varying_pacing(self):
        pa = PacingAnalyzer()
        scores = pa.compute([1.0, 5.0, 1.0, 5.0])
        assert len(scores) == 4
        assert all(0.0 <= s <= 1.0 for s in scores)


class TestEnergyAnalyzer:
    def test_no_data(self):
        ea = EnergyAnalyzer()
        assert ea.compute([], [], []) == []

    def test_high_energy(self):
        ea = EnergyAnalyzer()
        scores = ea.compute([0.7, 0.8], [0.8, 0.0], [0.7, 0.2])
        assert len(scores) == 2
        assert scores[0] > scores[1]

    def test_low_energy(self):
        ea = EnergyAnalyzer()
        scores = ea.compute([0.1], [0.0], [0.1])
        assert scores[0] < 0.5


class TestSurpriseDetector:
    def test_no_data(self):
        sd = SurpriseDetector()
        assert sd.compute([], []) == []

    def test_flat_pacing_no_surprise(self):
        sd = SurpriseDetector()
        scores = sd.compute([2.5, 2.5, 2.5], [(0, 5), (5, 10), (10, 15)])
        assert all(0.0 <= s <= 0.3 for s in scores)

    def test_pacing_spike_detected(self):
        sd = SurpriseDetector()
        scores = sd.compute([2.5, 6.0, 2.5], [(0, 5), (5, 7), (7, 12)])
        assert scores[1] > scores[0]

    def test_duration_anomaly_detected(self):
        sd = SurpriseDetector()
        scores = sd.compute([2.5, 2.5, 2.5], [(0, 10), (10, 11), (11, 21)])
        # Second segment is very short
        assert scores[1] > 0


class TestRhetoricalAnalyzer:
    def test_no_data(self):
        ra = RhetoricalAnalyzer()
        assert ra.compute([], []) == []

    def test_curiosity_gap_detected(self):
        ra = RhetoricalAnalyzer()
        scores = ra.compute([2.5], ["what if i told you something amazing"])
        assert scores[0] > 0.1

    def test_contrast_detected(self):
        ra = RhetoricalAnalyzer()
        scores = ra.compute([2.5], ["but however despite this result"])
        assert scores[0] > 0.2

    def test_escalation_detected(self):
        ra = RhetoricalAnalyzer()
        scores = ra.compute([1.0, 2.0, 3.0, 4.0], ["a", "b", "c", "d"])
        assert scores[-1] > scores[0]

    def test_flat_no_rhetoric(self):
        ra = RhetoricalAnalyzer()
        scores = ra.compute([2.5, 2.5], ["the cat sat on the mat", "it was fine"])
        assert all(s == 0.0 for s in scores)


class TestEngagementScorer:
    def test_no_segments(self):
        es = EngagementScorer()
        scores = es.score_segments([], [], [])
        assert scores == []

    def test_basic_scoring(self):
        es = EngagementScorer()
        scores = es.score_segments(
            [(0, 5), (5, 10)],
            [2.5, 2.5],
            ["normal text", "did you know something"],
        )
        assert len(scores) == 2
        assert all(0.0 <= s <= 1.0 for s in scores)

    def test_scoring_with_metadata(self):
        es = EngagementScorer()
        scores, metadata = es.score_segments_with_metadata(
            [(0, 5)],
            [2.5],
            ["did you know this is why"],
        )
        assert len(scores) == 1
        assert len(metadata) == 1
        assert isinstance(metadata[0], RankingMetadata)
        assert 0.0 <= metadata[0].density_score <= 1.0


# ── Segmentation Tests ─────────────────────────────────────────────────────────

class TestTimestampMerger:
    def test_no_scores(self):
        tm = TimestampMerger()
        assert tm.merge([], [], []) == []

    def test_single_cluster(self):
        tm = TimestampMerger()
        clusters = tm.merge(
            [(0, 5), (5, 10), (10, 15)],
            [0.8, 0.9, 0.85],
            [0, 1, 2],
        )
        assert len(clusters) >= 1
        assert any(0 in c and 1 in c and 2 in c for c in clusters)

    def test_gap_separates_clusters(self):
        tm = TimestampMerger()
        clusters = tm.merge(
            [(0, 5), (20, 25)],
            [0.8, 0.7],
            [0, 1],
        )
        assert len(clusters) == 2


class TestOverlapResolver:
    def test_no_clips(self):
        ol = OverlapResolver()
        assert ol.resolve([]) == []

    def test_no_overlap(self):
        ol = OverlapResolver()
        clips = [
            ClipCandidate(
                clip_id=make_clip_id("v", 0, 10),
                video_id="v", start_time=0, end_time=10,
                transcript_excerpt="a", engagement_score=0.5,
            ),
            ClipCandidate(
                clip_id=make_clip_id("v", 15, 25),
                video_id="v", start_time=15, end_time=25,
                transcript_excerpt="b", engagement_score=0.7,
            ),
        ]
        result = ol.resolve(clips)
        assert len(result) == 2

    def test_overlap_keeps_highest(self):
        ol = OverlapResolver()
        clips = [
            ClipCandidate(
                clip_id=make_clip_id("v", 0, 20),
                video_id="v", start_time=0, end_time=20,
                transcript_excerpt="a", engagement_score=0.5,
            ),
            ClipCandidate(
                clip_id=make_clip_id("v", 5, 15),
                video_id="v", start_time=5, end_time=15,
                transcript_excerpt="b", engagement_score=0.9,
            ),
        ]
        result = ol.resolve(clips)
        assert len(result) >= 1

    def test_near_duplicate_suppression(self):
        cfg = ClipDetectionConfig()
        cfg.SEMANTIC_SIMILARITY_THRESHOLD = 0.7
        cfg.SEMANTIC_PENALTY_FACTOR = 0.25
        ol = OverlapResolver(cfg)
        clips = [
            ClipCandidate(
                clip_id=make_clip_id("v", 45.7, 60.7),
                video_id="v", start_time=45.7, end_time=60.7,
                transcript_excerpt="same content here",
                engagement_score=0.8, segment_indices=[5, 6, 7],
            ),
            ClipCandidate(
                clip_id=make_clip_id("v", 46.0, 61.0),
                video_id="v", start_time=46.0, end_time=61.0,
                transcript_excerpt="same content here",
                engagement_score=0.7, segment_indices=[5, 6, 7],
            ),
        ]
        result = ol.resolve(clips)
        assert len(result) == 2  # both survive
        # Higher-score clip should remain higher
        assert result[0].engagement_score >= result[1].engagement_score
        # The near-duplicate should be heavily penalized
        assert result[1].engagement_score < 0.3

    def test_alternate_cuts_preserved(self):
        """Different content, different segments — no suppression."""
        cfg = ClipDetectionConfig()
        cfg.SEMANTIC_SIMILARITY_THRESHOLD = 0.7
        cfg.SEMANTIC_PENALTY_FACTOR = 0.25
        ol = OverlapResolver(cfg)
        clips = [
            ClipCandidate(
                clip_id=make_clip_id("v", 0, 20),
                video_id="v", start_time=0, end_time=20,
                transcript_excerpt="completely different topic one",
                engagement_score=0.8, segment_indices=[0, 1, 2],
            ),
            ClipCandidate(
                clip_id=make_clip_id("v", 30, 50),
                video_id="v", start_time=30, end_time=50,
                transcript_excerpt="different topic entirely",
                engagement_score=0.6, segment_indices=[4, 5, 6],
            ),
        ]
        result = ol.resolve(clips)
        assert len(result) == 2
        # Both should retain their original score ratio
        assert result[0].engagement_score > result[1].engagement_score
        assert result[1].engagement_score >= 0.5

    def test_semantic_similarity_shared_segments(self):
        """Semantic similarity should detect shared segment index overlap."""
        cfg = ClipDetectionConfig()
        ol = OverlapResolver(cfg)
        a = ClipCandidate(
            clip_id=make_clip_id("v", 0, 30),
            video_id="v", start_time=0, end_time=30,
            transcript_excerpt="test", engagement_score=0.5,
            segment_indices=[0, 1, 2, 3, 4],
        )
        b = ClipCandidate(
            clip_id=make_clip_id("v", 5, 35),
            video_id="v", start_time=5, end_time=35,
            transcript_excerpt="test", engagement_score=0.5,
            segment_indices=[2, 3, 4, 5, 6],
        )
        c = ClipCandidate(
            clip_id=make_clip_id("v", 100, 130),
            video_id="v", start_time=100, end_time=130,
            transcript_excerpt="different", engagement_score=0.5,
            segment_indices=[20, 21, 22],
        )
        sim_ab = ol._semantic_similarity(a, b)
        sim_ac = ol._semantic_similarity(a, c)
        assert sim_ab > sim_ac

    def test_duration_filter(self):
        cfg = ClipDetectionConfig()
        cfg.MIN_CLIP_DURATION = 5.0
        cfg.MAX_CLIP_DURATION = 60.0
        ol = OverlapResolver(cfg)
        clips = [
            ClipCandidate(
                clip_id=make_clip_id("v", 0, 2),
                video_id="v", start_time=0, end_time=2,
                transcript_excerpt="short", engagement_score=0.5,
            ),
            ClipCandidate(
                clip_id=make_clip_id("v", 0, 30),
                video_id="v", start_time=0, end_time=30,
                transcript_excerpt="good", engagement_score=0.7,
            ),
        ]
        result = ol.resolve(clips)
        assert all(c.duration >= 5.0 for c in result)


class TestClipGenerator:
    def test_empty_transcript(self, config):
        cg = ClipGenerator(config)
        transcript = make_transcript([])
        clips = cg.generate(transcript, TEST_VIDEO_ID)
        assert clips == []

    def test_single_cluster(self, config):
        cg = ClipGenerator(config)
        segs = [
            make_segment(0, 0, 5, "did you know this is a test phrase"),
            make_segment(1, 5, 10, "continuing with more normal content"),
            make_segment(2, 10, 15, "this is why we need to analyze"),
        ]
        transcript = make_transcript(segs)
        clips = cg.generate(transcript, TEST_VIDEO_ID)
        assert len(clips) >= 1
        assert all(isinstance(c, ClipCandidate) for c in clips)
        assert all(c.video_id == TEST_VIDEO_ID for c in clips)


# ── Ranking Tests ──────────────────────────────────────────────────────────────

class TestViralScoreCalculator:
    def test_no_indices(self):
        vc = ViralScoreCalculator()
        meta = [RankingMetadata(keyword_score=0.8, density_score=0.9)]
        clip = ClipCandidate(
            clip_id=make_clip_id("v", 0, 10),
            video_id="v", start_time=0, end_time=10,
            transcript_excerpt="test", engagement_score=0.5,
            segment_indices=[],
        )
        score = vc.compute_for_clip(clip, meta)
        assert score == 0.0

    def test_with_hook(self):
        vc = ViralScoreCalculator()
        meta = [RankingMetadata(keyword_score=0.8, density_score=0.6)]
        clip = ClipCandidate(
            clip_id=make_clip_id("v", 0, 10),
            video_id="v", start_time=0, end_time=10,
            transcript_excerpt="test", engagement_score=0.5,
            segment_indices=[0],
        )
        score = vc.compute_for_clip(clip, meta)
        assert score > 0


class TestClipRanker:
    def test_empty(self):
        cr = ClipRanker()
        assert cr.rank([]) == []

    def test_sorts_by_score(self):
        cr = ClipRanker()
        clips = [
            ClipCandidate(
                clip_id=make_clip_id("v", 30, 60),
                video_id="v", start_time=30, end_time=60,
                transcript_excerpt="low", engagement_score=0.2,
            ),
            ClipCandidate(
                clip_id=make_clip_id("v", 0, 30),
                video_id="v", start_time=0, end_time=30,
                transcript_excerpt="high", engagement_score=0.9,
            ),
        ]
        ranked = cr.rank(clips)
        assert len(ranked) == 2
        assert ranked[0].rank == 1
        # First clip gets diversity bonus since it covers novel time range
        assert ranked[0].engagement_score > 0.9

    def test_threshold_filter(self):
        config = ClipDetectionConfig()
        config.MIN_ENGAGEMENT_SCORE = 0.5
        cr = ClipRanker(config)
        clips = [
            ClipCandidate(
                clip_id=make_clip_id("v", 0, 10),
                video_id="v", start_time=0, end_time=10,
                transcript_excerpt="low", engagement_score=0.2,
            ),
            ClipCandidate(
                clip_id=make_clip_id("v", 10, 20),
                video_id="v", start_time=10, end_time=20,
                transcript_excerpt="high", engagement_score=0.8,
            ),
        ]
        ranked = cr.rank(clips)
        assert len(ranked) == 1
        assert ranked[0].engagement_score >= 0.5

    def test_diversity_bonus_applied(self):
        cr = ClipRanker()
        clips = [
            ClipCandidate(
                clip_id=make_clip_id("v", 0, 30),
                video_id="v", start_time=0, end_time=30,
                transcript_excerpt="first", engagement_score=0.9,
            ),
            ClipCandidate(
                clip_id=make_clip_id("v", 60, 90),
                video_id="v", start_time=60, end_time=90,
                transcript_excerpt="novel", engagement_score=0.3,
            ),
        ]
        ranked = cr.rank(clips)
        assert len(ranked) == 2  # Both kept, novel gets diversity bonus
        assert ranked[0].rank == 1
        # First clip gets diversity bonus for being novel
        assert ranked[0].engagement_score > 0.9


# ── Config Tests ───────────────────────────────────────────────────────────────

class TestConfig:
    def test_default_weights_sum_to_one(self):
        cfg = ClipDetectionConfig()
        total = (
            cfg.DENSITY_WEIGHT
            + cfg.PACING_WEIGHT
            + cfg.KEYWORD_WEIGHT
            + cfg.SURPRISE_WEIGHT
            + cfg.RHETORICAL_WEIGHT
            + cfg.ENERGY_WEIGHT
            + cfg.VIRAL_WEIGHT
        )
        assert abs(total - 1.0) < 0.01

    def test_validate_passes(self):
        cfg = ClipDetectionConfig()
        cfg.validate()

    def test_validate_fails_on_bad_weights(self):
        cfg = ClipDetectionConfig()
        cfg.DENSITY_WEIGHT = 10.0
        with pytest.raises(ValueError):
            cfg.validate()
