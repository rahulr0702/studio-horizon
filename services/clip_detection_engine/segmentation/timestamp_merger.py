"""
segmentation/timestamp_merger.py

Merges adjacent transcript segments into coherent clip regions based on
score thresholds and proximity. Splits large clusters to enable granular
candidate generation.

Strategy:
  1. Mark segments as "includable" if score >= INCLUDABLE_SCORE_THRESHOLD.
  2. Merge consecutive includable segments into clusters.
  3. Allow small gaps up to MAX_MERGE_GAP_SECONDS within a cluster.
  4. Split clusters larger than MAX_SEGMENTS_PER_CLUSTER into sub-clusters.
  5. Expand clusters with neighboring segments within merge threshold.
"""

from __future__ import annotations

from typing import List, Tuple

from ..config import ClipDetectionConfig, default_config
from ..logging_config import get_logger

logger = get_logger("timestamp_merger")


class TimestampMerger:
    """Merges scored segments into clip regions with cluster splitting."""

    def __init__(self, config: ClipDetectionConfig = default_config) -> None:
        self.config = config

    def merge(
        self,
        segment_timings: List[Tuple[float, float]],
        scores: List[float],
        segment_indices: List[int],
    ) -> List[List[int]]:
        """
        Merge segments into clusters, splitting large clusters.

        Args:
            segment_timings: List of (start, end) tuples.
            scores:          Engagement scores per segment.
            segment_indices: Original index positions.

        Returns:
            List of clusters, each cluster is a list of original segment indices.
        """
        n = len(segment_timings)
        if n == 0:
            return []

        include_threshold = self.config.INCLUDABLE_SCORE_THRESHOLD
        merge_threshold = self.config.MERGE_SCORE_THRESHOLD
        max_gap = self.config.MAX_MERGE_GAP_SECONDS
        max_seg_per_cluster = self.config.MAX_SEGMENTS_PER_CLUSTER
        explore_mode = self.config.EXPLORE_MODE

        # In explore mode, include more segments
        effective_include = include_threshold * (0.6 if explore_mode else 1.0)
        effective_merge = merge_threshold * (0.7 if explore_mode else 1.0)

        includable = [
            i for i in range(n)
            if scores[i] >= effective_include
        ]

        # Log why segments were excluded
        excluded = [
            i for i in range(n) if scores[i] < effective_include
        ]
        if excluded:
            logger.debug(
                f"Excluded {len(excluded)}/{n} segments below include threshold "
                f"({effective_include:.3f}): max score among excluded = "
                f"{max([scores[i] for i in excluded]):.3f}",
                extra={"stage": "merger_exclusion"},
            )

        if not includable:
            logger.info(
                f"No segments met includable threshold ({effective_include:.3f})",
                extra={"stage": "timestamp_merging"},
            )
            return []

        raw_clusters = self._build_clusters(
            includable, segment_timings, scores, max_gap, effective_merge
        )

        # Split large clusters
        split_clusters = []
        for cluster in raw_clusters:
            if len(cluster) > max_seg_per_cluster:
                sub_clusters = self._split_cluster(
                    cluster, max_seg_per_cluster, segment_timings
                )
                split_clusters.extend(sub_clusters)
                logger.debug(
                    f"Split cluster of {len(cluster)} segments into "
                    f"{len(sub_clusters)} sub-clusters",
                    extra={"stage": "merger_split"},
                )
            else:
                split_clusters.append(cluster)

        expanded = self._expand_clusters(
            split_clusters, segment_timings, scores, n
        )

        result = [
            [segment_indices[idx] for idx in cluster]
            for cluster in expanded
        ]

        logger.info(
            f"Merged into {len(result)} clusters (from {len(raw_clusters)} raw, "
            f"split from {len(split_clusters)}) of {n} segments",
            extra={"stage": "timestamp_merging"},
        )

        return result

    def _build_clusters(
        self,
        includable: List[int],
        timings: List[Tuple[float, float]],
        scores: List[float],
        max_gap: float,
        merge_threshold: float,
    ) -> List[List[int]]:
        """Build initial clusters from includable segments."""
        clusters = []
        current = [includable[0]]

        for i in includable[1:]:
            prev_end = timings[current[-1]][1]
            curr_start = timings[i][0]
            gap = curr_start - prev_end

            prev_score = scores[current[-1]]
            curr_score = scores[i]

            if gap <= max_gap and (curr_score >= merge_threshold or prev_score >= merge_threshold):
                current.append(i)
            else:
                clusters.append(current)
                current = [i]

        if current:
            clusters.append(current)

        # Log merge decisions
        if len(clusters) > 1:
            for idx, c in enumerate(clusters):
                if len(c) > 1:
                    cluster_dur = timings[c[-1]][1] - timings[c[0]][0]
                    cluster_scores = [scores[seg] for seg in c]
                    logger.debug(
                        f"Cluster {idx}: {len(c)} segs, "
                        f"duration={cluster_dur:.1f}s, "
                        f"scores=[{min(cluster_scores):.3f}-{max(cluster_scores):.3f}]",
                        extra={"stage": "merger_cluster"},
                    )

        return clusters

    def _split_cluster(
        self,
        cluster: List[int],
        max_segments: int,
        timings: List[Tuple[float, float]],
    ) -> List[List[int]]:
        """
        Split a large cluster into roughly equal sub-clusters of at most max_segments.
        Splits at natural gap boundaries where possible.
        """
        if len(cluster) <= max_segments:
            return [cluster]

        sub_clusters = []
        i = 0
        while i < len(cluster):
            end = min(i + max_segments, len(cluster))
            # Try to split at the largest gap within the sub-cluster boundary
            if end < len(cluster):
                best_split = end
                best_gap = -1
                for j in range(i + 1, end):
                    gap = timings[cluster[j]][0] - timings[cluster[j - 1]][1]
                    if gap > best_gap:
                        best_gap = gap
                        best_split = j
                sub_clusters.append(cluster[i:best_split])
                i = best_split
            else:
                sub_clusters.append(cluster[i:end])
                i = end

        return sub_clusters

    def _expand_clusters(
        self,
        clusters: List[List[int]],
        timings: List[Tuple[float, float]],
        scores: List[float],
        n: int,
    ) -> List[List[int]]:
        """Gently expand clusters to include bordering segments with positive scores."""
        expanded = []
        for cluster in clusters:
            cluster_set = set(cluster)
            start_idx = cluster[0]
            end_idx = cluster[-1]

            max_dur = self.config.MAX_CLIP_DURATION

            # Expand left (more permissive in explore mode)
            while start_idx > 0 and scores[start_idx - 1] > 0:
                candidate_gap = timings[start_idx][0] - timings[start_idx - 1][1]
                candidate_dur = timings[end_idx][1] - timings[start_idx - 1][0]
                if candidate_gap <= self.config.MAX_MERGE_GAP_SECONDS and candidate_dur <= max_dur:
                    start_idx -= 1
                    cluster_set.add(start_idx)
                else:
                    break

            # Expand right
            while end_idx < n - 1 and scores[end_idx + 1] > 0:
                candidate_gap = timings[end_idx][1] - timings[end_idx + 1][0]
                candidate_dur = timings[end_idx + 1][1] - timings[start_idx][0]
                if candidate_gap <= self.config.MAX_MERGE_GAP_SECONDS and candidate_dur <= max_dur:
                    end_idx += 1
                    cluster_set.add(end_idx)
                else:
                    break

            sorted_indices = sorted(cluster_set)
            valid_indices = [
                i for i in sorted_indices
                if timings[i][1] - timings[sorted_indices[0]][0] <= max_dur
            ]
            if valid_indices:
                expanded.append(valid_indices)

        return expanded
