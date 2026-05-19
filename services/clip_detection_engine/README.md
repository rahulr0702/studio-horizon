# clip_detection_engine

Automatically identifies high-engagement short-form clip candidates from long-form videos.

## Architecture

```
entrypoint.py          ← Public API (import this)
├── scoring/           ← Per-segment scoring analyzers
│   ├── silence_detector.py
│   ├── density_analyzer.py
│   ├── keyword_scorer.py
│   ├── pacing_analyzer.py
│   ├── energy_analyzer.py
│   └── engagement_scorer.py
├── segmentation/      ← Clip generation from scored segments
│   ├── clip_generator.py
│   ├── timestamp_merger.py
│   └── overlap_resolver.py
├── ranking/           ← Ranking and viral scoring
│   ├── clip_ranker.py
│   └── viral_score.py
├── contracts/         ← Pydantic contracts
├── utils/             ← Time utilities
└── config.py          ← All configurable thresholds
```

## Usage

```python
from services.clip_detection_engine.entrypoint import detect_clips

result = detect_clips(media_obj, transcript_result)

if result.success:
    collection = result.result
    for clip in collection.top_clips(5):
        print(f"#{clip.rank}: {clip.start_time:.1f}s-{clip.end_time:.1f}s  score={clip.engagement_score:.3f}")
else:
    print(f"Failed: {result.error}")
```

## Scoring Weights

| Component  | Default Weight | Description                          |
|-----------|---------------|--------------------------------------|
| Density   | 0.25          | Words-per-second information density |
| Pacing    | 0.15          | Speech rate variance                 |
| Keyword   | 0.30          | Hook phrase detection                |
| Energy    | 0.20          | Composite density + pacing + keyword |
| Viral     | 0.10          | Viral potential boost                |

All weights are configurable via environment variables.

## Configuration

All thresholds are set via `HORIZON_*` environment variables.
See `config.py` for the full list with defaults.
