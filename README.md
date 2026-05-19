# `video_acquisition` — Studio Horizon

Media ingestion module. The entry point for all video content in the platform.

---

## Responsibilities

| Stage | What happens |
|---|---|
| 1. URL Validation | Classifies and normalises the source URL |
| 2. Download | yt-dlp download with exponential-backoff retries |
| 3. Integrity Check | ffprobe validates streams and container |
| 4. Metadata Extraction | Resolution, FPS, codecs, duration |
| 5. Normalisation | Re-encodes to H.264/AAC/MP4 if needed |
| 6. Audio Extraction | WAV track for transcription_engine (16kHz mono) |
| 7. Thumbnail | JPEG keyframe for UI preview |
| 8. Contract Assembly | Returns `MediaObject` to caller |

---

## Quick Start

```python
from services.video_acquisition import acquire_from_youtube, acquire_from_local, MediaStatus
from pathlib import Path

# From YouTube
result = acquire_from_youtube("https://youtu.be/dQw4w9WgXcQ")

if result.status == MediaStatus.READY:
    print(result.local_video_path)  # /path/to/normalised.mp4
    print(result.fps)               # 30.0
    print(result.duration_seconds)  # 212.0
    print(result.to_pipeline_dict())  # safe JSON dict for IPC
else:
    print(f"Failed: {result.error_message}")

# From local file
result = acquire_from_local(Path("/uploads/podcast.mp4"), title="Episode 42")
```

---

## Module Structure

```
video_acquisition/
│
├── contracts/
│   └── media_contracts.py      # MediaObject, VideoInfo, AudioInfo, Resolution
│
├── downloader/
│   └── youtube_downloader.py   # yt-dlp wrapper with retry + staging
│
├── exceptions/
│   └── acquisition_errors.py   # Typed exception hierarchy
│
├── metadata/
│   ├── extractor.py            # ffprobe → typed structs
│   └── thumbnail_handler.py    # FFmpeg thumbnail extraction
│
├── normalizers/
│   └── media_normalizer.py     # H.264/AAC/MP4 normalisation + audio extraction
│
├── temp_manager/
│   └── file_tracker.py         # Temp file lifecycle + cleanup
│
├── validators/
│   ├── url_validator.py        # URL classification, YouTube ID extraction
│   └── media_validator.py      # Post-download integrity checks
│
├── tests/
│   └── test_video_acquisition.py
│
├── config.py                   # All env-var-backed runtime config
├── entrypoint.py               # Public API — import from here only
├── logging_config.py           # Structured JSON/human logging
└── requirements.txt
```

---

## Output Contract — `MediaObject`

```python
MediaObject(
    video_id       = "550e8400-...",          # UUID
    source_type    = "youtube",
    source_url     = "https://youtube.com/watch?v=...",
    title          = "My Video",
    duration_seconds = 212.5,

    video = VideoInfo(
        codec      = "h264",
        fps        = 30.0,
        resolution = Resolution(width=1920, height=1080),
        bitrate_kbps = 4000,
    ),
    audio = AudioInfo(
        codec       = "aac",
        channels    = 2,
        sample_rate = 44100,
    ),

    local_video_path  = "/storage/media/<id>_normalised.mp4",
    local_audio_path  = "/storage/audio/<id>.wav",     # 16kHz mono WAV for Whisper
    thumbnail_path    = "/storage/thumbnails/<id>.jpg",

    status            = "ready",              # or "failed"
    error_message     = None,
    was_normalized    = True,
    download_duration_seconds = 14.3,
)
```

Downstream modules consume `MediaObject` — they should never import internal submodules.

---

## Configuration (Environment Variables)

| Variable | Default | Description |
|---|---|---|
| `HORIZON_STORAGE_BASE` | `$TMPDIR/studiohorizon` | Root storage directory |
| `HORIZON_DOWNLOAD_TIMEOUT` | `300` | Per-attempt timeout (seconds) |
| `HORIZON_DOWNLOAD_MAX_RETRIES` | `3` | Total download attempts |
| `HORIZON_DOWNLOAD_RETRY_DELAY` | `2.0` | Initial retry delay (seconds) |
| `HORIZON_DOWNLOAD_RETRY_BACKOFF` | `2.0` | Exponential backoff multiplier |
| `HORIZON_YTDLP_FORMAT` | `bestvideo[height<=1080]+bestaudio` | yt-dlp format selector |
| `HORIZON_NORMALIZE_FPS` | `0` | Target FPS (0 = preserve) |
| `HORIZON_NORMALIZE_SAMPLE_RATE` | `44100` | Audio sample rate |
| `HORIZON_NORMALIZE_CHANNELS` | `2` | Audio channels |
| `HORIZON_MIN_FREE_DISK_BYTES` | `2147483648` | Minimum free disk (2 GB) |
| `HORIZON_FFMPEG_BIN` | `ffmpeg` | FFmpeg binary path |
| `HORIZON_FFPROBE_BIN` | `ffprobe` | ffprobe binary path |
| `LOG_LEVEL` | `INFO` | Logging level |
| `LOG_FORMAT` | `human` (dev) / `json` (prod) | Log format |
| `APP_ENV` | `development` | `production` enables JSON logs |

---

## System Requirements

- **Python** 3.10+
- **FFmpeg** 6.0+ (must be on PATH, or set `HORIZON_FFMPEG_BIN`)
- **yt-dlp** (installed via pip)

Install FFmpeg:
- macOS: `brew install ffmpeg`
- Ubuntu: `sudo apt install ffmpeg`
- Windows: https://ffmpeg.org/download.html

---

## Running Tests

```bash
pip install -r requirements.txt
pytest services/video_acquisition/tests/ -v --cov=services.video_acquisition
```

---

## Failure Handling

| Error | Recovery | Behaviour |
|---|---|---|
| Invalid URL | No | Returns FAILED MediaObject immediately |
| Private video | No | Returns FAILED MediaObject immediately |
| Network error | Yes | Retries with backoff |
| Download timeout | Yes | Retries with backoff |
| Partial download | Yes | Retries (yt-dlp resumes) |
| Disk full | No | Returns FAILED MediaObject |
| FFmpeg failure | No | Returns FAILED MediaObject |
| Corrupt media | No | Returns FAILED MediaObject |
| Thumbnail failure | N/A | Non-fatal — MediaObject is still READY |
| Audio extraction failure | N/A | Non-fatal — downstream handles gracefully |

---

## Downstream Integration

```python
# transcription_engine consumes:
media.local_audio_path   # 16kHz mono WAV, ready for Whisper

# scene_analysis_engine consumes:
media.local_video_path   # normalised H.264 MP4
media.fps                # accurate frame rate
media.duration_seconds

# clip_detection_engine consumes:
media.to_pipeline_dict()  # full serialised contract

# export_engine consumes:
media.local_video_path
media.video.resolution
media.video.codec
```

---

## Design Decisions

**Why not async?**
The bottleneck is yt-dlp and FFmpeg — both are subprocess-based and I/O-bound. Python's `subprocess.run` with `timeout` is deterministic and easier to debug than `asyncio.create_subprocess_exec`. Async will be added as an opt-in mode in Phase 2 (batch processing).

**Why atomic staging for downloads?**
Partial files in the output directory break downstream modules. Staging in `.stage_<id>/` ensures the output directory only ever contains complete files.

**Why re-probe after normalisation?**
FFmpeg may adjust FPS or bitrate slightly during transcoding. Re-probing ensures the MediaObject reflects actual file properties.

**Why WAV (not AAC) for audio extraction?**
faster-whisper and most ASR models prefer uncompressed 16kHz mono WAV. Avoiding lossy decode → encode preserves speech quality.
