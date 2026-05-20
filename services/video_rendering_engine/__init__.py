"""
services/video_rendering_engine/

Production-grade rendering infrastructure for AI-assisted media editing.

Sub-modules:
  contracts     — Editable clip, render job, and export profile data contracts
  ffmpeg        — Composable filter graphs, command builder, pipeline presets
  subtitle      — ASS subtitle composition, styling, positioning, themes
  crop          — Crop strategies, smart framing abstraction, face-tracking prep
  profiles      — Export profile registry, platform-specific profiles
  rendering     — Render job orchestration, encoder abstraction, retry handling
  observability — Render-specific metrics collection, failure diagnostics
  storage       — Persistent artifact integration for render outputs
"""
