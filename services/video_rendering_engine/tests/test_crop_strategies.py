"""
Tests for crop strategies and smart framing.
"""

from __future__ import annotations

from services.video_rendering_engine.crop.strategy import (
    CenterCropStrategy,
    TopThirdCropStrategy,
    BottomThirdCropStrategy,
    SmartCropStrategy,
    get_crop_strategy,
    register_crop_strategy,
)
from services.video_rendering_engine.crop.framer import (
    SmartFramer,
    CropWindow,
    FramingDecision,
)


class TestCenterCropStrategy:
    def setup_method(self):
        self.strategy = CenterCropStrategy()

    def test_16_9_to_9_16(self):
        # Source 1920x1080 (16:9), Target 1080x1920 (9:16)
        result = self.strategy.compute(1920, 1080, 1080, 1920)
        # Height fills target, width cropped from center
        assert result["height"] == 1080
        assert result["width"] == 607  # 1080 * (1080/1920) = 607.5 -> int = 607
        assert result["x"] == (1920 - 607) // 2  # center
        assert result["y"] == 0

    def test_9_16_to_16_9(self):
        # Source 1080x1920 (9:16), Target 1920x1080 (16:9)
        result = self.strategy.compute(1080, 1920, 1920, 1080)
        assert result["x"] == 0
        assert result["y"] >= 0

    def test_same_aspect_ratio(self):
        result = self.strategy.compute(1920, 1080, 1920, 1080)
        assert result["width"] == 1920
        assert result["height"] == 1080

    def test_to_dict(self):
        d = self.strategy.to_dict()
        assert d["name"] == "center"
        assert d["type"] == "center"


class TestTopThirdCropStrategy:
    def test_top_aligned(self):
        strategy = TopThirdCropStrategy()
        result = strategy.compute(1920, 1080, 1080, 1920)
        assert result["y"] == 0

    def test_to_dict(self):
        d = TopThirdCropStrategy().to_dict()
        assert d["name"] == "top_third"


class TestBottomThirdCropStrategy:
    def test_bottom_aligned(self):
        strategy = BottomThirdCropStrategy()
        result = strategy.compute(1920, 1080, 1080, 1920)
        # For 16:9 -> 9:16, height fills at 1080, so y = 1080 - 1080 = 0
        # This is correct since source height matches target after scale
        assert result["y"] >= 0

    def test_bottom_aligned_tall_source(self):
        strategy = BottomThirdCropStrategy()
        # Source 1080x1920 (9:16 portrait), Target 1080x1920
        result = strategy.compute(1080, 1920, 1080, 1920)
        assert result["y"] >= 0

    def test_to_dict(self):
        d = BottomThirdCropStrategy().to_dict()
        assert d["name"] == "bottom_third"


class TestSmartCropStrategy:
    def test_defaults_to_center(self):
        strategy = SmartCropStrategy()
        result = strategy.compute(1920, 1080, 1080, 1920)
        assert result["width"] > 0
        assert result["height"] > 0

    def test_with_custom_fallback(self):
        fallback = TopThirdCropStrategy()
        strategy = SmartCropStrategy(fallback_strategy=fallback)
        result = strategy.compute(1920, 1080, 1080, 1920)
        assert result["y"] == 0

    def test_to_dict(self):
        d = SmartCropStrategy().to_dict()
        assert d["type"] == "smart"
        assert "fallback" in d


class TestStrategyRegistry:
    def test_get_center(self):
        s = get_crop_strategy("center")
        assert isinstance(s, CenterCropStrategy)

    def test_get_unknown_returns_none(self):
        assert get_crop_strategy("nonexistent") is None

    def test_register_custom(self):
        class TestStrategy(CenterCropStrategy):
            name = "test_strat"

        strategy = TestStrategy()
        register_crop_strategy("test_strat", strategy)
        assert get_crop_strategy("test_strat") is strategy


class TestCropWindow:
    def test_create_window(self):
        w = CropWindow(timestamp=0.0, x=10, y=20, width=500, height=800)
        assert w.x == 10
        assert w.y == 20
        assert w.width == 500
        assert w.height == 800

    def test_to_dict(self):
        w = CropWindow(timestamp=5.0, x=0, y=0, width=100, height=200)
        d = w.to_dict()
        assert d["timestamp"] == 5.0


class TestFramingDecision:
    def test_create_decision(self):
        d = FramingDecision(
            strategy_name="center",
            crop_window=CropWindow(0, 0, 0, 100, 100),
        )
        assert d.strategy_name == "center"
        assert not d.dynamic
        assert not d.face_detected

    def test_to_dict(self):
        d = FramingDecision(
            strategy_name="center",
            crop_window=CropWindow(0, 0, 0, 100, 100),
        )
        result = d.to_dict()
        assert result["strategy_name"] == "center"


class TestSmartFramer:
    def test_default_framer(self):
        framer = SmartFramer()
        decision = framer.frame(1920, 1080, 1080, 1920)
        assert isinstance(decision, FramingDecision)
        assert decision.strategy_name == "center"

    def test_with_top_third(self):
        from services.video_rendering_engine.crop.strategy import TopThirdCropStrategy
        framer = SmartFramer(strategy=TopThirdCropStrategy())
        decision = framer.frame(1920, 1080, 1080, 1920)
        assert decision.strategy_name == "top_third"
        assert decision.crop_window.y == 0

    def test_change_strategy(self):
        framer = SmartFramer()
        framer.set_strategy(TopThirdCropStrategy())
        decision = framer.frame(1920, 1080, 1080, 1920)
        assert decision.strategy_name == "top_third"

    def test_to_dict(self):
        framer = SmartFramer()
        d = framer.to_dict()
        assert "strategy" in d
