"""
Tests for the Celery application factory.
"""

from __future__ import annotations

from orchestration.celery_app import create_celery_app


class TestCeleryApp:
    """Verify the Celery application is correctly configured."""

    def test_create_app_defaults(self):
        app = create_celery_app()
        assert app.main == "studio_horizon"
        assert app.conf.task_acks_late is True
        assert app.conf.task_reject_on_worker_lost is True
        assert app.conf.task_serializer == "json"
        assert app.conf.result_serializer == "json"
        assert app.conf.task_track_started is True

    def test_create_app_custom_name(self):
        app = create_celery_app(name="custom_horizon")
        assert app.main == "custom_horizon"

    def test_create_app_custom_broker(self):
        app = create_celery_app(
            broker_url="redis://custom:6379/0",
            result_backend="redis://custom:6379/1",
        )
        assert app.conf.broker_url == "redis://custom:6379/0"
        assert app.conf.result_backend == "redis://custom:6379/1"

    def test_task_queues_defined(self):
        app = create_celery_app()
        queues = app.conf.task_queues
        queue_names = [q.name for q in queues]

        assert "horizon.acquisition" in queue_names
        assert "horizon.normalization" in queue_names
        assert "horizon.transcription" in queue_names
        assert "horizon.clip_detection" in queue_names
        assert "horizon.rendering" in queue_names
        assert "horizon.export" in queue_names
        assert "horizon.default" in queue_names

    def test_task_routes(self):
        app = create_celery_app()
        routes = app.conf.task_routes

        assert "orchestration.tasks.acquisition.*" in routes
        assert "orchestration.tasks.transcription.*" in routes
        assert "orchestration.tasks.clip_detection.*" in routes
        assert "orchestration.tasks.rendering.*" in routes
        assert "orchestration.tasks.export.*" in routes
        assert "orchestration.tasks.normalization.*" in routes

    def test_task_time_limits(self):
        app = create_celery_app()
        assert app.conf.task_soft_time_limit > 0
        assert app.conf.task_time_limit > 0
        assert app.conf.task_time_limit > app.conf.task_soft_time_limit
