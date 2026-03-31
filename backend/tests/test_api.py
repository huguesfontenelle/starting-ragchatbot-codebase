"""
API endpoint tests for the FastAPI application.

app.py mounts static files from ../frontend at module-import time, which
doesn't exist in the test environment. We work around this by patching
fastapi.staticfiles.StaticFiles with a lightweight ASGI stub before
importing the app module, and by patching rag_system.RAGSystem so no real
vector-store or Anthropic client is initialised.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unittest.mock import MagicMock, patch
import pytest
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# Minimal ASGI stub that stands in for StaticFiles
# ---------------------------------------------------------------------------

class _StubStaticFiles:
    """Accepts any constructor arguments and returns 404 for all requests."""

    def __init__(self, *args, **kwargs):
        pass

    async def __call__(self, scope, receive, send):
        from starlette.responses import Response
        await Response(status_code=404)(scope, receive, send)


# ---------------------------------------------------------------------------
# Module-level import of app with external deps patched
# ---------------------------------------------------------------------------

_mock_rag_instance = MagicMock()

with patch("fastapi.staticfiles.StaticFiles", _StubStaticFiles), \
     patch("rag_system.RAGSystem", return_value=_mock_rag_instance):
    import app as app_module  # noqa: E402

_test_client = TestClient(app_module.app, raise_server_exceptions=False)


# ---------------------------------------------------------------------------
# Per-test reset so side-effects don't bleed between tests
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _reset_rag_mock():
    _mock_rag_instance.reset_mock()
    _mock_rag_instance.query.return_value = ("Test answer", [{"label": "Source A"}])
    _mock_rag_instance.get_course_analytics.return_value = {
        "total_courses": 2,
        "course_titles": ["Course A", "Course B"],
    }
    _mock_rag_instance.session_manager.create_session.return_value = "new-session-id"
    yield


# ---------------------------------------------------------------------------
# /api/query
# ---------------------------------------------------------------------------

class TestQueryEndpoint:

    def test_returns_200_with_required_fields(self):
        response = _test_client.post("/api/query", json={"query": "What is Python?"})
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert "sources" in data
        assert "session_id" in data

    def test_provided_session_id_is_preserved(self):
        response = _test_client.post(
            "/api/query", json={"query": "Hello", "session_id": "existing-session"}
        )
        assert response.status_code == 200
        assert response.json()["session_id"] == "existing-session"

    def test_missing_session_id_creates_new_one(self):
        response = _test_client.post("/api/query", json={"query": "Hello"})
        assert response.status_code == 200
        assert response.json()["session_id"] == "new-session-id"
        _mock_rag_instance.session_manager.create_session.assert_called_once()

    def test_rag_query_called_with_correct_args(self):
        _test_client.post(
            "/api/query", json={"query": "Tell me about loops", "session_id": "s1"}
        )
        _mock_rag_instance.query.assert_called_once_with("Tell me about loops", "s1")

    def test_answer_and_sources_come_from_rag(self):
        _mock_rag_instance.query.return_value = (
            "Loops repeat code",
            [{"label": "Python 101", "url": "http://example.com"}],
        )
        response = _test_client.post("/api/query", json={"query": "loops"})
        data = response.json()
        assert data["answer"] == "Loops repeat code"
        assert data["sources"] == [{"label": "Python 101", "url": "http://example.com"}]

    def test_missing_query_field_returns_422(self):
        response = _test_client.post("/api/query", json={})
        assert response.status_code == 422

    def test_non_json_body_returns_422(self):
        response = _test_client.post(
            "/api/query", content="not json", headers={"Content-Type": "application/json"}
        )
        assert response.status_code == 422

    def test_rag_exception_returns_500(self):
        _mock_rag_instance.query.side_effect = RuntimeError("vector DB unavailable")
        response = _test_client.post("/api/query", json={"query": "Hello"})
        assert response.status_code == 500

    def test_500_detail_contains_error_message(self):
        _mock_rag_instance.query.side_effect = RuntimeError("vector DB unavailable")
        response = _test_client.post("/api/query", json={"query": "Hello"})
        assert "vector DB unavailable" in response.json()["detail"]


# ---------------------------------------------------------------------------
# /api/courses
# ---------------------------------------------------------------------------

class TestCoursesEndpoint:

    def test_returns_200_with_required_fields(self):
        response = _test_client.get("/api/courses")
        assert response.status_code == 200
        data = response.json()
        assert "total_courses" in data
        assert "course_titles" in data

    def test_returns_correct_counts(self):
        _mock_rag_instance.get_course_analytics.return_value = {
            "total_courses": 3,
            "course_titles": ["A", "B", "C"],
        }
        response = _test_client.get("/api/courses")
        data = response.json()
        assert data["total_courses"] == 3
        assert data["course_titles"] == ["A", "B", "C"]

    def test_empty_courses(self):
        _mock_rag_instance.get_course_analytics.return_value = {
            "total_courses": 0,
            "course_titles": [],
        }
        response = _test_client.get("/api/courses")
        data = response.json()
        assert data["total_courses"] == 0
        assert data["course_titles"] == []

    def test_analytics_exception_returns_500(self):
        _mock_rag_instance.get_course_analytics.side_effect = RuntimeError("DB error")
        response = _test_client.get("/api/courses")
        assert response.status_code == 500


# ---------------------------------------------------------------------------
# /api/sessions/{session_id}
# ---------------------------------------------------------------------------

class TestDeleteSessionEndpoint:

    def test_delete_returns_200(self):
        response = _test_client.delete("/api/sessions/sess-abc")
        assert response.status_code == 200

    def test_delete_returns_ok_status(self):
        response = _test_client.delete("/api/sessions/sess-abc")
        assert response.json() == {"status": "ok"}

    def test_delete_calls_clear_session_with_correct_id(self):
        _test_client.delete("/api/sessions/my-special-session")
        _mock_rag_instance.session_manager.clear_session.assert_called_once_with(
            "my-special-session"
        )
