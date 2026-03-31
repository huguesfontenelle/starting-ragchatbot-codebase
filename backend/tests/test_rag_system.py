from unittest.mock import MagicMock, call, patch

import pytest

# ---------------------------------------------------------------------------
# Fixture: full RAGSystem with all external deps patched
# ---------------------------------------------------------------------------


@pytest.fixture
def rag_setup(mock_config):
    with (
        patch("rag_system.VectorStore"),
        patch("rag_system.DocumentProcessor"),
        patch("rag_system.AIGenerator") as MockAIGenerator,
        patch("rag_system.SessionManager") as MockSessionManager,
        patch("rag_system.ToolManager") as MockToolManager,
        patch("rag_system.CourseSearchTool"),
    ):

        # Configure ai_generator mock instance
        mock_ai = MagicMock()
        mock_ai.generate_response.return_value = "Generated response"
        MockAIGenerator.return_value = mock_ai

        # Configure session_manager mock instance
        mock_sm = MagicMock()
        mock_sm.get_conversation_history.return_value = None
        MockSessionManager.return_value = mock_sm

        # Configure tool_manager mock instance
        mock_tm = MagicMock()
        mock_tm.get_tool_definitions.return_value = [{"name": "search_course_content"}]
        mock_tm.get_last_sources.return_value = ["source1", "source2"]
        MockToolManager.return_value = mock_tm

        from rag_system import RAGSystem

        system = RAGSystem(mock_config)

        yield system, mock_ai, mock_sm, mock_tm


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestRAGSystemQuery:

    def test_query_returns_response_and_sources(self, rag_setup):
        system, _, _, _ = rag_setup
        result = system.query("what is Python?")
        assert isinstance(result, tuple)
        assert len(result) == 2
        response, sources = result
        assert isinstance(response, str)
        assert isinstance(sources, list)

    def test_query_passes_tools_to_ai_generator(self, rag_setup):
        system, mock_ai, _, mock_tm = rag_setup
        system.query("what is Python?")
        call_kwargs = mock_ai.generate_response.call_args[1]
        assert "tools" in call_kwargs
        assert len(call_kwargs["tools"]) > 0

    def test_query_with_session_fetches_history(self, rag_setup):
        system, _, mock_sm, _ = rag_setup
        system.query("what is Python?", session_id="session-1")
        mock_sm.get_conversation_history.assert_called_once_with("session-1")

    def test_query_without_session_no_history(self, rag_setup):
        system, _, mock_sm, _ = rag_setup
        system.query("what is Python?", session_id=None)
        mock_sm.get_conversation_history.assert_not_called()

    def test_query_updates_session_history(self, rag_setup):
        system, mock_ai, mock_sm, _ = rag_setup
        mock_ai.generate_response.return_value = "The answer"
        system.query("what is Python?", session_id="session-1")
        mock_sm.add_exchange.assert_called_once_with(
            "session-1", "what is Python?", "The answer"
        )

    def test_query_resets_sources_after_retrieval(self, rag_setup):
        system, _, _, mock_tm = rag_setup
        system.query("what is Python?")
        mock_tm.reset_sources.assert_called_once()

    def test_query_sources_come_from_tool_manager(self, rag_setup):
        system, _, _, mock_tm = rag_setup
        mock_tm.get_last_sources.return_value = [
            {"label": "Course A", "url": "http://a.com"}
        ]
        _, sources = system.query("what is Python?")
        assert sources == [{"label": "Course A", "url": "http://a.com"}]
