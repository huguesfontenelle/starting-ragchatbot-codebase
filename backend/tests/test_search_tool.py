from unittest.mock import MagicMock, call

import pytest
from search_tools import CourseSearchTool
from vector_store import SearchResults


def make_results(documents=None, metadata=None, distances=None):
    return SearchResults(
        documents=documents or [],
        metadata=metadata or [],
        distances=distances or [],
    )


@pytest.fixture
def tool(mock_vector_store):
    return CourseSearchTool(mock_vector_store)


class TestCourseSearchToolExecute:

    def test_execute_returns_error_message(self, tool, mock_vector_store):
        mock_vector_store.search.return_value = SearchResults.empty("db error")
        result = tool.execute(query="test query")
        assert result == "db error"

    def test_execute_no_results_no_filter(self, tool, mock_vector_store):
        mock_vector_store.search.return_value = make_results()
        result = tool.execute(query="test query")
        assert result == "No relevant content found."

    def test_execute_no_results_with_course(self, tool, mock_vector_store):
        mock_vector_store.search.return_value = make_results()
        result = tool.execute(query="test query", course_name="Python")
        assert result == "No relevant content found in course 'Python'."

    def test_execute_no_results_with_lesson(self, tool, mock_vector_store):
        mock_vector_store.search.return_value = make_results()
        result = tool.execute(query="test query", lesson_number=2)
        assert result == "No relevant content found in lesson 2."

    def test_execute_formats_results(self, tool, mock_vector_store):
        mock_vector_store.search.return_value = make_results(
            documents=["chunk text"],
            metadata=[{"course_title": "Py", "lesson_number": 1}],
            distances=[0.1],
        )
        mock_vector_store.get_lesson_link.return_value = None
        result = tool.execute(query="test query")
        assert "[Py - Lesson 1]" in result
        assert "chunk text" in result

    def test_execute_no_lesson_in_metadata(self, tool, mock_vector_store):
        mock_vector_store.search.return_value = make_results(
            documents=["chunk text"],
            metadata=[{"course_title": "Py", "lesson_number": None}],
            distances=[0.1],
        )
        result = tool.execute(query="test query")
        assert "[Py]" in result
        assert "Lesson" not in result

    def test_execute_passes_course_filter(self, tool, mock_vector_store):
        mock_vector_store.search.return_value = make_results()
        tool.execute(query="test query", course_name="Python")
        mock_vector_store.search.assert_called_once_with(
            query="test query", course_name="Python", lesson_number=None
        )

    def test_execute_passes_lesson_filter(self, tool, mock_vector_store):
        mock_vector_store.search.return_value = make_results()
        tool.execute(query="test query", lesson_number=3)
        mock_vector_store.search.assert_called_once_with(
            query="test query", course_name=None, lesson_number=3
        )

    def test_execute_stores_sources(self, tool, mock_vector_store):
        mock_vector_store.search.return_value = make_results(
            documents=["chunk text"],
            metadata=[{"course_title": "Py", "lesson_number": 1}],
            distances=[0.1],
        )
        mock_vector_store.get_lesson_link.return_value = "https://example.com/lesson/1"
        tool.execute(query="test query")
        assert len(tool.last_sources) == 1
        assert tool.last_sources[0]["label"] == "Py - Lesson 1"
        assert tool.last_sources[0]["url"] == "https://example.com/lesson/1"
