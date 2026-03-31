import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

# Add backend/ to sys.path so bare imports (e.g. `from vector_store import ...`) work
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def mock_vector_store():
    from vector_store import VectorStore

    return MagicMock(spec=VectorStore)


@pytest.fixture
def mock_anthropic_client():
    return MagicMock()


@pytest.fixture
def mock_config():
    return SimpleNamespace(
        ANTHROPIC_API_KEY="test-api-key",
        ANTHROPIC_MODEL="claude-test",
        EMBEDDING_MODEL="test-embedding-model",
        CHUNK_SIZE=800,
        CHUNK_OVERLAP=100,
        MAX_RESULTS=5,
        MAX_HISTORY=2,
        CHROMA_PATH="./test_chroma_db",
    )


@pytest.fixture
def mock_rag_system():
    """Pre-configured RAGSystem mock with sensible defaults for unit tests."""
    from rag_system import RAGSystem

    mock = MagicMock(spec=RAGSystem)
    mock.query.return_value = ("Test answer", [])
    mock.get_course_analytics.return_value = {
        "total_courses": 2,
        "course_titles": ["Course A", "Course B"],
    }
    mock.session_manager.create_session.return_value = "test-session-id"
    return mock
