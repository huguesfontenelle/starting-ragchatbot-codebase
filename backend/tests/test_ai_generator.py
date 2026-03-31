import pytest
from unittest.mock import MagicMock, patch, call

from ai_generator import AIGenerator


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_text_response(text="Answer"):
    content = MagicMock()
    content.type = "text"
    content.text = text
    response = MagicMock()
    response.stop_reason = "end_turn"
    response.content = [content]
    return response


def make_tool_use_response(tool_name="search_course_content", tool_input=None, tool_id="tu_123"):
    if tool_input is None:
        tool_input = {"query": "X"}
    block = MagicMock()
    block.type = "tool_use"
    block.name = tool_name
    block.input = tool_input
    block.id = tool_id
    response = MagicMock()
    response.stop_reason = "tool_use"
    response.content = [block]
    return response


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_tool_manager():
    tm = MagicMock()
    tm.execute_tool.return_value = "search result"
    return tm


@pytest.fixture
def generator(mock_anthropic_client):
    """AIGenerator with a patched Anthropic client."""
    with patch("ai_generator.anthropic.Anthropic", return_value=mock_anthropic_client):
        gen = AIGenerator(api_key="test-key", model="test-model")
    return gen


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestDirectResponse:

    def test_direct_response_no_tools(self, generator, mock_anthropic_client):
        mock_anthropic_client.messages.create.return_value = make_text_response("Answer")
        result = generator.generate_response("test query")
        assert result == "Answer"
        mock_anthropic_client.messages.create.assert_called_once()


class TestToolUseFlow:

    def test_tool_use_calls_tool_manager(self, generator, mock_anthropic_client, mock_tool_manager):
        mock_anthropic_client.messages.create.side_effect = [
            make_tool_use_response("search_course_content", {"query": "X"}),
            make_text_response("Final"),
        ]
        result = generator.generate_response(
            "test query", tools=[{}], tool_manager=mock_tool_manager
        )
        mock_tool_manager.execute_tool.assert_called_once_with(
            "search_course_content", query="X"
        )
        assert result == "Final"

    def test_tool_result_in_second_call(self, generator, mock_anthropic_client, mock_tool_manager):
        mock_anthropic_client.messages.create.side_effect = [
            make_tool_use_response(),
            make_text_response("Final"),
        ]
        generator.generate_response("test query", tools=[{}], tool_manager=mock_tool_manager)

        second_call_kwargs = mock_anthropic_client.messages.create.call_args_list[1][1]
        messages = second_call_kwargs["messages"]
        all_content = []
        for msg in messages:
            content = msg.get("content", [])
            if isinstance(content, list):
                all_content.extend(content)
        assert any(
            isinstance(c, dict) and c.get("type") == "tool_result"
            for c in all_content
        )

    def test_second_call_has_no_tools(self, generator, mock_anthropic_client, mock_tool_manager):
        mock_anthropic_client.messages.create.side_effect = [
            make_tool_use_response(),
            make_text_response("Final"),
        ]
        generator.generate_response("test query", tools=[{}], tool_manager=mock_tool_manager)

        second_call_kwargs = mock_anthropic_client.messages.create.call_args_list[1][1]
        assert "tools" not in second_call_kwargs

    def test_conversation_history_in_system(self, generator, mock_anthropic_client):
        mock_anthropic_client.messages.create.return_value = make_text_response()
        history = "User: hi\nAssistant: hello"
        generator.generate_response("test query", conversation_history=history)

        call_kwargs = mock_anthropic_client.messages.create.call_args[1]
        assert history in call_kwargs["system"]

    def test_no_tool_execution_without_tool_manager(self, generator, mock_anthropic_client):
        """Bug: when stop_reason=tool_use but tool_manager=None, code falls through to
        response.content[0].text — which raises AttributeError on a tool_use block."""
        # Create a content block that has no .text attribute (tool_use blocks don't)
        tool_use_block = MagicMock(spec=["type", "name", "input", "id"])
        tool_use_block.type = "tool_use"

        response = MagicMock()
        response.stop_reason = "tool_use"
        response.content = [tool_use_block]
        mock_anthropic_client.messages.create.return_value = response

        with pytest.raises(AttributeError):
            generator.generate_response("test query", tool_manager=None)
