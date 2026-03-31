from unittest.mock import MagicMock, call, patch

import pytest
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


def make_tool_use_response(
    tool_name="search_course_content", tool_input=None, tool_id="tu_123"
):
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
        mock_anthropic_client.messages.create.return_value = make_text_response(
            "Answer"
        )
        result = generator.generate_response("test query")
        assert result == "Answer"
        mock_anthropic_client.messages.create.assert_called_once()


class TestToolUseFlow:

    def test_tool_use_calls_tool_manager(
        self, generator, mock_anthropic_client, mock_tool_manager
    ):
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

    def test_tool_result_in_second_call(
        self, generator, mock_anthropic_client, mock_tool_manager
    ):
        mock_anthropic_client.messages.create.side_effect = [
            make_tool_use_response(),
            make_text_response("Final"),
        ]
        generator.generate_response(
            "test query", tools=[{}], tool_manager=mock_tool_manager
        )

        second_call_kwargs = mock_anthropic_client.messages.create.call_args_list[1][1]
        messages = second_call_kwargs["messages"]
        all_content = []
        for msg in messages:
            content = msg.get("content", [])
            if isinstance(content, list):
                all_content.extend(content)
        assert any(
            isinstance(c, dict) and c.get("type") == "tool_result" for c in all_content
        )

    def test_final_call_after_two_rounds_has_no_tools(
        self, generator, mock_anthropic_client, mock_tool_manager
    ):
        mock_anthropic_client.messages.create.side_effect = [
            make_tool_use_response(tool_id="tu_1"),
            make_tool_use_response(tool_id="tu_2"),
            make_text_response("Final"),
        ]
        generator.generate_response(
            "test query", tools=[{}], tool_manager=mock_tool_manager
        )

        # Third call (index 2) must have no tools
        third_call_kwargs = mock_anthropic_client.messages.create.call_args_list[2][1]
        assert "tools" not in third_call_kwargs
        # Second call (index 1) must have tools so Claude can chain
        second_call_kwargs = mock_anthropic_client.messages.create.call_args_list[1][1]
        assert "tools" in second_call_kwargs

    def test_conversation_history_in_system(self, generator, mock_anthropic_client):
        mock_anthropic_client.messages.create.return_value = make_text_response()
        history = "User: hi\nAssistant: hello"
        generator.generate_response("test query", conversation_history=history)

        call_kwargs = mock_anthropic_client.messages.create.call_args[1]
        assert history in call_kwargs["system"]

    def test_no_tool_execution_without_tool_manager(
        self, generator, mock_anthropic_client
    ):
        """When stop_reason=tool_use but tool_manager=None, return '' gracefully."""
        tool_use_block = MagicMock(spec=["type", "name", "input", "id"])
        tool_use_block.type = "tool_use"

        response = MagicMock()
        response.stop_reason = "tool_use"
        response.content = [tool_use_block]
        mock_anthropic_client.messages.create.return_value = response

        result = generator.generate_response("test query", tool_manager=None)
        assert isinstance(result, str)

    def test_two_rounds_executes_tools_twice(
        self, generator, mock_anthropic_client, mock_tool_manager
    ):
        mock_anthropic_client.messages.create.side_effect = [
            make_tool_use_response(tool_id="tu_1"),
            make_tool_use_response(tool_id="tu_2"),
            make_text_response("Done"),
        ]
        result = generator.generate_response(
            "test query", tools=[{}], tool_manager=mock_tool_manager
        )

        assert mock_tool_manager.execute_tool.call_count == 2
        assert result == "Done"
        assert mock_anthropic_client.messages.create.call_count == 3

    def test_intermediate_call_includes_tools(
        self, generator, mock_anthropic_client, mock_tool_manager
    ):
        mock_anthropic_client.messages.create.side_effect = [
            make_tool_use_response(tool_id="tu_1"),
            make_tool_use_response(tool_id="tu_2"),
            make_text_response("Done"),
        ]
        generator.generate_response(
            "test query", tools=[{}], tool_manager=mock_tool_manager
        )

        second_call_kwargs = mock_anthropic_client.messages.create.call_args_list[1][1]
        assert "tools" in second_call_kwargs

    def test_max_two_rounds_not_exceeded(
        self, generator, mock_anthropic_client, mock_tool_manager
    ):
        # Returns tool_use indefinitely, then a text response
        mock_anthropic_client.messages.create.side_effect = [
            make_tool_use_response(tool_id=f"tu_{i}") for i in range(6)
        ] + [make_text_response("Done")]
        result = generator.generate_response(
            "test query", tools=[{}], tool_manager=mock_tool_manager
        )

        # initial call + 1 intermediate (with tools) + 1 final (no tools) = 3 total
        assert mock_anthropic_client.messages.create.call_count == 3

    def test_tool_execution_error_returns_gracefully(
        self, generator, mock_anthropic_client, mock_tool_manager
    ):
        mock_tool_manager.execute_tool.side_effect = Exception("DB unavailable")
        mock_anthropic_client.messages.create.side_effect = [
            make_tool_use_response(),
            make_text_response("Recovered"),
        ]
        result = generator.generate_response(
            "test query", tools=[{}], tool_manager=mock_tool_manager
        )

        assert isinstance(result, str)
