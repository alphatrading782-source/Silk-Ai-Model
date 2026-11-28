import json
import pytest

from silk.protocol import FinalResponse, ProtocolError, ToolRequest, parse_response


def test_parse_final_response():
    result = parse_response(json.dumps({"type": "final", "content": "hello"}))
    assert result == FinalResponse("hello")


def test_parse_tool_call():
    result = parse_response(json.dumps({
        "type": "tool_call", "tool": "read_note", "arguments": {"key": "x"}, "reason": "inspect"
    }))
    assert result == ToolRequest("read_note", {"key": "x"}, "inspect")


@pytest.mark.parametrize("raw", ["not json", "[]", '{"type":"unknown"}', '{"type":"final","content":3}'])
def test_reject_invalid_protocol(raw):
    with pytest.raises(ProtocolError):
        parse_response(raw)
