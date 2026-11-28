import pytest

from silk.protocol import FinalResponse, ProtocolError, ToolRequest, parse_response


def test_parse_final_response():
    parsed = parse_response('{"type":"final","content":"Done."}')
    assert parsed == FinalResponse("Done.")


def test_parse_tool_call():
    parsed = parse_response('{"type":"tool_call","tool":"read_note","arguments":{"key":"x"},"reason":"Need context"}')
    assert parsed == ToolRequest("read_note", {"key": "x"}, "Need context")


def test_reject_non_json():
    with pytest.raises(ProtocolError):
        parse_response("I will do that now.")
