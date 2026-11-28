import pytest

from silk.modeling.byte_tokenizer import ByteTokenizer


def test_byte_tokenizer_round_trip_ascii_and_unicode():
    tokenizer = ByteTokenizer()
    text = "SILK — reasoning café 🚀"
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_byte_tokenizer_rejects_invalid_ids():
    tokenizer = ByteTokenizer()
    with pytest.raises(ValueError):
        tokenizer.decode([256])
    with pytest.raises(TypeError):
        tokenizer.decode([True])
