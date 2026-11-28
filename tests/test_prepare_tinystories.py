import json
import sys
import types

import pytest

from silk.data.prepare_tinystories import prepare_tinystories


def test_requires_explicit_license_acknowledgement(tmp_path):
    with pytest.raises(ValueError, match="CDLA-Sharing-1.0"):
        prepare_tinystories(tmp_path / "train.txt")


def test_streams_bounded_whole_stories_and_writes_metadata(tmp_path, monkeypatch):
    fake_dataset = [
        {"text": "A short story."},
        {"text": "Another short story."},
        {"text": "This story will not fit in the tiny budget."},
    ]
    fake_module = types.SimpleNamespace(
        load_dataset=lambda *args, **kwargs: iter(fake_dataset)
    )
    monkeypatch.setitem(sys.modules, "datasets", fake_module)

    output = tmp_path / "corpus.txt"
    report = prepare_tinystories(
        output,
        max_bytes=len("A short story.\n\nAnother short story.\n\n".encode("utf-8")),
        accept_license=True,
    )
    assert report["examples_written"] == 2
    assert output.read_text(encoding="utf-8") == "A short story.\n\nAnother short story.\n\n"
    metadata = json.loads(
        output.with_suffix(".txt.metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["license"] == "CDLA-Sharing-1.0"
    assert metadata["streaming"] is True


def test_rejects_budget_above_hard_limit(tmp_path):
    with pytest.raises(ValueError, match="max_bytes"):
        prepare_tinystories(
            tmp_path / "corpus.txt",
            max_bytes=64 * 1024 * 1024,
            accept_license=True,
        )
