import pytest

torch = pytest.importorskip("torch")

from silk.modeling.tiny_transformer import ModelConfig, TinyTransformerLM


def test_default_model_is_small_and_runs_forward():
    model = TinyTransformerLM()
    ids = torch.randint(0, 256, (2, 16), dtype=torch.long)
    logits, loss = model(ids, ids)
    assert logits.shape == (2, 16, 256)
    assert loss is not None
    assert torch.isfinite(loss)
    assert 1_000_000 < model.parameter_count < 6_000_000


def test_causal_mask_blocks_future_tokens():
    torch.manual_seed(7)
    model = TinyTransformerLM(
        ModelConfig(context_length=8, d_model=32, n_heads=4, n_layers=2)
    )
    model.eval()
    first = torch.tensor([[10, 11, 12, 13]], dtype=torch.long)
    changed_future = torch.tensor([[10, 11, 99, 98]], dtype=torch.long)
    logits_a, _ = model(first)
    logits_b, _ = model(changed_future)
    assert torch.allclose(logits_a[:, :2], logits_b[:, :2], atol=1e-6)


def test_model_rejects_context_overflow():
    model = TinyTransformerLM(
        ModelConfig(context_length=4, d_model=16, n_heads=4, n_layers=1)
    )
    with pytest.raises(ValueError, match="context_length"):
        model(torch.zeros((1, 5), dtype=torch.long))


def test_generation_respects_requested_length():
    model = TinyTransformerLM(
        ModelConfig(context_length=8, d_model=32, n_heads=4, n_layers=1)
    )
    output = model.generate(torch.tensor([[1, 2]], dtype=torch.long), max_new_tokens=3)
    assert output.shape == (1, 5)



def test_training_pipeline_saves_reloadable_checkpoint(tmp_path):
    from silk.training.train_tiny import train_from_text

    corpus = tmp_path / "small.txt"
    corpus.write_text("SILK local language model experiment. " * 200, encoding="utf-8")
    checkpoint_path = tmp_path / "tiny.pt"
    config = ModelConfig(
        vocab_size=256,
        context_length=16,
        d_model=16,
        n_heads=4,
        n_layers=1,
    )
    report = train_from_text(
        corpus,
        checkpoint_path,
        steps=1,
        batch_size=2,
        gradient_accumulation=1,
        threads=1,
        eval_interval=1,
        config=config,
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    restored = TinyTransformerLM(ModelConfig(**checkpoint["model_config"]))
    restored.load_state_dict(checkpoint["model_state_dict"])
    assert report["parameter_count"] == restored.parameter_count
    assert checkpoint["step"] == 1
    assert checkpoint["tokenizer"] == "utf8-byte-v1"
