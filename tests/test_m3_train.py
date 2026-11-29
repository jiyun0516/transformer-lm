import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                os.environ.get("SUBMISSION_DIR", "starter")))
import train  # noqa: E402


def test_make_splits():
    ids = torch.arange(100)
    tr, va = train.make_splits(ids, val_frac=0.1)
    assert len(tr) == 90 and len(va) == 10
    assert torch.equal(torch.cat([tr, va]), ids)


def test_get_batch_shift_and_bounds():
    data = torch.arange(200)
    g = torch.Generator().manual_seed(0)
    x, y = train.get_batch(data, batch_size=8, seq_len=16, generator=g)
    assert x.shape == (8, 16) and y.shape == (8, 16)
    assert torch.equal(x[:, 1:], y[:, :-1]), "y must be x shifted by one"
    assert x.max() < 200 and y.max() < 200


def test_training_reduces_val_loss(tmp_path):
    corpus = train.SYNTHETIC
    model, tok, val, log = train.train(
        corpus, steps=150, vocab_size=300, d_model=32, n_layers=1, n_heads=4,
        seq_len=32, batch_size=8, out_dir=str(tmp_path), log_every=50)
    assert log[0]["val_loss"] > val, "val loss did not improve"
    assert val < 2.0, f"val loss too high on trivial corpus: {val}"


def test_checkpoint_roundtrip(tmp_path):
    corpus = train.SYNTHETIC
    model, tok, val, _ = train.train(
        corpus, steps=60, vocab_size=300, d_model=32, n_layers=1, n_heads=4,
        seq_len=32, batch_size=8, out_dir=str(tmp_path), log_every=30)
    path = os.path.join(str(tmp_path), "model.pt")
    assert os.path.exists(path)
    model2, meta = train.load_checkpoint(path)
    x = torch.randint(0, meta["config"]["vocab_size"], (1, 10))
    torch.testing.assert_close(model(x), model2(x), atol=1e-6, rtol=1e-6)
    assert abs(meta["val_loss"] - val) < 1e-6


def test_log_written(tmp_path):
    train.train(train.SYNTHETIC, steps=40, vocab_size=280, d_model=32,
                n_layers=1, n_heads=4, seq_len=32, batch_size=4,
                out_dir=str(tmp_path), log_every=20)
    assert os.path.exists(os.path.join(str(tmp_path), "log.json"))


# --------------------------- public reflections ----------------------------
# One simpler public twin per private hard-test category (see grade.py).

def test_reflect_batch_bounds():
    """Public reflection of a private hard test: batch_bounds."""
    data = torch.arange(40)
    g = torch.Generator().manual_seed(1)
    for _ in range(20):
        x, y = train.get_batch(data, batch_size=4, seq_len=16, generator=g)
        assert x.shape == (4, 16) and y.shape == (4, 16)
        assert int(y.max()) < 40
        assert torch.equal(x[:, 1:], x[:, :-1] + 1)


def test_reflect_checkpoint_resume(tmp_path):
    """Public reflection of a private hard test: checkpoint_resume."""
    model, tok, val, _ = train.train(
        train.SYNTHETIC, steps=20, vocab_size=280, d_model=32, n_layers=1,
        n_heads=4, seq_len=32, batch_size=4, out_dir=str(tmp_path), log_every=10)
    model2, meta = train.load_checkpoint(os.path.join(str(tmp_path), "model.pt"))
    ids = torch.tensor(tok.encode(train.SYNTHETIC), dtype=torch.long)
    _, val_ids = train.make_splits(ids)
    a = train.estimate_loss(model, val_ids, 4, 16, n_batches=2, seed=3)
    b = train.estimate_loss(model2, val_ids, 4, 16, n_batches=2, seed=3)
    assert abs(float(a) - float(b)) < 1e-6
    assert meta["step"] == 20


def test_reflect_eval_determinism():
    """Public reflection of a private hard test: eval_determinism."""
    torch.manual_seed(2)
    model = train.tf.TransformerLM(vocab_size=40, d_model=16, n_layers=1,
                                   n_heads=2, max_len=16)
    data = torch.randint(0, 40, (200,))
    a = train.estimate_loss(model, data, batch_size=4, seq_len=8, n_batches=3, seed=0)
    b = train.estimate_loss(model, data, batch_size=4, seq_len=8, n_batches=3, seed=0)
    assert float(a) == float(b)
    assert all(p.grad is None for p in model.parameters())


def test_reflect_split_no_leakage():
    """Public reflection of a private hard test: split_no_leakage."""
    tr, va = train.make_splits(torch.arange(50), val_frac=0.2)
    assert len(va) == 10 and int(tr.max()) < int(va.min())
