"""A4 Milestone 3: Train your language model (STARTER).

Ties A3 (tokenizer) + A4 (model) together into a real training run:
data loading, random-crop batching, train/val split, checkpointing, logging,
and sampling. Defaults are sized for TinyStories-scale data on CPU/Colab.

Training should use the GPU automatically when one is available and fall back
to CPU otherwise; pass device=... (or --device) to force a choice. Whatever
device you train on, the model you return and the checkpoint you save must be
back on CPU, so model.pt stays a portable artifact (the tests and the
leaderboard depend on this).

Run:  python train.py --data path/to/corpus.txt --steps 500
Without --data it trains on a built-in synthetic corpus (used by the tests).
"""
import argparse
import json
import os
import sys
import time

import torch

# the model is your transformer.py in this folder; the tokenizer is your A3
# bpe.py (copy it into this folder, or keep A3 beside A4 as in the course repo)
_HERE = os.path.dirname(os.path.abspath(__file__))
_KIND = os.path.basename(_HERE)  # 'solution' or 'starter'
sys.path.insert(0, os.path.join(_HERE, "..", "..", "a3-autodiff-bpe", _KIND))
sys.path.insert(0, _HERE)
try:
    import bpe  # noqa: E402
except ImportError:  # the tests that need no tokenizer still run; using it says what is missing
    class _NoBPE:
        def __getattr__(self, name):
            raise ImportError("train.py needs your A3 tokenizer: copy a3-autodiff-bpe/starter/bpe.py "
                              "into the same folder as train.py")
    bpe = _NoBPE()
import transformer as tf  # noqa: E402

SYNTHETIC = ("the cat sat on the mat . the dog sat on the log . "
             "the cat saw the dog . the dog saw the cat . ") * 200


def load_corpus(path=None) -> str:
    if path is None:
        return SYNTHETIC
    with open(path, encoding="utf-8") as f:
        return f.read()


def make_splits(token_ids, val_frac=0.1):
    """Split a 1-D LongTensor of token ids into (train, val) contiguously."""
    if token_ids.ndim != 1:
        raise ValueError("token_ids must be one-dimensional")
    if not 0 < val_frac < 1:
        raise ValueError("val_frac must be between 0 and 1")

    split = int(len(token_ids) * (1 - val_frac))
    return token_ids[:split], token_ids[split:]


def get_batch(data: torch.Tensor, batch_size: int, seq_len: int, generator=None):
    """Sample `batch_size` random crops. Returns (x, y) with y shifted by 1."""
    if data.ndim != 1:
        raise ValueError("data must be one-dimensional")
    if batch_size <= 0 or seq_len <= 0:
        raise ValueError("batch_size and seq_len must be positive")
    if len(data) <= seq_len:
        raise ValueError("data must contain at least seq_len + 1 tokens")

    sampling_device = generator.device if generator is not None else "cpu"
    starts = torch.randint(
        len(data) - seq_len,
        (batch_size,),
        generator=generator,
        device=sampling_device,
    ).to(device=data.device)

    offsets = torch.arange(seq_len, device=data.device)
    indices = starts[:, None] + offsets[None, :]
    return data[indices], data[indices + 1]


@torch.no_grad()
def estimate_loss(model, data, batch_size, seq_len, n_batches=10, seed=0):
    if n_batches <= 0:
        raise ValueError("n_batches must be positive")

    generator = torch.Generator().manual_seed(seed)
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()

    try:
        losses = []
        for _ in range(n_batches):
            x, y = get_batch(data, batch_size, seq_len, generator)
            logits = model(x.to(device))
            loss = tf.cross_entropy(logits, y.to(device))
            losses.append(loss.item())
        return sum(losses) / len(losses)
    finally:
        model.train(was_training)


def save_checkpoint(path, model, opt_state, config, step, val_loss):
    def to_cpu(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu()
        if isinstance(value, dict):
            return {key: to_cpu(item) for key, item in value.items()}
        if isinstance(value, list):
            return [to_cpu(item) for item in value]
        if isinstance(value, tuple):
            return tuple(to_cpu(item) for item in value)
        return value

    checkpoint = {
        "model_state": to_cpu(model.state_dict()),
        "opt_state": to_cpu(opt_state),
        "config": dict(config),
        "step": int(step),
        "val_loss": float(val_loss),
    }

    # Replace the destination only after the checkpoint is fully written.
    import tempfile

    path = os.path.abspath(os.fspath(path))
    os.makedirs(os.path.dirname(path), exist_ok=True)

    with tempfile.NamedTemporaryFile(
        dir=os.path.dirname(path), delete=False
    ) as file:
        temporary_path = file.name

    try:
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)


def load_checkpoint(path):
    """Return (model, meta_dict). Rebuilds the model from the saved config."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = tf.TransformerLM(**checkpoint["config"])
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    meta = {
        key: value
        for key, value in checkpoint.items()
        if key != "model_state"
    }
    return model, meta


def train(corpus: str, steps=500, vocab_size=512, d_model=64, n_layers=2,
          n_heads=4, seq_len=64, batch_size=16, max_lr=3e-3, seed=0,
          out_dir="runs/latest", log_every=50, device=None):
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    if log_every <= 0:
        raise ValueError("log_every must be positive")
    if max_lr <= 0:
        raise ValueError("max_lr must be positive")

    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    vocab, merges = bpe.train_bpe(corpus, vocab_size)
    tokenizer = bpe.Tokenizer(vocab, merges)
    token_ids = torch.tensor(tokenizer.encode(corpus), dtype=torch.long)
    train_ids, val_ids = make_splits(token_ids)

    if min(len(train_ids), len(val_ids)) <= seq_len:
        raise ValueError(
            "Both train and validation splits need at least seq_len + 1 tokens"
        )

    config = {
        "vocab_size": len(vocab),
        "d_model": d_model,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "d_ff": 4 * d_model,
        "max_len": seq_len,
    }
    model = tf.TransformerLM(**config).to(device)
    optimizer = tf.AdamW(model.parameters(), lr=max_lr)
    os.makedirs(out_dir, exist_ok=True)

    # Keep the learned vocabulary and merge order for later decoding.
    torch.save(
        {"vocab": vocab, "merges": merges},
        os.path.join(out_dir, "tokenizer.pt"),
    )

    log = []
    start_time = time.perf_counter()

    def record(step):
        train_loss = estimate_loss(
            model, train_ids, batch_size, seq_len, seed=seed
        )
        val_loss = estimate_loss(
            model, val_ids, batch_size, seq_len, seed=seed
        )
        log.append({
            "step": step,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "lr": optimizer.lr,
            "elapsed_seconds": time.perf_counter() - start_time,
        })

        with open(
            os.path.join(out_dir, "log.json"), "w", encoding="utf-8"
        ) as file:
            json.dump(log, file, indent=2)

        opt_state = {
            "t": optimizer.t,
            "m": optimizer.m,
            "v": optimizer.v,
            "lr": optimizer.lr,
            "betas": optimizer.betas,
            "eps": optimizer.eps,
            "weight_decay": optimizer.wd,
            "generator_state": generator.get_state(),
            "rng_state": torch.get_rng_state(),
        }
        if device.type == "cuda":
            opt_state["cuda_rng_states"] = torch.cuda.get_rng_state_all()

        save_checkpoint(
            os.path.join(out_dir, "model.pt"),
            model,
            opt_state,
            config,
            step,
            val_loss,
        )

        print(
            f"step {step}: train_loss={train_loss:.4f}, "
            f"val_loss={val_loss:.4f}"
        )
        return val_loss

    model.train()
    val_loss = record(0)
    warmup_steps = min(100, max(1, steps // 10))

    for step in range(steps):
        optimizer.lr = tf.cosine_lr(
            step,
            max_lr=max_lr,
            min_lr=max_lr * 0.1,
            warmup_steps=warmup_steps,
            total_steps=steps,
        )

        x, y = get_batch(train_ids, batch_size, seq_len, generator)
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        loss = tf.cross_entropy(model(x), y)
        loss.backward()
        tf.clip_grad_norm(model.parameters(), 1.0)
        optimizer.step()

        completed_steps = step + 1
        if completed_steps % log_every == 0 or completed_steps == steps:
            val_loss = record(completed_steps)

    model = model.cpu()
    model.eval()
    return model, tokenizer, val_loss, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--vocab-size", type=int, default=512)
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--device", default=None,
                    help="cpu / cuda / ... (default: cuda if available else cpu)")
    args = ap.parse_args()
    corpus = load_corpus(args.data)
    model, tok, val, _ = train(corpus, steps=args.steps,
                               vocab_size=args.vocab_size, device=args.device)
    print(f"final val loss: {val:.4f}")
    if args.sample:
        prefix = torch.tensor(tok.encode("the cat"), dtype=torch.long)
        out = model.generate(prefix, 40, temperature=0.8, seed=0)
        print("sample:", tok.decode(out.tolist()))


if __name__ == "__main__":
    main()
