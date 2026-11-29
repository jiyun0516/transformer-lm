"""A3 Part 2: a byte-level BPE tokenizer (STARTER).

You write three functions, marked TODO: get_pair_counts, merge_word and
Tokenizer.decode. Everything else is given: train_bpe calls your two
functions at every merge, and encode/compression_ratio are complete.
Read train_bpe to see how your functions are used.

Simplified from CS336 A1 Part 1: no regex pre-tokenization splitting and no
special-token handling — we run BPE directly over the byte stream of each
whitespace-separated "word". Base vocabulary is the 256 bytes; merges extend
it. Deterministic tie-break: highest count, then lexicographically smallest
pair.
"""
from collections import Counter


def get_pair_counts(word_freqs):
    """word_freqs: dict mapping tuple-of-token-ids -> frequency.
    Return Counter of adjacent pairs weighted by word frequency.
    Example: {(1, 2, 3): 2, (2, 3): 1} -> Counter({(2, 3): 3, (1, 2): 2})"""
    counts = Counter()
    for word, freq in word_freqs.items():
        for i in range(len(word) - 1):
            counts[(word[i], word[i + 1])] += freq
    return counts


def merge_word(word, pair, new_id):
    """Replace every non-overlapping occurrence of `pair` in the tuple `word`
    with `new_id` (left-to-right). Returns a new tuple.
    Examples: merge_word((1, 2, 3, 1, 2), (1, 2), 9) -> (9, 3, 9)
              merge_word((1, 1, 1), (1, 1), 9)       -> (9, 1)"""
    result = []
    i = 0
    while i < len(word):
        if i + 1 < len(word) and (word[i], word[i + 1]) == pair:
            result.append(new_id)
            i += 2
        else:
            result.append(word[i])
            i += 1
    return tuple(result)


def train_bpe(text: str, vocab_size: int):
    """Train byte-level BPE. Returns (vocab, merges):
      vocab:  dict token_id -> bytes
      merges: list of (id_a, id_b) in the order they were learned
    Tie-break rule: highest count first, then smallest (id_a, id_b) pair.
    Stops early if no pair occurs more than once.
    """
    assert vocab_size >= 256
    vocab = {i: bytes([i]) for i in range(256)}
    # pre-tokenize into whitespace-separated words; keep a leading space
    # marker on non-initial words so spaces are part of the byte stream
    words = text.split()
    word_freqs = Counter()
    for i, w in enumerate(words):
        w_bytes = ((" " + w) if i > 0 else w).encode("utf-8")
        word_freqs[tuple(w_bytes)] += 1

    merges = []
    while len(vocab) < vocab_size:
        pair_counts = get_pair_counts(word_freqs)
        if not pair_counts:
            break
        best = max(pair_counts.items(), key=lambda kv: (kv[1], [-x for x in kv[0]]))
        (a, b), count = best
        if count < 2:
            break
        new_id = len(vocab)
        vocab[new_id] = vocab[a] + vocab[b]
        merges.append((a, b))
        word_freqs = Counter({merge_word(w, (a, b), new_id): f
                              for w, f in word_freqs.items()})
    return vocab, merges


class Tokenizer:
    def __init__(self, vocab, merges):
        self.vocab = vocab
        self.merges = merges
        # rank of each merge pair: earlier merges apply first
        self.ranks = {pair: i for i, pair in enumerate(merges)}
        self.pair_to_id = {}
        # reconstruct id assigned to each merge (256 + rank)
        for i, pair in enumerate(merges):
            self.pair_to_id[pair] = 256 + i

    def _encode_word(self, w_bytes: bytes):
        ids = list(w_bytes)
        while len(ids) > 1:
            # find the mergeable pair with the lowest rank
            best_rank, best_i = None, None
            for i in range(len(ids) - 1):
                r = self.ranks.get((ids[i], ids[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best_i = r, i
            if best_i is None:
                break
            pair = (ids[best_i], ids[best_i + 1])
            ids[best_i:best_i + 2] = [self.pair_to_id[pair]]
        return ids

    def encode(self, text: str):
        words = text.split()
        ids = []
        for i, w in enumerate(words):
            w_bytes = ((" " + w) if i > 0 else w).encode("utf-8")
            ids.extend(self._encode_word(w_bytes))
        return ids

    def decode(self, ids) -> str:
        """Look up the bytes of every id in self.vocab, join them, and decode
        the result as UTF-8 with errors="replace"."""
        data = b"".join(self.vocab[token_id] for token_id in ids)
        return data.decode("utf-8", errors="replace")


def compression_ratio(text: str, tokenizer: Tokenizer) -> float:
    """bytes of UTF-8 text per token (higher = better compression)."""
    n_tokens = len(tokenizer.encode(text))
    return len(text.encode("utf-8")) / max(n_tokens, 1)
