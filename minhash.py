"""MinHash signatures over three-word shingles, and an LSH index to search them.

Each text becomes a set of 3-word shingles. A shingle is hashed once to a 31-bit
integer x (blake2b), then 128 universal hash functions h_i(x) = (a_i x + b_i) mod p,
p = 2^31 - 1, map it again; signature[i] = min over the set of h_i. Two signatures
agree in position i with probability J(A, B), so the fraction of agreeing positions
is an unbiased estimate of the Jaccard similarity.

LSH splits the 128 positions into `bands` bands of `rows` rows. Two items become
candidates when they agree on every row of at least one band, which happens with
probability 1 - (1 - J^rows)^bands: an S-curve that keeps likely matches and
skips the rest without comparing every pair.
"""

import hashlib
import random
import re

import numpy as np

NUM_PERM = 128
SHINGLE = 3
PRIME = (1 << 31) - 1
SEED = 580

_rng = random.Random(SEED)
_A = np.array([_rng.randrange(1, PRIME) for _ in range(NUM_PERM)], dtype=np.uint64)
_B = np.array([_rng.randrange(0, PRIME) for _ in range(NUM_PERM)], dtype=np.uint64)
_EMPTY = np.full(NUM_PERM, PRIME, dtype=np.uint64)
_WORD = re.compile(r"[a-z0-9]+")


def tokens(text):
    return _WORD.findall(str(text).lower())


def shingles(text, k=SHINGLE):
    """The set of k-word shingles; a text shorter than k words is one shingle."""
    words = tokens(text)
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def _base_hash(shingle):
    digest = hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % PRIME


def signature(shingle_set):
    """128 minimums, one per hash function. a, x < 2^31 so a*x + b fits in uint64."""
    if not shingle_set:
        return _EMPTY.copy()
    x = np.fromiter((_base_hash(s) for s in shingle_set), dtype=np.uint64, count=len(shingle_set))
    hashed = (np.outer(x, _A) + _B) % PRIME          # (|set|, 128)
    return hashed.min(axis=0)


def minhash(text):
    return signature(shingles(text))


def similarity(sig_a, sig_b):
    """Estimated Jaccard: the fraction of positions where the signatures agree."""
    return float(np.mean(sig_a == sig_b))


def jaccard(set_a, set_b):
    """Exact Jaccard, used only to check the estimator."""
    if not set_a and not set_b:
        return 1.0
    return len(set_a & set_b) / len(set_a | set_b)


class LSHIndex:
    """Banded LSH over MinHash signatures. Keys are any hashable ids."""

    def __init__(self, bands=32, rows=4):
        assert bands * rows == NUM_PERM, "bands * rows must equal %d" % NUM_PERM
        self.bands, self.rows = bands, rows
        self.buckets = [{} for _ in range(bands)]
        self.signatures = {}

    def _band_keys(self, sig):
        for band in range(self.bands):
            yield band, sig[band * self.rows:(band + 1) * self.rows].tobytes()

    def add(self, key, sig):
        self.signatures[key] = sig
        for band, bucket_key in self._band_keys(sig):
            self.buckets[band].setdefault(bucket_key, []).append(key)

    def candidates(self, sig):
        """Ids sharing at least one band with `sig`, without scoring them."""
        found = set()
        for band, bucket_key in self._band_keys(sig):
            found.update(self.buckets[band].get(bucket_key, ()))
        return found

    def query(self, sig, threshold=0.0):
        """[(estimated similarity, id)] for the LSH candidates at or above `threshold`, best first."""
        scored = [(similarity(sig, self.signatures[key]), key) for key in self.candidates(sig)]
        return sorted((s for s in scored if s[0] >= threshold), key=lambda s: -s[0])

    def __len__(self):
        return len(self.signatures)
