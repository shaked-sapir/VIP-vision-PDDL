"""Per-image classification results kept on disk, one folder per classifier configuration.

    <cache root>/<configuration fingerprint>/identity.json        the configuration
    <cache root>/<configuration fingerprint>/<image sha256>.json  one image's predicates
    <cache root>/<configuration fingerprint>/<image sha256>.claim held while it is computed

An entry is keyed by the image's content hash and by the fingerprint of
everything else that determines the classifier's answer
(``LLMFluentClassifier.cache_identity``). Entries are written atomically. A
claim file serialises the computation of one entry across threads and
processes: the claimant computes, every other requester waits for the entry.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from src.fluent_classification.base_fluent_classifier import FluentClassifier
from src.typings.predicate_truth_value import PredicateTruthValue
from src.utils.atomic_json import read_json_or_none, write_json_atomic
from src.utils.file_hash import file_sha256

CACHE_SCHEMA_VERSION = 1
IDENTITY_FILE = "identity.json"
DEFAULT_CLAIM_TIMEOUT_SECONDS = 1800.0
DEFAULT_POLL_SECONDS = 0.2

Predicates = Dict[str, PredicateTruthValue]


def identity_fingerprint(identity: Mapping[str, Any]) -> str:
    """The SHA-256 hex digest of a configuration identity, independent of key order."""
    canonical = json.dumps(
        {"schema": CACHE_SCHEMA_VERSION, "identity": identity},
        sort_keys=True, separators=(",", ":"), default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ClassificationCache:
    """The disk store of one corpus: entries by ``(fingerprint, image hash)``."""

    def __init__(
        self,
        root: Path,
        claim_timeout_seconds: float = DEFAULT_CLAIM_TIMEOUT_SECONDS,
        poll_seconds: float = DEFAULT_POLL_SECONDS,
    ) -> None:
        """Args:
            root: The cache folder; created on first write.
            claim_timeout_seconds: Age after which another requester takes over a claim.
            poll_seconds: Interval at which a waiting requester looks for the entry.
        """
        self.root = Path(root)
        self.claim_timeout_seconds = claim_timeout_seconds
        self.poll_seconds = poll_seconds

    def entry_path(self, fingerprint: str, image_hash: str) -> Path:
        """The file holding one image's predicates under one configuration."""
        return self.root / fingerprint / f"{image_hash}.json"

    def load(self, fingerprint: str, image_hash: str) -> Optional[Predicates]:
        """The stored predicates in stored order, or ``None`` when absent or unreadable."""
        payload = read_json_or_none(self.entry_path(fingerprint, image_hash))
        if not isinstance(payload, dict) or payload.get("schema") != CACHE_SCHEMA_VERSION:
            return None
        if payload.get("fingerprint") != fingerprint or payload.get("image_sha256") != image_hash:
            return None
        try:
            return {name: PredicateTruthValue(value) for name, value in payload["predicates"].items()}
        except (KeyError, AttributeError, ValueError):
            return None

    def store(self, fingerprint: str, image_hash: str, predicates: Predicates) -> None:
        """Write one image's predicates atomically, keeping their order."""
        write_json_atomic(self.entry_path(fingerprint, image_hash), {
            "schema": CACHE_SCHEMA_VERSION,
            "fingerprint": fingerprint,
            "image_sha256": image_hash,
            "predicates": {name: PredicateTruthValue(value).value for name, value in predicates.items()},
        })

    def record_identity(self, fingerprint: str, identity: Mapping[str, Any]) -> None:
        """Write the configuration behind a fingerprint, once."""
        path = self.root / fingerprint / IDENTITY_FILE
        if not path.exists():
            write_json_atomic(path, json.loads(json.dumps(identity, sort_keys=True, default=str)))

    def get_or_compute(
        self,
        fingerprint: str,
        image_hash: str,
        compute: Callable[[], Predicates],
        storable: Callable[[Predicates], bool] = lambda _predicates: True,
    ) -> Tuple[Predicates, bool]:
        """The entry's predicates and whether they came from the cache.

        ``compute`` runs in at most one requester at a time per entry; a result
        that ``storable`` rejects is returned to its requester and not stored.
        An exception of ``compute`` propagates and leaves the entry absent.
        """
        claim = self.entry_path(fingerprint, image_hash).with_suffix(".claim")
        while True:
            cached = self.load(fingerprint, image_hash)
            if cached is not None:
                return cached, True
            if not self._acquire(claim):
                self._wait(claim)
                continue
            try:
                cached = self.load(fingerprint, image_hash)
                if cached is not None:
                    return cached, True
                predicates = compute()
                if storable(predicates):
                    self.store(fingerprint, image_hash, predicates)
                return predicates, False
            finally:
                claim.unlink(missing_ok=True)

    def _acquire(self, claim: Path) -> bool:
        """Create the claim file; ``False`` when another requester holds it."""
        claim.parent.mkdir(parents=True, exist_ok=True)
        try:
            descriptor = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        with os.fdopen(descriptor, "w") as handle:
            json.dump({"host": socket.gethostname(), "pid": os.getpid()}, handle)
        return True

    def _wait(self, claim: Path) -> None:
        """Sleep one poll interval, removing the claim first if its holder is gone."""
        if self._is_abandoned(claim):
            claim.unlink(missing_ok=True)
            return
        time.sleep(self.poll_seconds)

    def _is_abandoned(self, claim: Path) -> bool:
        """Whether the claim outlived its timeout or its holder's process on this host."""
        try:
            age = time.time() - claim.stat().st_mtime
        except FileNotFoundError:
            return False
        if age > self.claim_timeout_seconds:
            return True
        holder = read_json_or_none(claim)
        if not isinstance(holder, dict) or holder.get("host") != socket.gethostname():
            return False
        return not _process_alive(holder.get("pid"))


def _process_alive(pid: Any) -> bool:
    """Whether a process with this id exists on this host."""
    if not isinstance(pid, int):
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def is_unparsed_reply(predicates: Predicates) -> bool:
    """Whether every predicate is ``UNCERTAIN``, as after a reply with no readable fact."""
    return all(value == PredicateTruthValue.UNCERTAIN for value in predicates.values())


class CachingFluentClassifier(FluentClassifier):
    """A classifier whose per-image results are read from and written to a cache.

    Wraps a classifier exposing ``cache_identity()``; every other attribute is
    the wrapped classifier's. A result that is ``UNCERTAIN`` on every predicate
    is returned and not stored.
    """

    def __init__(self, classifier: FluentClassifier, cache: ClassificationCache) -> None:
        self._classifier = classifier
        self._cache = cache
        self._fingerprint: Optional[str] = None
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._classifier, name)

    def classify(self, image_path: Path | str) -> Predicates:
        """The image's predicates, from the cache when present, else classified and stored."""
        predicates, hit = self._cache.get_or_compute(
            self.fingerprint(),
            file_sha256(image_path),
            lambda: self._classifier.classify(image_path),
            storable=lambda result: not is_unparsed_reply(result),
        )
        with self._lock:
            if hit:
                self._hits += 1
            else:
                self._misses += 1
        return predicates

    def unobserved(self) -> Predicates:
        """The wrapped classifier's dict for a frame that is not classified."""
        return self._classifier.unobserved()

    def fingerprint(self) -> str:
        """The fingerprint of the wrapped classifier's configuration, computed once."""
        with self._lock:
            if self._fingerprint is None:
                identity = self._classifier.cache_identity()
                self._fingerprint = identity_fingerprint(identity)
                self._cache.record_identity(self._fingerprint, identity)
            return self._fingerprint

    def cache_usage(self) -> Dict[str, int]:
        """Frames served from the cache and frames classified by the wrapped classifier."""
        with self._lock:
            return {
                "classification_cache_hits": self._hits,
                "classification_cache_misses": self._misses,
            }
