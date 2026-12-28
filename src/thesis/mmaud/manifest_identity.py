"""Formatting-independent identity for frozen clip manifest JSON.

Legacy raw hashes can prove only exact bytes or LF/CRLF-only conversions. Arbitrary
reformatting of a legacy index requires trusted original bytes or an index rebuild.
"""

import hashlib
import json
from collections.abc import Mapping

RAW_SHA256_KEY = "clip_manifest_sha256"
IDENTITY_KEY = "clip_manifest_identity"
IDENTITY_PREFIX = "json-canonical-sha256-v1:"


def _canonical_identity(payload: object) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return IDENTITY_PREFIX + hashlib.sha256(encoded).hexdigest()


def manifest_metadata(raw: bytes, payload: object) -> dict[str, str]:
    """Hash bytes already read and their already-parsed JSON payload."""
    return {
        RAW_SHA256_KEY: hashlib.sha256(raw).hexdigest(),
        IDENTITY_KEY: _canonical_identity(payload),
    }


def verify_manifest_identity(raw: bytes, metadata: Mapping[str, str]) -> None:
    """Verify canonical JSON, or strict raw/EOL-only identity for a legacy index."""
    expected_identity = metadata.get(IDENTITY_KEY)
    if expected_identity is not None:
        if not isinstance(expected_identity, str) or not expected_identity.startswith(
            IDENTITY_PREFIX
        ):
            raise ValueError("clip manifest hash mismatch: unsupported identity version")
        try:
            actual_identity = _canonical_identity(json.loads(raw))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "clip manifest hash mismatch: invalid JSON for canonical identity"
            ) from exc
        if actual_identity != expected_identity:
            raise ValueError("clip manifest hash mismatch: canonical JSON differs")
        return

    expected_raw = metadata.get(RAW_SHA256_KEY)
    if expected_raw is None:
        raise ValueError("clip manifest hash mismatch: missing raw SHA-256")
    lf = raw.replace(b"\r\n", b"\n")
    variants = (raw, lf, lf.replace(b"\n", b"\r\n"))
    if not any(hashlib.sha256(candidate).hexdigest() == expected_raw for candidate in variants):
        raise ValueError(
            "clip manifest hash mismatch: legacy raw SHA-256 requires trusted original "
            "bytes or an index rebuild for arbitrary reformatting"
        )
