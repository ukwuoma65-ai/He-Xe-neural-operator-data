"""Resolve archived source identities after repository pathname normalization.

The physical SHA-256 of a renamed source differs if references within it
changed. Historical run reports remain byte-for-byte unmodified. A historical
identity is returned only if the current file matches the documented
repository digest and the byte-exact historical source in the archive matches
its recorded digest. All other files use their actual SHA-256.
"""
from pathlib import Path
import csv
import hashlib
import zipfile

ROOT = Path(__file__).resolve().parent
MAPPING = ROOT / "provenance" / "file_name_and_checksum_mapping.csv"
ARCHIVE = ROOT / "provenance" / "original_computational_sources.zip"


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def historical_artifact_sha256(path):
    path = Path(path).resolve()
    actual = _digest(path.read_bytes())
    try:
        relative = path.relative_to(ROOT).as_posix()
    except ValueError:
        return actual
    with MAPPING.open(encoding="utf-8", newline="") as f:
        row = next((r for r in csv.DictReader(f) if r["repository_path"] == relative), None)
    if not row or row["repository_sha256"] != actual or row["content_changed"] != "True":
        return actual
    with zipfile.ZipFile(ARCHIVE) as z:
        original = _digest(z.read(relative))
    if original != row["historical_sha256"]:
        raise ValueError(f"Historical source checksum mismatch: {relative}")
    return original


def verify_mapping():
    """Check all mapped files and the exact archived Python source versions."""
    with MAPPING.open(encoding="utf-8", newline="") as f, zipfile.ZipFile(ARCHIVE) as z:
        for row in csv.DictReader(f):
            name = row["repository_path"]
            actual = _digest((ROOT / name).read_bytes())
            if actual != row["repository_sha256"]:
                raise ValueError(f"Repository checksum mismatch: {name}")
            if name.endswith(".py"):
                original = _digest(z.read(name))
                if original != row["historical_sha256"]:
                    raise ValueError(f"Historical source checksum mismatch: {name}")
            elif actual != row["historical_sha256"]:
                raise ValueError(f"Numerical artifact changed: {name}")
