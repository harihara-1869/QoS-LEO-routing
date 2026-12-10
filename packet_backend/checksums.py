"""Content hashing helpers shared by the policy registry and run manifests."""
import hashlib
from pathlib import Path

def compute_file_hash(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()
