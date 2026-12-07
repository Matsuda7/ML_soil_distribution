"""Configuration reader without numerical-library imports."""
import json
import re
from time import sleep
from pathlib import Path

def load_jsonc_config(path: Path) -> dict:
    """Read configuration with full-line comments and optional trailing commas."""
    if not path.is_file():
        raise FileNotFoundError(f"Model configuration does not exist: {path}")
    with path.open(encoding="utf-8") as stream:
        # JSONC-style full-line comments allow optional features to remain
        # visible without being selected. Inline comments are intentionally
        # unsupported so feature names containing // remain unambiguous.
        uncommented = "".join(
            line for line in stream if not line.lstrip().startswith("//")
        )
    # Also tolerate a comma left immediately before ] or } after a line is
    # commented out, which makes toggling individual feature lines convenient.
    uncommented = re.sub(r",(?=\s*[}\]])", "", uncommented)
    return json.loads(uncommented)



def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    """Publish a complete UTF-8 JSON file by replacing it within its directory."""
    from uuid import uuid4

    path = Path(path)
    temporary = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + '\n',
                             encoding='utf-8')
        for attempt in range(6):
            try:
                temporary.replace(path)
                break
            except PermissionError:
                # Windows readers can briefly lock the destination.
                if attempt == 5:
                    raise
                sleep(0.1 * 2**attempt)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass  # Keep the original write or replace error.


def sha256(path):
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()
