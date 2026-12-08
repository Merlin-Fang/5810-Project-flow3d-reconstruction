"""Pin the complete local runtime dependency sources, including imported helpers."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[2]
MANIFEST=Path(__file__).with_name('source_manifest.json')


def verify_sources():
    if not MANIFEST.is_file():raise RuntimeError('Missing verified runtime source manifest')
    expected=json.loads(MANIFEST.read_text());changed=[]
    for relative,digest in expected.items():
        path=ROOT/relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:changed.append(relative)
    if changed:raise RuntimeError('Runtime source integrity check failed: '+', '.join(changed))
    return len(expected)
