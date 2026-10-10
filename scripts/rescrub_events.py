"""Re-apply the current anonymizer to finished sessions' events.jsonl.gz and update their manifests.

Use after tightening collector/anonymize.py so earlier recordings follow the same rules. The
scrub is idempotent (already-hashed values are left alone), so running it twice is harmless.

    uv run python scripts/rescrub_events.py data/staging
"""

import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from liveclaim.collector.anonymize import Anonymizer


def rescrub(session_dir: Path, anon: Anonymizer) -> int:
    gz = session_dir / "events.jsonl.gz"
    tmp = gz.with_suffix(".tmp.gz")
    changed = 0
    with gzip.open(gz, "rt", encoding="utf-8") as src, gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as dst:
        for line in src:
            rec = json.loads(line)
            if rec.get("data") is not None:
                scrubbed = anon.scrub(rec["data"])
                changed += scrubbed != rec["data"]
                rec["data"] = scrubbed
            dst.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(gz)
    manifest_path = session_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["events"]["sha256"] = hashlib.sha256(gz.read_bytes()).hexdigest()
    manifest["events"]["size"] = gz.stat().st_size
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return changed


def main(root: Path) -> None:
    load_dotenv(".env")
    anon = Anonymizer(os.environ["LIVECLAIM_ANON_SALT"])
    for manifest in sorted(root.glob("*/manifest.json")):
        print(f"{manifest.parent.name}: {rescrub(manifest.parent, anon)} records changed")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
