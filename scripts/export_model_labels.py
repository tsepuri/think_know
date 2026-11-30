"""Write annotation/data/model_labels.json: each annotation item's %gra and CAIT labels (original
pipeline and with the retraced-word fix), for the annotation server's review page. Rerun and
redeploy it after changing classify_complement or reparsing:

    python scripts/export_model_labels.py
    rsync -a annotation/data/model_labels.json stanford-cogsci.org:think_know_annotation/data/

The file stays on the server (data/ is never served statically) and is only sent by /api/review,
which needs REVIEW_KEY, so annotators never see parser output.
"""

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from annotation_agreement import PARSES, parser_labels  # noqa: E402


def main():
    labels = parser_labels()
    out = {
        "parsers": PARSES,
        "items": {
            row.item: {p: {"category": getattr(row, p), "detail": None if getattr(row, f"{p}_detail") != getattr(row, f"{p}_detail") else getattr(row, f"{p}_detail"),
                           "polar": bool(getattr(row, f"{p}_polar"))} for p in PARSES}
            for row in labels.itertuples()
        },
    }
    path = ROOT / "annotation" / "data" / "model_labels.json"
    path.write_text(json.dumps(out))
    print(f"{len(out['items'])} items -> {path}")


if __name__ == "__main__":
    main()
