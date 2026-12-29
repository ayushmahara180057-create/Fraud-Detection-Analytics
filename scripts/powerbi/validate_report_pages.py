"""
Validate the report's page and visual files against Microsoft's published JSON schemas.

    python scripts/powerbi/validate_report_pages.py [PAGES_DIR]     # default: dashboard/fraud_dashboard.Report/definition/pages

The schemas are downloaded once from github.com/microsoft/json-schemas and cached in .cache/pbir_schemas (git-ignored).
Power BI Desktop writes newer schema versions than are published (visualContainer 2.16.0, page 2.2.0); such files are
validated against the newest published version of the same schema. A schema checks structure - only Power BI opening the
report proves that every visual renders as intended.
"""
import json
import pathlib
import sys
import urllib.request

import jsonschema
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT7

PROJECT = pathlib.Path(__file__).resolve().parents[2]
CACHE = PROJECT / ".cache" / "pbir_schemas"
PAGES_DIR = PROJECT / "dashboard" / "fraud_dashboard.Report" / "definition" / "pages"
BASE = "https://developer.microsoft.com/json-schemas/"
RAW = "https://raw.githubusercontent.com/microsoft/json-schemas/main/"
NEWEST = {"visualContainer": "2.13.0", "page": "2.1.0", "pagesMetadata": "1.1.0"}


def fetch(uri: str) -> dict:
    rel = uri.split("#")[0].replace(BASE, "")
    path = CACHE / rel
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(RAW + rel, timeout=30) as r:
            path.write_bytes(r.read())
    return json.loads(path.read_text(encoding="utf-8"))


def retrieve(uri: str):
    return Resource.from_contents(fetch(uri), default_specification=DRAFT7)


def schema_uri(declared: str) -> str:
    parts = declared.replace(BASE, "").split("/")          # fabric/item/report/definition/<kind>/<version>/schema.json
    kind = parts[4]
    if kind in NEWEST:
        parts[5] = NEWEST[kind]
    return BASE + "/".join(parts)


def main(pages_dir):
    registry = Registry(retrieve=retrieve)
    files = sorted(pathlib.Path(pages_dir).rglob("*.json"))
    bad = 0
    for f in files:
        doc = json.loads(f.read_text(encoding="utf-8"))
        uri = schema_uri(doc["$schema"])
        doc = {**doc, "$schema": uri}            # each schema pins its own version label; check the content
        schema = fetch(uri)
        validator = jsonschema.Draft7Validator(schema, registry=registry.with_resource(uri, retrieve(uri)))
        errors = sorted(validator.iter_errors(doc), key=lambda e: list(e.path))
        if errors:
            bad += 1
            print(f"INVALID {f.relative_to(pages_dir)}")
            for e in errors[:5]:
                print("   ", "/".join(map(str, e.path)), "->", e.message[:220])
    print(f"{len(files) - bad}/{len(files)} files valid")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1] if len(sys.argv) > 1 else PAGES_DIR) else 0)
