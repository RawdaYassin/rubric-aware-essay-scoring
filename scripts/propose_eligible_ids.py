#!/usr/bin/env python3
"""Local-only conservative proposal from previously generated private T01 ledgers."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--scope",choices=("development","test"),required=True)
p.add_argument("--ledger",type=Path,required=True)
p.add_argument("--near-duplicates",type=Path,required=True)
p.add_argument("--output",type=Path,required=True)
a=p.parse_args()
if "private" not in a.output.resolve().parts:
    p.error("Output must be in private directory")
ledger=json.loads(a.ledger.read_text())["records"]
pairs=json.loads(a.near_duplicates.read_text())["near_duplicate_candidates"]
excluded={str(r["development_id" if a.scope=="development" else "test_id"]) for r in pairs}
ids=sorted({str(r["text_id_kaggle"]) for r in ledger if r["split"]==a.scope and
            r["preliminary_status"]=="preliminary_clean" and str(r["text_id_kaggle"]) not in excluded})
a.output.parent.mkdir(parents=True,exist_ok=True)
a.output.write_text(json.dumps(ids,indent=2))
print({"preliminary_candidate_count":len(ids),"candidate_review_required":True,"authorization_granted":False})
