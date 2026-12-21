#!/usr/bin/env python3
"""Local only, after sealed test scoring. Derive human-human agreement on verified links."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from aes.canonical_json import canonical_json_sha256
from aes.data.loader import load_ellipse
from aes.data.schema import CRITERIA,RAW_ID_COLUMN,SCORE_GRID
from aes.data.privacy import write_private_json
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--gold",type=Path,required=True);p.add_argument("--predictions",type=Path,required=True)
p.add_argument("--linkage-ledger",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
p.add_argument("--confirm-reviewed-linkage",action="store_true")
a=p.parse_args()
if not a.confirm_reviewed_linkage or "private" not in a.output.resolve().parts:p.error("Candidate review and private output required")
gold=json.loads(a.gold.read_text());pred=json.loads(a.predictions.read_text())
for obj,key in ((gold,"gold_sha256"),(pred,"prediction_sha256")):
    if obj.get(key)!=canonical_json_sha256({k:v for k,v in obj.items() if k!=key}):p.error("Digest mismatch")
if gold["scope"]!="test" or pred["scope"]!="test" or gold["packet_sha256"]!=pred["packet_sha256"]:p.error("Sealed test predictions required")
ledger=json.loads(a.linkage_ledger.read_text())["records"]
clean={r["text_id_kaggle"] for r in ledger if r["split"]=="test" and r["preliminary_status"]=="preliminary_clean" and r["linkage_status"]=="linked" and r["text_correspondence"]=="exact" and not r["privacy_flag_any"] and not r["raw_average_disagrees_criteria"] and not r["invalid_or_missing_analytic_criteria"]}
raw=load_ellipse(include_raw=True).raw;rows=[]
for g in gold["rows"]:
    id=g["essay_id"]
    if id not in clean:continue
    hit=raw[raw[RAW_ID_COLUMN].astype(str)==id]
    if len(hit)!=1:continue
    r1=[float(hit.iloc[0][c+"_1"]) for c in CRITERIA];r2=[float(hit.iloc[0][c+"_2"]) for c in CRITERIA]
    if not all(v in SCORE_GRID for v in r1+r2) or any(abs((x+y)/2-z)>1e-9 for x,y,z in zip(r1,r2,g["scores"])):continue
    rows.append({"record_key":g["record_key"],"rater1":r1,"rater2":r2})
write_private_json(a.output,{"packet_sha256":gold["packet_sha256"],"verified_linkage":True,"rows":rows})
print({"validated_subset_n":len(rows),"selected_n":len(gold["rows"])})
