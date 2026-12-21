#!/usr/bin/env python3
"""Private sample for manual evidence relevance review, from sealed predictions."""
import argparse,json,random,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from aes.canonical_json import canonical_json_sha256
from aes.scoring.storage import ScoringResultStore
from aes.data.schema import CRITERIA
from aes.data.privacy import write_private_json
from aes.experiment.packet import verify_packet
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--packet",type=Path,required=True);p.add_argument("--predictions",type=Path,required=True)
p.add_argument("--private-root",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
p.add_argument("--n",type=int,default=10)
a=p.parse_args()
if not a.output.resolve().is_relative_to(a.private_root.resolve()):p.error("Evidence review must stay in private root")
packet=json.loads(a.packet.read_text());verify_packet(packet);pred=json.loads(a.predictions.read_text())
if pred["packet_sha256"]!=packet["packet_sha256"] or pred["prediction_sha256"]!=canonical_json_sha256({k:v for k,v in pred.items() if k!="prediction_sha256"}):p.error("Packet/prediction mismatch")
rec={r["record_key"]:r for r in packet["records"]}
rng=random.Random(2027);keys=set(rng.sample(sorted(rec),min(a.n,len(rec))))
rows=[]
for r in pred["rows"]:
    if r["record_key"] not in keys or r["repeat"]!=1 or not r["eligible"]:continue
    i=next(i for i,x in enumerate(packet["records"]) if x["record_key"]==r["record_key"])
    w=packet["worker_assignments"][r["record_key"]] if packet["workers"]==3 else i%packet["workers"]
    if not (a.private_root/packet["packet_sha256"]/f"worker_{w}"/"scoring").is_dir():continue
    store=ScoringResultStore(a.private_root/packet["packet_sha256"]/f"worker_{w}"/"scoring",private_root=True)
    selected=store.load_result(r["request_id"])["result"]
    for t in CRITERIA:
        cr=selected["criteria"][t]
        rows.append({"record_key":r["record_key"],"condition":r["condition"],"criterion":t,"score":cr["score"],
                     "quotes":cr["quotes"],"justification":cr["justification"],"essay_text":rec[r["record_key"]]["essay_text"],
                     "review_support":None,"review_notes":""})
write_private_json(a.output,{"review_protocol":"Mark supported / partial / unsupported / cannot assess; record why. Never share essay or quote publicly.","rows":rows})
print({"private_review_rows":len(rows),"sampled_essays":len(keys)})
