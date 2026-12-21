#!/usr/bin/env python3
"""LOCAL ONLY: prepare authorized packet; keep gold and ID/strata manifests local."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from aes.config import get_paths,load_json
from aes.data.loader import load_development_only,load_ellipse
from aes.rubrics.extraction import extract_rubric_from_docx
from aes.experiment.packet import require_approval,validate_screen,make_packet
from aes.data.privacy import private_output_path,write_private_json,write_public_json,public_output_path
from aes.prompts.templates import PROMPT_VARIANT
from aes.canonical_json import canonical_json_sha256
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope",choices=("development","test"),required=True)
    p.add_argument("--authorization",type=Path,required=True)
    p.add_argument("--eligible-ids",type=Path,required=True,help="Private JSON list of manually approved IDs from exact split")
    p.add_argument("--screen",type=Path,required=True)
    p.add_argument("--pilot-report",type=Path,help="Required for test sampling")
    p.add_argument("--n",type=int,required=True)
    p.add_argument("--batch-size",type=int,required=True)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--repeat-n",type=int,default=50)
    p.add_argument("--corpus-dir",type=Path)
    a=p.parse_args()
    approval=load_json(a.authorization); screen=load_json(a.screen)
    # All gates evaluated BEFORE opening either corpus split.
    require_approval(approval,a.scope,a.n);validate_screen(screen,a.batch_size)
    if a.workers==3 and (a.scope!="test" or a.n!=500 or a.batch_size!=1 or a.repeat_n!=50 or approval.get("platform")!="private_kaggle_colab"):p.error("Three-worker plan requires approved Kaggle+Colab 500/50/batch1")
    if a.scope=="test":
        if a.pilot_report is None: p.error("Reviewed complete development pilot report required")
        pilot=load_json(a.pilot_report)
        if pilot.get("scope")!="development" or not pilot.get("execution_complete") or not pilot.get("pilot_score_gate_passed"):
            p.error("Development pilot did not pass the score gate")
        if pilot.get("prompt_variant")!=PROMPT_VARIANT or pilot.get("screen_sha256")!=canonical_json_sha256(screen):
            p.error("Pilot identity differs from the proposed held-out configuration")
    eligible=json.loads(a.eligible_ids.read_text())
    if not isinstance(eligible,list) or any(not isinstance(i,str) for i in eligible):p.error("Eligibility must be JSON list of reviewed IDs")
    paths=get_paths(corpus_dir=a.corpus_dir)
    dev=load_development_only(corpus_dir=paths.corpus_dir)
    frame=dev.development if a.scope=="development" else load_ellipse(corpus_dir=paths.corpus_dir,include_raw=False).test
    config=load_json(paths.root/"config/rubric.json")
    extracted=extract_rubric_from_docx(paths.corpus_dir/config["source"]["filename"],expected_sha256=config["source"]["documented_sha256"])
    packet,gold,manifest=make_packet(frame,dev.development,extracted.rubric,scope=a.scope,n=a.n,
        eligible_ids=eligible,approval=approval,screen=screen,batch_size=a.batch_size,workers=a.workers,repeat_n=a.repeat_n)
    target=private_output_path(paths,"experiment",a.scope,packet["packet_sha256"][:16])
    target.mkdir(parents=True,exist_ok=True)
    write_private_json(target/"scorer_packet.json",packet)
    write_private_json(target/"gold_LOCAL_ONLY.json",gold)
    write_private_json(target/"manifest_LOCAL_ONLY.json",manifest)
    # Explicit receipt only: real scoring requires a separate cloud authorization.
    public={"scope":a.scope,"sample_n":a.n,"packet_sha256":packet["packet_sha256"],"manifest_sha256":packet["manifest_sha256"],
            "prompt_variant":PROMPT_VARIANT,"batch_size":a.batch_size,"workers":a.workers,
            "repeat_subset_n":len(packet["repeat_keys"]),"test_execution_authorized":False}
    write_public_json(public_output_path(paths,"experiment",f"{a.scope}_packet_provenance.json"),public)
    print(json.dumps(public,indent=2))
    print("PRIVATE folder:",target)
    print("Transfer ONLY scorer_packet.json, only if processing authorization permits. Never transfer gold or private manifest.")
if __name__=="__main__":main()
