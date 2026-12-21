#!/usr/bin/env python3
"""Consolidate disjoint sealed scoring worker stores; never reads gold."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from aes.experiment.runner import consolidate
from aes.data.privacy import write_private_json,write_public_json
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--packet",type=Path,required=True);p.add_argument("--private-root",type=Path,required=True)
 p.add_argument("--predictions",type=Path,required=True);p.add_argument("--report",type=Path,required=True)
 p.add_argument("--fallback-reason",help="Operational reason only; predesignated Kaggle 300 if Colab fails, before reviewing scores")
 a=p.parse_args();packet=json.loads(a.packet.read_text())
 if not a.predictions.resolve().is_relative_to(a.private_root.resolve()) or a.report.resolve().is_relative_to(a.private_root.resolve()):
  p.error("Predictions must stay private and report must be separate")
 predictions,public=consolidate(packet,a.private_root,fallback_reason=a.fallback_reason)
 write_private_json(a.predictions,predictions);write_public_json(a.report,public)
 print(json.dumps(public,indent=2))
if __name__=="__main__":main()
