#!/usr/bin/env python3
"""Local sealed analysis. Never send labels, predictions or evidence to external services."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from aes.experiment.analysis import analyze
from aes.data.privacy import write_public_json
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--gold",type=Path,required=True);p.add_argument("--predictions",type=Path,required=True)
 p.add_argument("--human-reference",type=Path);p.add_argument("--output",type=Path,required=True)
 a=p.parse_args()
 gold=json.loads(a.gold.read_text());pred=json.loads(a.predictions.read_text())
 human=json.loads(a.human_reference.read_text()) if a.human_reference else None
 result=analyze(gold,pred,ceiling=human)
 write_public_json(a.output,result)
 print(json.dumps({"status":result["status"],"sample_n":result["sample_n"],"primary":result["primary"]},indent=2))
if __name__=="__main__":main()
