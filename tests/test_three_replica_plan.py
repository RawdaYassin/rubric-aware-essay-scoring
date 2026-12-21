"""Synthetic only: verify 300/200 allocation, exact coverage and operational fallback."""
import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from aes.benchmark.synthetic import build_synthetic_canonical_rubric
from aes.canonical_json import canonical_json_sha256
from aes.data.schema import CRITERIA,ID_COLUMN,TEXT_COLUMN,PROMPT_COLUMN
from aes.experiment import packet,runner,analysis
from aes.benchmark.state import BenchmarkStateStore
from aes.backends.hf_models import get_model_spec
from aes.prompts.templates import PROMPT_VARIANT,prompt_contract_hashes
class TestCrossPlatform(unittest.TestCase):
    def test_schedule_consolidation_and_fallback(self):
        r=build_synthetic_canonical_rubric();h=canonical_json_sha256(r)
        f=pd.DataFrame([{ID_COLUMN:f"fake-{i}",TEXT_COLUMN:f"Synthetic test fixture {i}.",PROMPT_COLUMN:f"Prompt {i%3}","Overall":1.+.5*(i%9),**{c:1.+.5*(i%9) for c in CRITERIA}} for i in range(600)])
        approval={k:True for k in ("authorized","hosted_processing_approved","license_reviewed","privacy_eligibility_reviewed","rubric_source_reviewed","pilot_reviewed","precision_reviewed","held_out_sampling_authorized")}
        approval.update(scope="test",platform="private_kaggle_colab",candidate="synthetic",date_cairo="synthetic",review_notes="fixture only",sample_size_rationale="fixture only",sample_n=500,repeat_subset_n=50)
        model=get_model_spec("qwen3-8b")
        screen=dict(status="score_feasible",synthetic_only=True,model_id=model.model_id,revision=model.revision,prompt_variant=PROMPT_VARIANT,prompt_hashes=prompt_contract_hashes(),runtime={"configuration_sha256":"a"*64},profiles=[dict(batch_size=1,all_eligible=True)])
        with patch.object(packet,"OFFICIAL_RUBRIC_SHA",h),patch.object(runner,"OFFICIAL_RUBRIC_SHA",h):
            p,g,_=packet.make_packet(f,f,r,scope="test",n=500,eligible_ids=list(f[ID_COLUMN]),approval=approval,screen=screen,batch_size=1,workers=3,repeat_n=50)
            self.assertEqual([len(runner.schedule(p,w)) for w in range(3)],[600,600,600])
            sets=[{k for k,c,rep in runner.schedule(p,w)} for w in range(3)]
            self.assertEqual([len(v) for v in sets],[150,150,200]);self.assertFalse(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
            self.assertEqual(set(g["kaggle_fallback_keys"]),sets[0]|sets[1])
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                for w in range(3):
                    store=BenchmarkStateStore(root/p["packet_sha256"]/f"worker_{w}"/"batch_state")
                    m={"packet_sha256":p["packet_sha256"],"worker":w,"worker_count":3,"batch_size":1,"runtime_sha256":"a"*64,"generation_sha256":"b"*64,"unit_count":600}
                    store.write_manifest(m)
                    bykey={v["record_key"]:v["scores"] for v in g["rows"]}
                    rows=[dict(record_key=k,condition=c,repeat=rep,eligible=True,scores=bykey[k] if c=="full" else [3.]*6,schema_compliant=True,evidence_exact=[True]*6,regenerations=0,transport_retries=0) for k,c,rep in runner.schedule(p,w)]
                    store.write_document("predictions",("predictions.json",),{"worker_manifest":m,"rows":rows,"recorded_seconds_lower_bound":1})
                pred,report=runner.consolidate(p,root)
                self.assertEqual(report["sample_n"],500);self.assertEqual(len(pred["rows"]),1800)
                result=analysis.analyze(g,pred,B=9,P=9);self.assertEqual(result["sample_n"],500)
                pred,report=runner.consolidate(p,root,fallback_reason="Synthetic operational interruption")
                self.assertEqual(report["sample_n"],300);self.assertEqual(len(pred["rows"]),1200)
                result=analysis.analyze(g,pred,B=9,P=9);self.assertEqual(result["sample_n"],300)
if __name__=="__main__":unittest.main()
