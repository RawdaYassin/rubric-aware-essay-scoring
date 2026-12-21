"""Synthetic-only single model infrastructure, with no model or corpus access."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from aes.backends.base import InferenceBackend,GenerationConfig,success_response,permanent_failure
from aes.backends.hf_models import get_model_spec
from aes.benchmark.synthetic import build_synthetic_canonical_rubric
from aes.canonical_json import canonical_json_sha256
from aes.data.schema import CRITERIA,ID_COLUMN,TEXT_COLUMN,PROMPT_COLUMN
from aes.experiment import packet,runner,analysis
from aes.prompts.templates import PROMPT_VARIANT,prompt_contract_hashes
class FakeRuntime:
    def configuration_sha256(self):return "a"*64
class Fake(InferenceBackend):
    spec=get_model_spec("qwen3-8b");runtime_config=FakeRuntime()
    def __init__(self,fail=False):self.calls=0;self.fail=fail
    @property
    def backend_id(self):return "synthetic-test"
    def generation_config(self,*,max_new_tokens,seed):return GenerationConfig(seed=seed,max_new_tokens=max_new_tokens,do_sample=False)
    def generate(self,request):
        self.calls+=1
        if self.fail:return permanent_failure("mock_failure","Synthetic failure")
        return success_response(json.dumps({"criteria":{c:{"score":3.,"confidence":.8,"justification":"Synthetic", "quotes":["practice improves writing"]} for c in CRITERIA}}))
    def generate_batch(self,requests):return [self.generate(r) for r in requests]
class TestSingleModel(unittest.TestCase):
    def setUp(self):
        self.rubric=build_synthetic_canonical_rubric();digest=canonical_json_sha256(self.rubric)
        for module in (packet,runner):
            x=patch.object(module,"OFFICIAL_RUBRIC_SHA",digest);x.start();self.addCleanup(x.stop)
        self.frame=pd.DataFrame([{ID_COLUMN:f"fake-{i}",TEXT_COLUMN:f"practice improves writing. Synthetic fixture {i}.",PROMPT_COLUMN:"Synthetic prompt", "Overall":3.,**{c:1.+.5*(i%9) for c in CRITERIA}} for i in range(25)])
        self.approval={k:True for k in ("authorized","hosted_processing_approved","license_reviewed","privacy_eligibility_reviewed","rubric_source_reviewed")}
        self.approval.update(scope="development",platform="private_kaggle",candidate="synthetic",date_cairo="synthetic",review_notes="fixture only",sample_n=20)
        self.screen=dict(status="score_feasible",synthetic_only=True,model_id=Fake.spec.model_id,revision=Fake.spec.revision,prompt_variant=PROMPT_VARIANT,prompt_hashes=prompt_contract_hashes(),runtime={"configuration_sha256":"a"*64},profiles=[dict(batch_size=2,all_eligible=True)])
    def make(self):
        return packet.make_packet(self.frame,self.frame,self.rubric,scope="development",n=20,eligible_ids=list(self.frame[ID_COLUMN]),approval=self.approval,screen=self.screen,batch_size=2,workers=2)
    def test_approval_and_tampering(self):
        self.approval["authorized"]=False
        with self.assertRaises(ValueError):self.make()
        self.approval["authorized"]=True
        p,g,m=self.make()
        self.assertEqual(len(p["records"]),20);self.assertFalse("scores" in p["records"][0])
        p["records"][0]["scores"]=[3.]*6
        with self.assertRaises(ValueError):packet.verify_packet(p)
    def test_complete_resume_and_failure(self):
        p,_,_=self.make()
        self.assertEqual(len(runner.schedule(p,0)),30)
        self.assertEqual(len(runner.schedule(p,1)),30)
        self.assertFalse(set(runner.schedule(p,0))&set(runner.schedule(p,1)))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for w in range(2):
                b=Fake(fail=w==1);runner.run_worker(p,b,root,w);self.assertEqual(b.calls,30)
                runner.run_worker(p,b,root,w);self.assertEqual(b.calls,30)
            pred,report=runner.consolidate(p,root)
            self.assertEqual(len(pred["rows"]),60);self.assertEqual(report["eligible_requests"],30)
            self.assertFalse(report["pilot_score_gate_passed"])
    def test_qwk_and_pair(self):
        y=np.tile(np.array([1,1.5,2,3,4,5])[:,None],(1,6))
        self.assertTrue(np.allclose(analysis.qwk(y,y),1))
        self.assertTrue(np.allclose(analysis.qwk(y,np.ones_like(y)*3),0))
        v=analysis.contrast(y,y,np.ones_like(y)*3,B=99,P=99)
        self.assertAlmostEqual(v["delta_macro_qwk"],1)
        self.assertEqual(analysis.holm_two(.01,.03),[.02,.03])
    def test_heldout_analysis_synthetic(self):
        rows=[{"record_key":str(i),"scores":[1.+.5*(i%9)]*6} for i in range(20)]
        gold=dict(scope="test",packet_sha256="synthetic",criteria=list(CRITERIA),rows=rows,mean_baseline=[3.]*6,repeat_keys=["0","1","2"])
        gold["gold_sha256"]=canonical_json_sha256(gold)
        predictions=[]
        for row in rows:
            for repeat in range(1,4 if row["record_key"] in gold["repeat_keys"] else 2):
                for c in ("full","names","shuffled"):
                    predictions.append(dict(record_key=row["record_key"],condition=c,repeat=repeat,eligible=True,scores=row["scores"] if c=="full" else [3.]*6,schema_compliant=True,evidence_exact=[True]*6))
        pred=dict(scope="test",packet_sha256="synthetic",criteria=list(CRITERIA),rows=predictions);pred["prediction_sha256"]=canonical_json_sha256(pred)
        r=analysis.analyze(gold,pred,B=99,P=99)
        self.assertEqual(r["sample_n"],20);self.assertEqual(r["repeat_subset_n"],3)
        self.assertAlmostEqual(r["primary"]["full_vs_names"]["delta_macro_qwk"],1)
if __name__=="__main__":unittest.main()
