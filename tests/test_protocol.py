import unittest
from pathlib import Path
from rsfaith_bench.answer import split_response
from rsfaith_bench.data import load_items
from rsfaith_bench.evaluate import evaluate_item
from rsfaith_bench.ontology import load_ontology
from rsfaith_bench.report import summarize_records

ROOT = Path(__file__).resolve().parents[1]
class ProtocolTests(unittest.TestCase):
    def test_packaged_ontology_loads(self):
        ontology = load_ontology()
        self.assertEqual(ontology.canonical_object("vehicles"), "vehicle")
        self.assertEqual(ontology.canonical_relation("to the left of"), "left_of")
    def test_markdown_answer_preserves_evidence(self):
        p = split_response("Evidence: Three ships. **Answer:** B")
        self.assertEqual(p["final_answer"], "B")
        self.assertEqual(p["evidence_text"], "Three ships.")
    def test_pooled_precision(self):
        rows = [{"model_name":"m", "metrics":{"num_supported":s,"num_contradicted":c}}
                for s,c in [(1,0),(1,9)]]
        self.assertEqual(summarize_records(rows,("model_name",))[0]["CP"],18.18)
    def test_all_released_gold_contracts(self):
        items = load_items(ROOT / "RSFaith-Bench_subset")
        self.assertEqual(len(items),600)
        ontology=load_ontology()
        for item in items:
            with self.subTest(question=item["question_id"]):
                row=evaluate_item(item,{"final_answer":item["answer"],"claims":item["support"]},ontology=ontology)
                self.assertTrue(row["metrics"]["fa"])
    def test_wrong_location_refutes_correct_count(self):
        item=next(i for i in load_items(ROOT / "RSFaith-Bench_subset") if i["question_id"]=="RSF-Q00000841")
        row=evaluate_item(item,{"final_answer":"12", "claims":[
            {"type":"Counting","subject":"vehicle","quantity":12},
            {"type":"Location","subject":"vehicle","location":"top-left","value":True}]})
        self.assertTrue(row["metrics"]["C-CUR"])
        self.assertFalse(row["metrics"]["fa"])
if __name__ == "__main__": unittest.main()
