# Tests for error flags, question grouping and paired uncertainty estimates.
import unittest
from src.extensions.error_analysis import classify, dimensions, paired, scaled
from src.extensions.retriever_ablation import answer
from src.reproduction.evaluation import report


class ErrorAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.qa = dict(question="What percent change from 2011 to 2012?",
                       gold_inds={"table_2":"x","text_1":"y"},
                       program="subtract(125, 100), divide(#0, 100)",exe_ans=.25)

    def test_isolated(self):
        row = report(dict(id="x",qa=self.qa,pre_text=[],table=[],post_text=[]))
        self.assertEqual(row["qa"],{"question":self.qa["question"]})

    def test_buckets(self):
        groups = dimensions(self.qa)
        for key in ("steps:2","facts:2","source:mixed","change_over_time:True",
                    "percentage:True","contains:subtract","final:divide"):
            self.assertIn(key,groups)

    def test_multiple(self):
        labels = classify("x",self.qa,"finqanet","divide(125, 5)",25,{"text_1"})
        for name in ("wrong_value_selection","retrieval_failure","numerical_formatting","step_count"):
            self.assertIn(name,labels)
        self.assertFalse(scaled(0,0,100))
        self.assertIn("unit_or_scale",classify("x",self.qa,"direct",None,250,set()))

    def test_order(self):
        labels = classify("x",self.qa,"finqanet","divide(125, 100), subtract(#0, 100)",-98.75,set())
        self.assertIn("wrong_operation_order",labels)
        self.assertNotIn("wrong_value_selection",labels)
        self.assertIn("operand_order",classify("x",self.qa,"finqanet",
            "subtract(100, 125), divide(#0, 100)",-.25,set()))

    def test_official(self):
        self.assertEqual(answer(self.qa["program"],[]),.25)
        self.assertIsNone(answer("divide(2, 0)",[]))
        self.assertEqual(classify("x",self.qa,"program",None,None,set()),["invalid_program"])

    def test_pairing(self):
        a,b = {"x":True,"y":False},{"y":False,"x":False}
        self.assertEqual(paired(a,b)["delta_pp"],50)
        self.assertEqual(paired(a,a)["ci_pp"],[0,0])
        self.assertEqual(paired(a,b),paired(a,b))
        with self.assertRaises(ValueError):
            paired(a,{"x":True})

