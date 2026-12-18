# Tests for strict answer parsing, JSON program validation and evidence isolation.
import json
import unittest

from src.extensions.compare import direct, evaluate_one, prompt, validate
from src.extensions.model_comparison import context


class LanguageModelTests(unittest.TestCase):
    def test_direct(self):
        self.assertEqual(direct("12.5%"),0.125)
        self.assertEqual(direct("1,200.123456"),1200.12346)
        self.assertEqual(direct("YES"),"yes")
        for s in ["4 or 5","NaN","1/3",""]:
            self.assertIsNotNone(evaluate_one(s,"direct",[])["error"])

    def test_program(self):
        raw = '{"steps":[{"operation":"subtract","arguments":[125,100]},' \
              '{"operation":"divide","arguments":["#0",100]}]}'
        result = evaluate_one(raw,"program",[])
        self.assertEqual(result["answer"],.25)
        self.assertEqual(result["execution"]["answer"],.25)

    def test_reject(self):
        for op,args in [("eval",[1,2]),("add",["#0",1]),("add",[True,1]),
                        ("add",[1]),("table_max",["a","none"]),("add",["1), add(1",2])]:
            with self.assertRaises(ValueError):
                validate(json.dumps(dict(steps=[dict(operation=op,arguments=args)])),[])
        for raw in ['{}','{"steps":[]}',"prose", '{"steps":[{"operation":"divide","arguments":[1,0]}]}']:
            self.assertIsNotNone(evaluate_one(raw,"program",[])["error"])

    def test_table(self):
        raw = '{"steps":[{"operation":"table_sum","arguments":["sales","none"]}]}'
        self.assertEqual(evaluate_one(raw,"program",[["sales","2","5"]])["answer"],7)

    def test_isolation(self):
        r = dict(id="x",pre_text=["shown","secret"],post_text=[],table=[["","year"],["cost","3"]],
                 qa=dict(question="how much?",gold_inds={"text_1":"secret"},program="secret",exe_ans="secret"))
        ex = context(r,["text_0"])
        for mode in ["program","direct"]:
            self.assertNotIn("secret",prompt(ex,mode))
            self.assertIn("shown",prompt(ex,mode))

