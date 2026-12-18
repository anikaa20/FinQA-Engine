# Tests for program execution, answer validation and prediction alignment.
import unittest

from src.reproduction.executor import execute
from src.reproduction.evaluation import CONFIG, index, read, records, report


class Execution(unittest.TestCase):
    def test_steps(self):
        out = execute("subtract(125, 100), divide(#0, 100)")
        self.assertEqual(out["answer"], .25)
        self.assertEqual(out["trace"][1]["resolved"], [25, 100])
        self.assertEqual(execute("divide(1, 3), multiply(#0, 3)")["answer"], 1)
        self.assertEqual(execute("greater(1,000, const_m1)")["answer"], "yes")
        self.assertEqual(execute("exp(10%, 2)")["answer"], .01)

    def test_rows(self):
        for op, value in zip(["min", "max", "sum", "average"], [1, 3, 4, 2]):
            self.assertEqual(execute(f"table_{op}(net, total, none)",
                                     [["net, total", "$1", "3 (b)"]])["answer"], value)

    def test_failures(self):
        for p, code in [
            ("add(1, 2),", "syntax"), ("add(1)", "syntax"),
            ("sqrt(1, 2)", "unsupported_operation"),
            ("add(#0, 2)", "invalid_reference"), ("divide(1, #x)", "invalid_reference"),
            ("multiply(foo, 1)", "non_numeric"), ("exp(-1, 0.5)", "non_finite"),
            ("table_sum(foo, none)", "missing_row"), ("table_sum(foo, 2)", "invalid_table_operand"),
            ("add(1, 2), divide(#0, 0)", "division_by_zero")]:
            out = execute(p)
            self.assertIsNone(out["answer"])
            self.assertEqual(out["error"]["code"], code)
            self.assertEqual(len(out["trace"]), out["error"]["step"])

    def test_dev_executor_control(self):
        for row in records(read(CONFIG), "dev"):
            qa = row["qa"]
            out = execute(qa["program"], row["table"])
            self.assertIsNone(out["error"], row["id"])
            self.assertEqual(out["answer"], qa["exe_ans"], row["id"])

    def test_boundary(self):
        row = dict(id="x", pre_text=[], post_text=[], table=[], qa=dict(question="?", exe_ans=1),
                   table_retrieved=["leak"])
        self.assertEqual(report(row), dict(id="x", pre_text=[], post_text=[], table=[], qa={"question": "?"}))
        for bad in ([row, row], [], [{"id": "y"}]):
            with self.assertRaises(ValueError):
                index(bad, ["x"])
