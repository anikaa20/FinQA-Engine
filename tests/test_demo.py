# Tests for Streamlit interactions and saved model replay.
import hashlib
import json
import unittest
from streamlit.testing.v1 import AppTest
from src.extensions import demo


class DemoTests(unittest.TestCase):
    def test_replay(self):
        refs,saved,raw = demo.load()
        self.assertEqual(len(refs),883)
        # Fingerprints of the original per-ID answers and failure flags.
        expected = {
            "direct":"b34bc1d74328b5e07bed96f5570753fdfe0862a5a0b32cf3a8fe99b495f9a799",
            "program":"b98b4262360de0b441a679dd158ced4a1199bbf1deb73066c53c179d9d77f7d1",
            "finqanet":"4ceaf370b334ef293e19a6d34ee6eac41233922c8f04c58937c54b68ab6bbb94",
        }
        for mode,digest in expected.items():
            values = []
            for k in sorted(refs):
                table = refs[k]["table"]
                if mode=="finqanet":
                    result = demo.finqa(saved[k],table)
                else:
                    result = demo.evaluate_one(raw[mode][k]["raw"],mode,table)
                values.append([k,result["answer"],bool(result["error"])])
            self.assertEqual(hashlib.sha256(json.dumps(values).encode()).hexdigest(),digest)

    def test_interaction(self):
        ui = AppTest.from_file("app.py",default_timeout=30).run()
        self.assertFalse(ui.exception)
        self.assertEqual([x.value for x in ui.metric],["-0.07443","-0.07443","-0.1"])
        self.assertTrue(ui.dataframe)
        ui.button[0].click().run()
        self.assertFalse(ui.exception)
        self.assertTrue(any("Completed in" in c.value for c in ui.caption))
        ui.radio[0].set_value("JSON program").run()
        self.assertTrue(any("Program rejected" in e.value for e in ui.error))
        self.assertFalse(any("Completed in" in c.value for c in ui.caption))
        ui.radio[0].set_value("Direct answer").run()
        for group in ("Both answers correct","Table operations","Multi-step reasoning",
                      "FinQANet execution failure"):
            ui.selectbox[0].select(group).run()
            self.assertFalse(ui.exception)
            if group=="Both answers correct":
                self.assertEqual(len(ui.success),2)
        self.assertTrue(any("execution failed" in e.value for e in ui.error))

