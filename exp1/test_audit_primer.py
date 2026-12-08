"""Guard the independent reading when a later Primer edit reuses an existing number."""
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_primer import slide_signature


class QuantitativeTextTests(unittest.TestCase):
    def test_number_stays_bound_to_its_comparison(self):
        claim = "<p>Trained weights use {{fact:x.hk.a}}, random weights use {{fact:x.hk.b}}.</p>"
        wrong = claim.replace("Trained weights", "Random weights", 1)
        self.assertNotEqual(slide_signature(claim), slide_signature(wrong))
        self.assertNotEqual(slide_signature(claim), slide_signature(claim.replace("x.hk.a", "x.hk.unknown")))

    def test_new_numbers_and_dataset_attributes_require_review(self):
        claim = "<p>Compare the trails.</p>"
        for addition in ("<p>The model retains twice as many modes.</p>", "<p>The effect is tenfold.</p>", "<p>There are 101 modes.</p>", "<p>There are nineteen modes.</p>",
                         '<figure data-layer="4"></figure>', '<img alt="94 modes">'):
            with self.subTest(addition=addition):
                self.assertNotEqual(slide_signature(claim), slide_signature(claim + addition))

    def test_reflow_and_inline_style_can_change(self):
        base = "<p>Compare the <i>two</i> trails.</p>"
        new = "<p class='note'>Compare the\n<b>two</b> trails.</p>"
        self.assertEqual(slide_signature(base), slide_signature(new))


if __name__ == "__main__":
    unittest.main()
