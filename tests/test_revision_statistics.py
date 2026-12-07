"""Regression checks for sampling units and exact paired inference."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from run_revision_experiments import subject_values, paired_summary

class StatisticsTests(unittest.TestCase):
    def test_equal_record_weight_before_subject_inference(self):
        rows=[dict(dataset="x",context_s=2,subject="s1",recording="r1",error=1) for _ in range(100)]
        rows += [dict(dataset="x",context_s=2,subject="s1",recording="r2",error=9),
                 dict(dataset="x",context_s=2,subject="s2",recording="r3",error=20)]
        self.assertEqual(subject_values(rows,"x",2,"error"),{"s1":5.,"s2":20.})

    def test_exact_sign_test_uses_subject_count(self):
        result=paired_summary({str(i):2. for i in range(8)},{str(i):1. for i in range(8)})
        self.assertEqual(result["n_subjects"],8)
        self.assertEqual(result["exact_sign_p"],2/256)
        self.assertEqual(result["mean_paired_reduction"],1.)
        self.assertEqual(result["ci95_low"],1.)

    def test_identical_pairs_have_no_direction_evidence(self):
        self.assertEqual(paired_summary({"a":1.},{"a":1.})["exact_sign_p"],1.)

if __name__=="__main__":unittest.main()
