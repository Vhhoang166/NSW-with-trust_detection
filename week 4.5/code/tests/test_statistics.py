"""Tests for independent-trial intervals and safe legacy CSV migration."""
import csv
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
from scipy.stats import t
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from statistics_utils import mean_ci, csv_half_width, refresh_legacy_intervals, CI_METHOD

class IntervalTests(unittest.TestCase):
    def test_sample_sd_and_student_t_with_three_trials(self):
        mean, half=mean_ci([1.,2.,3.])
        self.assertEqual(mean,2.)
        self.assertAlmostEqual(half,4.302652729696142/math.sqrt(3),10)

    def test_single_trial_is_not_a_zero_width_confidence_interval(self):
        self.assertEqual(mean_ci([.8])[0],.8)
        self.assertTrue(math.isnan(mean_ci([.8])[1]))
        self.assertIsNone(csv_half_width([.8]))

    def test_equal_replicated_outcomes_have_zero_observed_variance(self):
        self.assertEqual(mean_ci([2.,2.,2.]),(2.,0.))

    def test_invalid_sample_rejected(self):
        for values in ([],[float('nan')],[float('inf')],[[1,2]]):
            with self.subTest(values=values),self.assertRaises(ValueError):mean_ci(values)

    def test_legacy_conversion_is_once_only_and_preserves_mean_strings(self):
        for n in (1,3,10):
            with self.subTest(n=n),tempfile.TemporaryDirectory() as tmp:
                d=Path(tmp); values=np.arange(n,dtype=float)+.13
                old=1.96*values.std()/math.sqrt(n)
                p=d/'online_progress.csv'
                p.write_text(f'trials,nsw_ratio_mean,nsw_ratio_ci95\n{n},0.50000000000000001,{old}\n')
                (d/'run_metadata.json').write_text(json.dumps({'source_sha256':{'historical':'abc'}}))
                self.assertTrue(refresh_legacy_intervals(d))
                with p.open() as handle:
                    row=list(csv.DictReader(handle))[0]
                self.assertEqual(row['nsw_ratio_mean'],'0.50000000000000001')
                if n>1:self.assertAlmostEqual(float(row['nsw_ratio_ci95']),mean_ci(values)[1])
                else:self.assertEqual(row['nsw_ratio_ci95'],'')
                snapshot=p.read_bytes()
                self.assertFalse(refresh_legacy_intervals(d))
                self.assertEqual(snapshot,p.read_bytes())
                self.assertEqual(json.loads((d/'run_metadata.json').read_text())['source_sha256'],{'historical':'abc'})

if __name__=='__main__':unittest.main()
