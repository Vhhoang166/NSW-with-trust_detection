import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest
import numpy as np
from rate_estimation_setup import (REGIMES,generate_block,rng,probability_schedule,
    independent_observations,stationary_ar1,CalibratedCDF,external_sets)


class Week7Tests(unittest.TestCase):
    def test_exact_four_case_design(self):
        self.assertEqual(REGIMES,('fixed_iid','varying_independent','fixed_ar1','varying_ar1'))

    def test_combined_case_reuses_changing_labels_and_ar1_noise(self):
        a=generate_block(42,0,0,0)
        for key in ['labels','p_t','target_pbar','realized_rate']:
            np.testing.assert_array_equal(a['varying_ar1__'+key],a['varying_independent__'+key])
        np.testing.assert_array_equal(a['varying_ar1__noise'],a['fixed_ar1__noise'])
        self.assertFalse(np.array_equal(a['varying_ar1__noise'],a['varying_independent__noise']))

    def test_formal_combined_observation_equation(self):
        a=generate_block(42,0,0,0)
        labels=rng(42,0,0,0,14).random(2000)<probability_schedule(2000)
        noise=stationary_ar1(rng(42,0,0,0,15).normal(size=2000),.8)
        expected=np.clip(np.where(labels,.52,.63)+.14*noise,0,1)
        np.testing.assert_array_equal(a['varying_ar1__labels'],labels)
        np.testing.assert_allclose(a['varying_ar1__mixture'],expected,rtol=0,atol=1e-15)

    def test_combined_target_is_prefix_average(self):
        a=generate_block(42,0,0,0)
        for n in [50,667,668,1000,1334,1335,2000]:
            self.assertAlmostEqual(a['varying_ar1__target_pbar'][n-1],probability_schedule(2000)[:n].mean())
        self.assertNotAlmostEqual(a['varying_ar1__target_pbar'][999],a['varying_ar1__p_t'][999])

    def test_rho_zero_reduces_combined_to_changing_independent(self):
        a=generate_block(42,0,0,0,rho=0)
        np.testing.assert_array_equal(a['varying_ar1__mixture'],a['varying_independent__mixture'])
        self.assertTrue(independent_observations('varying_ar1',0))

    def test_no_dependent_primary_confidence_set(self):
        a=generate_block(42,0,0,0)
        self.assertFalse(independent_observations('varying_ar1',.8))
        r=external_sets(CalibratedCDF(a['cal_h'],a['cal_g']),a['varying_ar1__mixture'],False)
        self.assertFalse(r['rate_ci_guarantee']);self.assertIsNone(r['rate_ci_low'])
        self.assertEqual(r['rate_ci_status'],'not_available_dependent_observations')

    def test_unknown_regime_rejected(self):
        with self.assertRaises(ValueError):independent_observations('unknown',.8)


if __name__=='__main__':unittest.main()
