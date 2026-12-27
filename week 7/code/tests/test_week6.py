import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest
import numpy as np
from rate_estimation_setup import *
from rate_estimation_experiment import summarize,binomial_interval


class Week6Tests(unittest.TestCase):
    def test_phase_lengths_and_final_matched_target(self):
        p=probability_schedule(2000)
        np.testing.assert_array_equal(p[:667],.8)
        np.testing.assert_array_equal(p[667:1334],.2)
        np.testing.assert_array_equal(p[1334:],.5)
        self.assertAlmostEqual(float(p.mean()),.5)

    def test_prefix_target_is_time_weighted_not_phase_average(self):
        p=probability_schedule(2000)
        self.assertAlmostEqual(float(p[:1000].mean()),(.8*667+.2*333)/1000)
        self.assertNotAlmostEqual(float(p[:1000].mean()),(.8+.2)/2)

    def test_phase_boundary_checkpoints(self):
        c=checkpoints(2000)
        for n in [50,667,668,1334,1335,2000]:self.assertIn(n,c)
        self.assertNotIn(0,c)

    def test_stationary_ar1_recurrence(self):
        e=np.array([.3,-.2,.7,.1])
        z=stationary_ar1(e,.8)
        self.assertEqual(z[0],e[0])
        np.testing.assert_allclose(z[1:],.8*z[:-1]+.6*e[1:])

    def test_rho_zero_is_identical_independent_noise(self):
        e=np.random.default_rng(1).normal(size=100)
        np.testing.assert_array_equal(stationary_ar1(e,0),e)

    def test_ar1_moments_and_correlation(self):
        z=stationary_ar1(np.random.default_rng(42).normal(size=100000),.8)
        self.assertAlmostEqual(float(z.mean()),0,delta=.04)
        self.assertAlmostEqual(float(z.var()),1,delta=.05)
        self.assertAlmostEqual(autocorrelation(z,1),.8,delta=.02)

    def test_invalid_configs(self):
        for rho in [-.1,1]:
            with self.assertRaises(ValueError):stationary_ar1(np.ones(10),rho)
        with self.assertRaises(ValueError):generate_block(1,0,0,0,n=49)

    def test_paired_labels_and_calibration(self):
        a=generate_block(3,0,0,0)
        np.testing.assert_array_equal(a['fixed_iid__labels'],a['fixed_ar1__labels'])
        self.assertFalse(np.array_equal(a['fixed_iid__mixture'],a['fixed_ar1__mixture']))
        self.assertEqual(len({sha(a[k]) for k in ['reference','cal_h','cal_g']}),3)

    def test_reproducible_blocks_and_separate_namespaces(self):
        a=generate_block(4,0,0,0,n=100)
        b=generate_block(4,0,0,0,n=100)
        for k in a:np.testing.assert_array_equal(a[k],b[k])
        for phase,h in [(1,0),(0,1)]:
            c=generate_block(4,phase,0,h,n=100)
            self.assertNotEqual(sha(a['reference']),sha(c['reference']))

    def test_target_and_realized_rate_are_separate(self):
        a=generate_block(4,0,0,0,n=2000)
        p=a['varying_independent__p_t'];labels=a['varying_independent__labels']
        self.assertAlmostEqual(a['varying_independent__target_pbar'][-1],p.mean())
        self.assertAlmostEqual(a['varying_independent__realized_rate'][-1],labels.mean())
        self.assertNotAlmostEqual(float(labels.mean()),float(p.mean()))

    def test_grid_set_contains_iid_dkw_set(self):
        a=generate_block(5,0,0,0,n=500)
        model=CalibratedCDF(a['cal_h'],a['cal_g'])
        r=external_sets(model,a['fixed_iid__mixture'],True)
        self.assertTrue(r['rate_ci_guarantee'])
        self.assertLessEqual(r['rate_ci_low'],r['diagnostic_iid_low'])
        self.assertGreaterEqual(r['rate_ci_high'],r['diagnostic_iid_high'])

    def test_dependence_does_not_inherit_independent_interval(self):
        a=generate_block(5,0,0,0,n=500)
        model=CalibratedCDF(a['cal_h'],a['cal_g'])
        r=external_sets(model,a['fixed_ar1__mixture'],False)
        self.assertFalse(r['rate_ci_guarantee'])
        self.assertIsNone(r['rate_ci_low']);self.assertIsNone(r['rate_ci_high'])
        self.assertEqual(r['rate_ci_status'],'not_available_dependent_observations')
        self.assertIsNotNone(r['diagnostic_iid_low'])

    def test_exact_mixture_identity_with_time_average(self):
        p=probability_schedule(100)
        h=np.array([.1,.3,.7]);g=np.array([.2,.8,.95])
        expected=((1-p[:,None])*h+p[:,None]*g).mean(axis=0)
        np.testing.assert_allclose(expected,(1-p.mean())*h+p.mean()*g)

    def test_exact_cdf_constraint_inversion(self):
        h=np.array([0.,.2,.6,1.]);g=np.array([0.,.7,.9,1.])
        for p in [0,.2,.5,.75,1]:
            lo,hi,status=invert_cdf_constraints((1-p)*h+p*g,h,g,0,0,0)
            self.assertEqual(status,'ok');self.assertAlmostEqual(lo,p);self.assertAlmostEqual(hi,p)

    def test_failure_denominators_and_error_target(self):
        base=dict(scenario='x',regime='varying_independent',n_observations=50,method='sumpe_estimated',
            target_pbar=.8,realized_rate=.7)
        rows=[dict(base,status='ok',attack_rate_estimate=.75,signed_error=-.05),
              dict(base,status='failed',attack_rate_estimate=None,signed_error=None)]
        r=summarize(rows)[0]
        self.assertEqual((r['attempted'],r['successful'],r['failures']),(2,1,1))
        self.assertAlmostEqual(r['mae'],.05)
        self.assertIsNone(r['mean_output_ci_low'])

    def test_estimator_interface_never_needs_truth(self):
        a=generate_block(3,0,0,0,n=100)
        rows=estimate_prefix(a['fixed_iid__mixture'],a['reference'],
            HistogramAcceptance(a['cal_h'],a['cal_g']),CalibratedCDF(a['cal_h'],a['cal_g']),3,True)
        self.assertEqual({r['method'] for r in rows},set(METHODS))
        self.assertTrue(all(not r['own_method_ci_available'] for r in rows))

    def test_exact_coverage_interval(self):
        lo,hi=binomial_interval(200,200)
        self.assertLess(lo,1);self.assertEqual(hi,1)


if __name__=='__main__':unittest.main()
