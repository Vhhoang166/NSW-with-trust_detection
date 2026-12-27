import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest
import numpy as np
from rate_estimation import *
from rate_estimation_experiment import summarize,binomial_exact_interval


class RateTests(unittest.TestCase):
    def test_iid_sample_generation_and_stream_separation(self):
        a=sample_history(1,0,0,0,.5,SCENARIOS[0],2000,4000)
        b=sample_history(1,0,0,0,.5,SCENARIOS[0],2000,4000)
        for name in a:np.testing.assert_array_equal(a[name],b[name])
        self.assertEqual(len({sha(a[k]) for k in ['reference','cal_h','cal_g','mixture']}),4)
        # Bernoulli class count is not forced to exactly n*p.
        self.assertNotEqual(a['labels'].sum(),1000)
        c=sample_history(1,0,0,1,.5,SCENARIOS[0],2000,4000)
        self.assertNotEqual(sha(a['mixture']),sha(c['mixture']))

    def test_clipped_moments(self):
        x=clipped_sample(np.random.default_rng(2),300000,.8,.14)
        mean,sd=clipped_moments(.8,.14)
        self.assertAlmostEqual(x.mean(),mean,delta=.001)
        self.assertAlmostEqual(x.std(),sd,delta=.001)

    def test_exact_cdf_inversion_including_boundaries(self):
        h=np.array([0.,.1,.4,1.]);g=np.array([0.,.6,.9,1.])
        for p in RATES:
            f=(1-p)*h+p*g
            low,high,status=invert_cdf_constraints(f,h,g,0,0,0)
            self.assertEqual(status,'ok')
            self.assertAlmostEqual(low,p);self.assertAlmostEqual(high,p)

    def test_inversion_with_unequal_uncertainty_matches_grid(self):
        f=np.array([.2,.8]);h=np.array([.1,.6]);g=np.array([.8,.9])
        ef,eh,eg=.02,.01,.03
        low,high,status=invert_cdf_constraints(f,h,g,ef,eh,eg)
        grid=np.linspace(0,1,100001)
        keep=np.all(abs(f[:,None]-h[:,None]-grid*(g-h)[:,None])
            <=ef+eh+grid*(eg-eh),axis=0)
        if keep.any():
            self.assertEqual(status,'ok')
            self.assertAlmostEqual(low,grid[keep].min(),delta=1.1e-5)
            self.assertAlmostEqual(high,grid[keep].max(),delta=1.1e-5)
        else:self.assertEqual(status,'empty_confidence_set')

    def test_nonidentification_is_not_fabricated_rate(self):
        h=np.linspace(.2,.8,4000);model=CalibratedCDF(h,h)
        r=model.evaluate(h[:500])
        self.assertIsNone(r['estimate']);self.assertEqual(r['status'],'insufficient_separation')
        lo,hi,status=invert_cdf_constraints(model.h,model.h,model.h,.1,.1,.1)
        self.assertEqual((lo,hi,status),(0.,1.,'ok'))

    def test_histogram_optimizer_matches_existing_em(self):
        a=sample_history(12,0,0,0,.75,SCENARIOS[0],2000,4000)
        model=HistogramAcceptance(a['cal_h'],a['cal_g'])
        p,accept=histogram_mle(model,a['mixture'])
        old_accept,old_p=model.posterior(a['mixture'])
        self.assertAlmostEqual(p,old_p,delta=1e-6)
        np.testing.assert_allclose(accept,old_accept,atol=1e-6)

    def test_no_oracle_input_to_learned_methods(self):
        a=sample_history(18,1,0,0,.75,SCENARIOS[1],100,4000)
        model=HistogramAcceptance(a['cal_h'],a['cal_g']);cdf=CalibratedCDF(a['cal_h'],a['cal_g'])
        rows=estimate_methods(a['mixture'],a['reference'],model,cdf,18,include_tice=False)
        self.assertEqual({r['method'] for r in rows},{'cdf_calibrated','histogram_mle'})
        self.assertTrue(all(r['status']=='ok' for r in rows))

    def test_suMPE_boundary_failure_stays_explicit(self):
        a=sample_history(18,0,0,0,1.,SCENARIOS[0],100,4000)
        r=estimate_attack_rate(a['mixture'],a['reference'],'sumpe_oracle',
            acceptance_probability=np.zeros(100),seed=1)
        self.assertIsNone(r.attack_rate_estimate);self.assertEqual(r.n_retained,0)
        self.assertEqual(r.status,'no_retained_samples')

    def test_correction_before_complement(self):
        from vendor.sumpe.sumpe import corrected_estimate
        self.assertAlmostEqual(1-corrected_estimate(.8,.3),.76)
        self.assertNotAlmostEqual(.3*(1-.8),.76)

    def test_tice_preserves_global_random_state(self):
        a=sample_history(2,0,0,0,.5,SCENARIOS[0],100,4000)
        np.random.seed(45);before=np.random.get_state()
        estimate_attack_rate(a['mixture'],a['reference'],seed=2)
        after=np.random.get_state()
        np.testing.assert_array_equal(before[1],after[1]);self.assertEqual(before[2:],after[2:])

    def test_failure_denominators_and_missing_uncertainty(self):
        rows=[]
        for estimate,status in [(.7,'ok'),(None,'failed')]:
            rows.append(dict(scenario='x',true_rate=.75,n_observations=100,method='x',status=status,
                attack_rate_estimate=estimate,rate_ci_status='ok',rate_ci_low=.5,rate_ci_high=.9,
                rate_ci_covers_true=True,elapsed_seconds=1.))
        r=summarize(rows)[0]
        self.assertEqual(r['failures'],1);self.assertEqual(r['histories'],2)
        self.assertEqual(r['estimated_rate_mean'],.7)
        self.assertIsNone(r['mean_estimate_ci95_low'])

    def test_coverage_count_interval(self):
        lo,hi=binomial_exact_interval(500,500)
        self.assertGreater(lo,.99);self.assertEqual(hi,1.)


if __name__=='__main__':unittest.main()
