"""Analytical clipping and actual core-channel expectation checks."""
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
from scipy.integrate import quad
from scipy.stats import norm
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from expectation_check import clipped_normal_moments, mixture_moments, sample_beta_histories
from NSW_FrankWolfe import ExperimentConfig, NSWTrustworthySim

class ExpectationTests(unittest.TestCase):
    def test_clipped_means_and_variances_match_independent_integration(self):
        for mu,sigma in ((.63,.14),(.52,.14),(-.1,.4),(.95,.3)):
            mean,variance=clipped_normal_moments(mu,sigma)
            expected=quad(lambda x:x*norm.pdf(x,mu,sigma),0,1)[0]+norm.sf(1,mu,sigma)
            second=quad(lambda x:x*x*norm.pdf(x,mu,sigma),0,1)[0]+norm.sf(1,mu,sigma)
            self.assertAlmostEqual(mean,expected,12)
            self.assertAlmostEqual(variance,second-expected**2,12)
        self.assertNotEqual(clipped_normal_moments(.63,.14)[0],.63)

    def test_zero_sd_and_invalid_inputs(self):
        for mu,result in ((-.3,0.),(.63,.63),(1.3,1.)):
            self.assertEqual(clipped_normal_moments(mu,0.),(result,0.))
        for mu,sd in ((.5,-1),(float('nan'),.1),(.5,float('inf'))):
            with self.assertRaises(ValueError):clipped_normal_moments(mu,sd)

    def test_actual_core_generator_matches_theoretical_beta_expectation(self):
        cfg=ExperimentConfig(n_rounds=60)
        generator=NSWTrustworthySim._trust_observation
        with patch.object(NSWTrustworthySim,'_trust_observation',autospec=True,side_effect=generator) as call:
            observations,attacks=sample_beta_histories(cfg,300,seed=2718)
        self.assertEqual(call.call_count,2*300*60)
        self.assertTrue(((observations>=0)&(observations<=1)).all())
        el,em,mean,variance=mixture_moments(cfg)
        actual=observations[1].sum(axis=1).mean()
        expected=60*((1-cfg.base_attack_prob)*el+cfg.base_attack_prob*em)
        sem=math.sqrt(60*variance/300)
        self.assertLess(abs(actual-expected),5*sem)
        attack_sem=math.sqrt(cfg.base_attack_prob*(1-cfg.base_attack_prob)/(300*60))
        self.assertLess(abs(attacks/(300*60)-cfg.base_attack_prob),5*attack_sem)

    def test_mixture_endpoints_use_clipped_conditional_means(self):
        for p in (0.,1.):
            cfg=ExperimentConfig(base_attack_prob=p)
            el,em,mean,variance=mixture_moments(cfg)
            self.assertAlmostEqual(mean,el if p==0 else em)

if __name__=='__main__':unittest.main()
