import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest
import numpy as np
from markov_attack_experiment import stationary_markov_labels,generate_markov_block
from rate_estimation_setup import generate_block,autocorrelation


class MarkovTests(unittest.TestCase):
    def test_exact_recurrence(self):
        labels,conditional,pi=stationary_markov_labels([.4,.8,.95,.05,.8])
        np.testing.assert_array_equal(labels,[True,True,False,True,True])
        np.testing.assert_allclose(conditional,[.5,.9,.9,.1,.9])
        self.assertAlmostEqual(pi,.5)

    def test_stationary_balance(self):
        labels,_,pi=stationary_markov_labels(np.random.default_rng(17).random(200000))
        self.assertAlmostEqual(pi,.5*.9+.5*.1)
        self.assertAlmostEqual(float(labels.mean()),.5,delta=.015)
        self.assertAlmostEqual(autocorrelation(labels,1),.8,delta=.015)
        self.assertAlmostEqual(float(labels[1:][labels[:-1]].mean()),.9,delta=.01)
        self.assertAlmostEqual(float(labels[1:][~labels[:-1]].mean()),.1,delta=.01)

    def test_iid_transition_special_case(self):
        u=np.random.default_rng(5).random(100)
        labels,_,_=stationary_markov_labels(u,.5,.5)
        np.testing.assert_array_equal(labels,u<.5)

    def test_observation_noise_and_calibration_match_control(self):
        a=generate_markov_block(9,0,0,0,2000,4000)
        b=generate_block(9,0,0,0)
        for k in ['reference','cal_h','cal_g']:np.testing.assert_array_equal(a[k],b[k])
        np.testing.assert_array_equal(a['noise'],b['fixed_iid__noise'])
        self.assertFalse(np.array_equal(a['labels'],b['fixed_iid__labels']))
        np.testing.assert_allclose(a['target_pbar'],.5)
        self.assertNotAlmostEqual(float(a['realized_rate'][-1]),.5)

    def test_invalid_inputs(self):
        for u in [[],[np.nan],[-.1],[1.]]:
            with self.assertRaises(ValueError):stationary_markov_labels(u)
        with self.assertRaises(ValueError):stationary_markov_labels([.1],1,.1)


if __name__=='__main__':unittest.main()
