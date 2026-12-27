"""Fault-injection checks for fallback, unidentifiability and complete exports."""
import ast
import csv
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from trust_calibration import generate_calibration,HistogramAcceptance,InsufficientSeparation
from trust_mpe import RateEstimate
from rate_detector import RateInference
from NSW_FrankWolfe import CentralTrustDetector,NSWTrustworthySim,ExperimentConfig,AttackType
from NSW_FrankWolfe_experiment import run_experiments
from validate_outputs import validate_output

class FailurePolicyTests(unittest.TestCase):
    def test_zero_retention_uses_separate_em_threshold_without_inventing_sumpe_rate(self):
        model=SimpleNamespace(posterior=lambda x:(np.zeros(len(x)),.6))
        engine=RateInference(np.linspace(.1,.9,100),'sumpe_estimated',.9,learned=model,
                             warmup=30,interval=10,fallback_threshold=.4)
        detector=CentralTrustDetector(1,.25,.1,engine)
        for _ in range(30):detector.update_round([.6])
        row=engine.records[-1]
        self.assertEqual(row['status'],'no_retained_samples')
        self.assertEqual(row['n_retained'],0)
        self.assertIsNone(row['attack_rate_estimate'])
        self.assertIsNone(row['last_valid_primary_rate'])
        self.assertEqual(row['fallback_method'],'em_only_fallback')
        self.assertEqual(row['decision_status'],'fallback_em')
        self.assertEqual(row['decision_threshold'],.4)
        self.assertEqual(detector.flagged_agents,{0})
        self.assertEqual(detector.attack_rate_estimates[0],.6)
        self.assertEqual(len(detector.observations[0]),30)

    def test_primary_success_fallback_generic_failure_and_recovery(self):
        engine=RateInference(np.linspace(.1,.9,100),'sumpe_estimated',.9,
            learned=SimpleNamespace(),warmup=30,interval=10,fallback_threshold=.4)
        detector=CentralTrustDetector(1,.25,.1,engine)
        results={30:RateEstimate('sumpe_estimated','ok',30,100,attack_rate_estimate=.2),
            40:RateEstimate('sumpe_estimated','insufficient_retained_samples',40,100,
                n_retained=5,acceptance_prior_estimate=.6,fallback_method='em_only_fallback',
                fallback_attack_rate=.6,fallback_threshold=.4),
            50:RateEstimate('sumpe_estimated','failed',50,100,error='TIcE unavailable'),
            60:RateEstimate('sumpe_estimated','ok',60,100,attack_rate_estimate=.85)}
        with patch.object(engine,'estimate',side_effect=lambda x,j,k:results[k]):
            for k in range(1,61):
                detector.update_round([.63])
                if 40<=k<60:
                    self.assertEqual(detector.flagged_agents,{0})
                    self.assertEqual(detector.primary_rate_estimate_round[0],30)
                    self.assertEqual(detector.rate_estimate_round[0],40)
        self.assertEqual(engine.records[2]['decision_status'],'held_after_failure')
        self.assertEqual(engine.records[2]['decision_method'],'em_only_fallback')
        self.assertEqual(detector.flagged_agents,set())
        self.assertEqual(detector.rate_decision_threshold[0],.9)
        self.assertEqual(detector.primary_rate_estimates[0],.85)
        self.assertAlmostEqual(detector.beta[0],60*.63)

    def test_em_only_does_not_call_tice_or_rejection_sampling(self):
        c=generate_calibration(size=1000)
        engine=RateInference(c.reference,'em_only',.3,learned=c.learned_acceptance())
        with patch('trust_mpe.tice_wrapper',side_effect=AssertionError('TIcE called')), \
             patch('trust_mpe.rejection_sample',side_effect=AssertionError('sampling called')):
            result=engine.estimate(c.labeled_attack[:200],0,200)
        self.assertEqual(result.status,'ok')
        self.assertEqual(result.attack_rate_estimate,result.acceptance_prior_estimate)
        self.assertIsNone(result.c_hat)

    def test_no_implicit_uncalibrated_fallback(self):
        model=SimpleNamespace(posterior=lambda x:(np.zeros(len(x)),1.))
        engine=RateInference(np.linspace(.1,.9,100),'sumpe_estimated',.3,learned=model)
        result=engine.estimate([.5]*200,0,200)
        self.assertIsNone(result.fallback_method)
        self.assertIsNone(result.attack_rate_estimate)

class SeparationTests(unittest.TestCase):
    def test_distinct_raw_distributions_in_the_same_bin_are_not_identifiable(self):
        model=HistogramAcceptance(np.full(1000,.502),np.full(1000,.508))
        self.assertFalse(model.identifiable)
        with self.assertRaises(InsufficientSeparation):model.posterior(np.full(200,.505))

    def test_same_clipped_gaussian_is_not_identifiable_despite_histogram_noise(self):
        c=generate_calibration(size=4000,no_attack_mean=.63,attack_mean=.63)
        model=c.learned_acceptance()
        self.assertGreater(model.separation['histogram_l1_diagnostic_only'],.02)
        self.assertFalse(model.identifiable)
        with self.assertRaises(InsufficientSeparation):model.posterior(c.reference[:200])
        for method in ('em_only','sumpe_estimated'):
            engine=RateInference(c.reference,method,.3,learned=model,fallback_threshold=.4)
            result=engine.estimate(c.reference[:200],0,200)
            self.assertEqual(result.status,'insufficient_separation')
            self.assertIsNone(result.attack_rate_estimate)
            self.assertIsNone(result.fallback_method)

    def test_dkw_gate_accounts_for_calibration_size(self):
        c=generate_calibration(size=4000)
        large=HistogramAcceptance(c.labeled_no_attack,c.labeled_attack)
        small=HistogramAcceptance(c.labeled_no_attack[:30],c.labeled_attack[:30])
        self.assertTrue(large.identifiable)
        self.assertFalse(small.identifiable)
        self.assertGreater(small.separation['sampling_uncertainty'],large.separation['sampling_uncertainty'])

class ClippedDiagnosticTests(unittest.TestCase):
    def test_clipped_moments_against_independent_integration(self):
        from scipy.integrate import quad
        from scipy.stats import norm
        from revision_diagnostics import clipped_moments
        for mu,sd in ((.63,.14),(.52,.14),(.95,.3)):
            mean,var=clipped_moments(mu,sd)
            expected=quad(lambda x:x*norm.pdf(x,mu,sd),0,1)[0]+norm.sf(1,mu,sd)
            second=quad(lambda x:x*x*norm.pdf(x,mu,sd),0,1)[0]+norm.sf(1,mu,sd)
            self.assertAlmostEqual(mean,expected,12)
            self.assertAlmostEqual(var,second-expected*expected,12)
        self.assertNotEqual(clipped_moments(.63,.14)[0],.63)

class MatchedGateTests(unittest.TestCase):
    def test_all_gates_start_at_common_round_without_changing_observations(self):
        early=NSWTrustworthySim(ExperimentConfig(n_rounds=20,gate_mode='oracle'))
        delayed=NSWTrustworthySim(ExperimentConfig(n_rounds=20,gate_mode='oracle',gate_start_round=10))
        early.run();delayed.run()
        self.assertEqual(early.observation_trace,delayed.observation_trace)
        for row in delayed.agent_trace:
            self.assertEqual(row['excluded'],row['round']>=10 and row['agent_id']>=10)
        for row in delayed.history:self.assertAlmostEqual(row['held_budget'],0.)

    def test_identity_and_rate_positives_are_distinct_at_low_malicious_rate(self):
        sim=NSWTrustworthySim(ExperimentConfig(n_rounds=10,gate_mode='oracle',base_attack_prob=.1))
        sim.run()
        self.assertEqual(sim.history[-1]['false_exclusion_agent_rounds'],0)
        self.assertEqual(sim.history[-1]['rate_negative_exclusion_agent_rounds'],40)

class RateExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.base=Path(cls.tmp.name)/'base'
        c=generate_calibration(size=1000)
        model=SimpleNamespace(posterior=lambda x:(np.zeros(len(x)),.6))
        with patch.object(type(c),'learned_acceptance',return_value=model):
            run_experiments(50,1,[AttackType.BYZANTINE],['sumpe_estimated','em_only'],cls.base,
                calibration=c,thresholds={'sumpe_estimated':.9,'em_only':.4,'em_only_fallback':.4},
                warmup=30,estimate_every=10)

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def setUp(self):
        self.work=tempfile.TemporaryDirectory();self.output=Path(self.work.name)/'output'
        shutil.copytree(self.base,self.output)
    def tearDown(self):self.work.cleanup()

    def rewrite(self,name,edit):
        p=self.output/name
        with p.open() as f:reader=csv.DictReader(f);fields=reader.fieldnames;rows=list(reader)
        edit(rows)
        with p.open('w',newline='') as f:writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)

    def test_complete_grid_with_em_fallback_passes(self):
        result=validate_output(self.output)
        self.assertEqual(result['rate_checkpoint_rows'],2*14*3)
        self.assertTrue(result['checkpoint_decisions_match_agent_trace'])

    def test_missing_checkpoint_file_is_rejected(self):
        (self.output/'rate_checkpoints.csv').unlink()
        with self.assertRaisesRegex(ValueError,'Required rate_checkpoints'):validate_output(self.output)

    def test_missing_one_agent_checkpoint_is_rejected(self):
        self.rewrite('rate_checkpoints.csv',lambda rows:rows.pop())
        with self.assertRaisesRegex(ValueError,'Incomplete rate checkpoint grid'):validate_output(self.output)

    def test_duplicate_checkpoint_is_rejected(self):
        self.rewrite('rate_checkpoints.csv',lambda rows:rows.append(dict(rows[0])))
        with self.assertRaisesRegex(ValueError,'Duplicate'):validate_output(self.output)

    def test_wrong_checkpoint_schedule_is_rejected(self):
        self.rewrite('rate_checkpoints.csv',lambda rows:rows[0].update(round='31'))
        with self.assertRaisesRegex(ValueError,'outside expected'):validate_output(self.output)

    def test_fallback_threshold_tampering_is_rejected(self):
        self.rewrite('rate_checkpoints.csv',lambda rows:rows[0].update(fallback_threshold='.2'))
        with self.assertRaisesRegex(ValueError,'Fallback threshold'):validate_output(self.output)

    def test_trace_between_checkpoints_cannot_change_held_estimate(self):
        def edit(rows):
            row=next(r for r in rows if r['round']=='31' and r['agent_id']=='0')
            row['estimated_attack_rate']='.7'
        self.rewrite('agent_trace.csv',edit)
        with self.assertRaisesRegex(ValueError,'Trace decision rate'):validate_output(self.output)

    def test_false_primary_su_mpe_rate_is_rejected(self):
        self.rewrite('rate_checkpoints.csv',lambda rows:rows[0].update(attack_rate_estimate='.6'))
        with self.assertRaisesRegex(ValueError,'Failure fabricated'):validate_output(self.output)

if __name__=='__main__':unittest.main()
