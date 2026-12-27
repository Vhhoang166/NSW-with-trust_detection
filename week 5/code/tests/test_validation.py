"""Regression checks for portable numerical validation and provenance."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import hashlib
import tempfile
import unittest
from validate_outputs import same_number,runner_calculation_ast,audit_execution_sources


class ValidationTests(unittest.TestCase):
    def test_only_mean_ci_endpoints_allow_quantile_roundoff(self):
        self.assertTrue(same_number('mean_estimate_ci95_low',.73,.73+3e-12))
        self.assertFalse(same_number('estimated_rate_mean',.73,.73+3e-12))

    def test_material_endpoint_change_is_rejected(self):
        self.assertFalse(same_number('mean_estimate_ci95_high',.76,.7600001))

    def test_path_only_runner_changes_preserve_calculation(self):
        original="ROOT=old_path\nx=1\np.add_argument('--output-dir',default=ROOT/'old')\n"
        relocated="ROOT=new_path\nx=1\np.add_argument('--output-dir',default=ROOT/'new')\n"
        self.assertEqual(runner_calculation_ast(original),runner_calculation_ast(relocated))

    def test_changed_calculation_is_not_a_directory_migration(self):
        self.assertNotEqual(runner_calculation_ast('ROOT=a\nx=1'),runner_calculation_ast('ROOT=b\nx=2'))

    def test_unrecorded_source_change_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'code').mkdir()
            (root/'code/rate_estimation.py').write_text('tampered')
            with self.assertRaises(AssertionError):
                audit_execution_sources(root,{'rate_estimation.py':hashlib.sha256(b'original').hexdigest()})

    def test_missing_local_executed_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'code').mkdir()
            (root/'code/rate_estimation_experiment.py').write_text('ROOT=new')
            with self.assertRaisesRegex(AssertionError,'Missing package-local'):
                audit_execution_sources(root,{'rate_estimation_experiment.py':hashlib.sha256(b'ROOT=old').hexdigest()})


if __name__=='__main__':unittest.main()
