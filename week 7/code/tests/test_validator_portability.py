"""Portability tolerance must accept roundoff and reject scientific changes."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest
import numpy as np
from validate_outputs import compare_raw_array


class ValidatorPortabilityTests(unittest.TestCase):
    def test_float_roundoff_allowed(self):
        a=np.array([0.,.2,-1.,3.])
        compare_raw_array('fixed_ar1__noise',a,a+1e-16)

    def test_meaningful_float_change_rejected(self):
        with self.assertRaises(AssertionError):
            compare_raw_array('cal_h',np.array([.5]),np.array([.5+1e-10]))

    def test_probability_schedule_exact(self):
        with self.assertRaises(AssertionError):
            compare_raw_array('fixed_iid__p_t',np.array([.5]),np.array([.5+1e-16]))

    def test_labels_and_dtype_exact(self):
        with self.assertRaises(AssertionError):
            compare_raw_array('fixed_iid__labels',np.array([True]),np.array([False]))
        with self.assertRaises(AssertionError):
            compare_raw_array('cal_h',np.array([.5]),np.array([.5],dtype=np.float32))

    def test_nonfinite_rejected(self):
        with self.assertRaises(AssertionError):
            compare_raw_array('cal_h',np.array([np.nan]),np.array([np.nan]))


if __name__=='__main__':unittest.main()
