import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.pcb_spatial import CUT, GUARD, region
from src.physical_fics import band
from src.physical_pcb import edges, matched
from src.reproduce_v3 import compare


class PhysicalTests(unittest.TestCase):
    def test_fics_bands(self):
        labels = [band(i) for i in range(500,581)]
        self.assertEqual([labels.count(k) for k in ("pilot","near","far")],[11,20,50])

    def test_spatial_guard(self):
        for x in range(1997):
            self.assertNotEqual(region(x,True,False),region(x,False,False))
            for left in (True,False):
                if region(x,left,True):
                    self.assertFalse(region(x,left,False))
                    self.assertGreaterEqual(abs(x-CUT),GUARD)

    def test_no_self_or_duplicate_edges(self):
        a = [(x,2,{8192+x}) for x in (10,10,50,91)]
        self.assertEqual(edges(a),{(0,2),(1,2)})
        self.assertEqual(matched([],a)[2],{})
        self.assertEqual(len(matched(a[1:],a[1:])[2]),1)

    def test_audit_mismatch(self):
        with tempfile.TemporaryDirectory() as folder:
            a,b = [Path(folder)/f"{i}.npz" for i in range(2)]
            np.savez(a,x=[1])
            np.savez(b,x=[1])
            self.assertEqual(compare(a,b),"array equality")
            np.savez(b,x=[2])
            with self.assertRaises(AssertionError):
                compare(a,b)
