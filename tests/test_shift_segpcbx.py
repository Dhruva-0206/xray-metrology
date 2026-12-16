import unittest
from unittest.mock import patch
from src import independent_prepare as prep
from src.audit_segpcbx import issues


class ExtensionTests(unittest.TestCase):
    def test_reserved_ids(self):
        with patch.object(prep,"SPLIT","shift"):
            _,a,shift = prep.locked()
        with patch.object(prep,"SPLIT","test"):
            _,b,test = prep.locked()
        self.assertEqual(a,b)
        self.assertFalse(set(test)&set(shift))
        self.assertEqual(len(shift),40)

    def test_polygon(self):
        ann = dict(bbox=[0,0,4,4],area=8,segmentation=[[0,0,4,0,4,4]])
        self.assertEqual(issues(ann,5,5),[])
        ann["segmentation"][0][2] = 6
        self.assertEqual(issues(ann,5,5),["bounds","outside_box"])

    def test_missing(self):
        self.assertEqual(issues(dict(bbox=[0,0,4,4],area=8,segmentation=[]),5,5),["missing"])
