import unittest
from src.sam3_compare import summarize


class SamComparisonTests(unittest.TestCase):
    def test_no_output(self):
        metrics = summarize([dict(labels=4,pred=0,tp=0,fp=0,fn=4,iou_sum=0)])
        self.assertIsNone(metrics["precision"])
        self.assertEqual(metrics["recall"],0)
        self.assertEqual(metrics["f1"],0)

    def test_pooled(self):
        metrics = summarize([dict(labels=2,pred=1,tp=1,fp=0,fn=1,iou_sum=.7),
                             dict(labels=0,pred=3,tp=0,fp=3,fn=0,iou_sum=0)])
        self.assertEqual(metrics["precision"],.25)
        self.assertEqual(metrics["recall"],.5)
        self.assertEqual(metrics["matched_iou"],.7)
