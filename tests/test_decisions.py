import unittest
from src.decisions import decision, summarize


class DecisionTests(unittest.TestCase):
    def test_boundary(self):
        self.assertEqual([decision(w) for w in (5.99,6,7,None)],
                         ["fail","pass","pass","review"])

    def test_counts(self):
        rows = [dict(truth=t,width=w,call=decision(w),l1=0.)
                for t,w in [(5.9,6),(6,5),(7,None),(5,5)]]
        result = summarize(rows)
        self.assertEqual([result[k] for k in ("true_pass","true_fail","false_pass",
                                              "false_fail","review")], [2,2,1,1,1])
