import unittest

from src.hybrid import fuse, gap, graph, score


def point(x,y):
    return x,y,{4096*y+x}


class HybridTests(unittest.TestCase):
    def test_pixel_footprint(self):
        a,b = point(12,15),point(15,19)
        self.assertAlmostEqual(gap(a,b),3.6)
        self.assertAlmostEqual(gap(b,a),gap(a,b))
        self.assertEqual(gap(a,point(13,15)),0)

    def test_votes(self):
        d = point(8,8)
        m = d[2] | {4096*8+9}
        self.assertEqual(fuse(d,[m]),d)
        self.assertEqual(fuse(d,[m,m,d[2]]), (8,8,m))

    def test_edge_limit(self):
        self.assertEqual(graph([point(0,0),point(40,0),point(81,0)]),{(0,1)})

    def test_missing_and_extra(self):
        a,b,c = [point(x,5) for x in (10,40,70)]
        row,e = score(1,"disk",[a,b,c],[b,a,point(75,5)])
        self.assertEqual((row["refs"],row["edges"],row["measured"]),(2,2,1))
        self.assertEqual(e,{(1,0,1):0})
        self.assertEqual(score(1,"disk",[],[a,b])[1],{})
