import unittest
import numpy as np
from PIL import Image
from src.sam3_visual import SIZE, TOP, IDS, WINDOWS, canvas, query_masks
from src.sam3_visual_score import masks
from src.pcb_localize import segments


class VisualTests(unittest.TestCase):
    def test_prompt_exclusion(self):
        m = np.zeros((3,TOP+SIZE,SIZE),bool)
        m[0,12:32,40:60] = True
        m[1,TOP+50:TOP+60,50:60] = True
        got = list(query_masks(m))
        self.assertEqual(len(got),1)
        i,mask = got[0]
        self.assertEqual(i,1)
        self.assertEqual(segments(mask,0,0)[:2],(54.5,54.5))

    def test_canvas(self):
        im = canvas(Image.new("L",(SIZE,TOP),70),np.full((SIZE,SIZE),100,np.uint8))
        self.assertEqual(im.size,(192,240))
        self.assertEqual(im.getpixel((1,TOP)),(135,)*3)
        self.assertEqual(len(set(IDS)),5)
        self.assertGreaterEqual(WINDOWS["query"][0]-WINDOWS["support"][2],SIZE)

    def test_store(self):
        for n in (0,3):
            a = np.zeros((n,TOP+SIZE,SIZE),np.uint8)
            a[:,TOP+50,50] = 1
            _,b = masks({"s1":np.ones(n),"m1":np.packbits(a.reshape(n,(TOP+SIZE)*SIZE),axis=1)},1)
            np.testing.assert_array_equal(a,b)
