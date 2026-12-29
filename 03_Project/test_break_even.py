import unittest
from break_even import region

class TestCosts(unittest.TestCase):
    def test_regions(self):
        for ds in (-10,0,10):
            for du in (-2,0,2):
                rule, threshold = region(ds, du)
                for price in (0,1,5,10,1000):
                    cheaper = (rule == 'all' or rule == 'above' and price > threshold
                               or rule == 'below' and price < threshold)
                    self.assertEqual(cheaper, ds+du*price < 0)

    def test_crossing(self):
        self.assertEqual(region(15000-10000,60-100),('above',125))
        self.assertEqual(region(-3,2),('below',1.5))
