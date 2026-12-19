import unittest
import numpy as np
from src.demo import BASE,TinyCNN,evaluate,load
class Tests(unittest.TestCase):
    def test_shape(self):
        x,y,g=load(BASE/"data"/"synthetic.csv")
        self.assertEqual(x.shape,(288,4));self.assertEqual(len(y),len(g))
    def test_cnn_training(self):
        x=np.array([[-1.,-1,-1,-1],[1,1,1,1]]*30);y=np.array([0,1]*30)
        model=TinyCNN();before=np.mean((model.predict_proba(x)-y)**2)
        model.fit(x,y);after=np.mean((model.predict_proba(x)-y)**2)
        self.assertLess(after,before)
        self.assertTrue(np.isfinite(model.predict_proba(x)).all())
    def test_group_holdout(self):
        r=evaluate(BASE/"data"/"synthetic.csv")
        self.assertFalse(set(r["train_groups"])&set(r["test_groups"]))
        self.assertEqual(r["train_rows"]+r["test_rows"],288)
        for metrics in r["metrics"].values():
            for v in metrics.values(): self.assertTrue(0<=v<=1)
