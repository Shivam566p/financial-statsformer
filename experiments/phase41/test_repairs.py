"""Run from the project root with python -m unittest phase41.test_repairs -v."""
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge,ElasticNet
from sklearn.exceptions import ConvergenceWarning
from .portfolio import targets,drawdown,ic,realized
from .analysis import hac,blocks,regimes,adjust,average
from .models import splits,scale,path,meta,prepare,tuned
from .run import inventory

class Repairs(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(46)
        self.days=pd.date_range("2023-01-01",periods=18)
        self.cols=list("abcdefghijklmno")
        self.px=pd.DataFrame(100.,index=self.days,columns=self.cols)
        self.px["^IRX"]=1.
        self.x=pd.DataFrame(self.rng.normal(size=(13,15)),index=self.days[:13],columns=self.cols)

    def test_flat_scores_and_common_offset(self):
        for c in [0,.001,.003,-.011,.013]:
            x=self.x*0+c
            self.assertTrue((targets(x)==0).all().all())
            self.assertTrue(np.isnan(ic(x,self.x)).all())
        np.testing.assert_allclose(targets(self.x+.55),targets(self.x),atol=1e-14)
        np.testing.assert_allclose(targets(self.x).sum(axis=1),0,atol=1e-14)
        np.testing.assert_allclose(targets(self.x).abs().sum(axis=1),1)
        self.assertTrue((targets(self.x*1e-14+.01)==0).all().all())

    def test_nonfinite(self):
        self.x.iloc[1,1]=np.nan
        with self.assertRaises(ValueError):
            targets(self.x)

    def test_entries_exits_and_carry(self):
        self.x.iloc[1:]=0.001
        d=realized(targets(self.x),self.px,5,True)
        np.testing.assert_allclose(d.gross_exposure.iloc[:5],.2)
        np.testing.assert_allclose(d.gross_exposure.iloc[5:],0)
        self.assertAlmostEqual(d.turnover.sum(),.4)
        self.assertAlmostEqual(d.turnover.iloc[0],.2)
        self.assertEqual(len(d),17)
        self.x.iloc[:]=.001
        self.x.iloc[-1]=np.arange(15)
        end=realized(targets(self.x),self.px,5,True)
        self.assertAlmostEqual(end.turnover.iloc[-1],.2)
        self.assertAlmostEqual(end.turnover.sum(),.4)

    def test_drift_and_delay(self):
        w=targets(self.x)
        base=realized(w,self.px,5,True)
        self.px.iloc[5,1]*=1.2
        shock=realized(w,self.px,5,True)
        np.testing.assert_allclose(base.turnover.iloc[:5],shock.turnover.iloc[:5])
        self.assertAlmostEqual(shock.gross.iloc[4],.2*w.iloc[:5,1].mean())
        self.assertFalse(np.isclose(base.turnover.iloc[5],shock.turnover.iloc[5]))

    def test_initial_wealth(self):
        self.assertAlmostEqual(drawdown([-.10,.01]),-.10)

    def test_calendar(self):
        for n in [63,126,252,504]:
            for m,a,b in splits(n,5,10):
                self.assertEqual(a-m,10)
                for t,i,j in splits(m,3,10):
                    self.assertEqual(i-t,10)
                    self.assertGreaterEqual(t,10)
                    self.assertLessEqual(j,m)
        with self.assertRaises(ValueError):
            realized(targets(self.x.iloc[::2]),self.px,5,True)

    def test_scaler_and_short_fit(self):
        X=self.rng.normal(size=(11,15,9))
        y=self.rng.normal(size=(11,15))
        a,b,v,m=scale(X,y,X[:1]+55)
        np.testing.assert_allclose(a.mean(0),0,atol=1e-13)
        self.assertGreater(v.mean(),10)
        _,opts=tuned("ridge",prepare(X,y,X[:1],10),np.ones(9))
        self.assertEqual(opts["tuning_splits"],0)
        self.assertEqual(opts["alpha"],100.)

    def test_ridge_and_lars(self):
        A=self.rng.normal(size=(100,6))
        A-=A.mean(axis=0)
        b=self.rng.normal(size=100)
        b-=b.mean()
        sample=A,b,A[:5],0.
        alpha=np.array([.03])
        div=np.arange(1,7)/3
        r=path("ridge",sample,div,alpha,1)
        target=Ridge(alpha=.03,fit_intercept=False).fit(A/div,b).predict(A[:5]/div)
        np.testing.assert_allclose(r[:,0],target,atol=1e-10)
        for ratio in [.1,.5,.9,1.]:
            with patch("experiments.phase41.models.enet_path",side_effect=ConvergenceWarning()):
                p=path("lasso",sample,div,alpha,ratio)
            target=ElasticNet(alpha=.03,l1_ratio=ratio,tol=1e-11,fit_intercept=False).fit(A/div,b).predict(A[:5]/div)
            np.testing.assert_allclose(p[:,0],target,atol=1e-8)

    def test_solver_status(self):
        Z=self.rng.normal(size=(100,8))*.001
        y=.5*(Z[:,0]+Z[:,2])
        w,log=meta(Z,y)
        self.assertEqual(log["status"],"optimal")
        self.assertAlmostEqual(w.sum(),1.)
        np.testing.assert_allclose(w,meta(Z*1000,y*1000)[0],atol=1e-6)
        self.assertEqual(meta(Z*0,y)[1]["status"],"degenerate")
        self.assertEqual(meta(Z,y,method="equal")[1]["status"],"equal")
        with patch("experiments.phase41.models.minimize") as solver:
            solver.return_value.success=False
            self.assertEqual(meta(Z,y)[1]["status"],"fallback_best")

    def test_partial_and_empty(self):
        d=realized(targets(self.x),self.px,5,True)
        conf={"event_windows":{"end":["2023-01-10","2023-01-25"],"empty":["2025-01-01","2025-01-05"]},"descriptive_max_days":120}
        a,b,*_=regimes(d,self.x.index,np.zeros(13),self.px,conf)
        self.assertTrue(a["partial"])
        self.assertEqual(b["days"],0)
        self.assertTrue(b["partial"])

    def test_degenerate_hac_and_blocks(self):
        self.assertTrue(np.isnan(hac(np.ones(100))[1]))
        p={"bootstrap_block_len":10,"bootstrap_seed":42,"bootstrap_draws":20}
        idx=blocks(25,p)
        self.assertEqual(idx.shape,(20,25))
        self.assertTrue(((np.diff(idx[:,:10],axis=1)%25)==1).all())
        self.assertTrue((np.diff(idx[:,:10],axis=1)<0).any())

    def test_multiple_testing(self):
        x=pd.DataFrame(dict(family=["primary","secondary","secondary"],ret_p=[.04,.01,.03],ic_p=[.1,.2,.3],mse_p=[.1,.2,.3]))
        a=adjust(x)
        self.assertTrue(np.isnan(a.ret_p_by.iloc[0]))
        np.testing.assert_allclose(a.ret_p_by.iloc[1:],[.03,.045])

    def test_no_seed_pooling_before_loss(self):
        a=average([{"mse":np.array([1.]),"sr":.1},{"mse":np.array([1.]),"sr":.5}])
        self.assertAlmostEqual(a["sr"],.3)
        self.assertEqual(a["mse"][0],1.)

    def test_missing_artifacts(self):
        from types import SimpleNamespace
        cfg={"phase4":{"shuffle_seeds":list(range(10)),"window_sweep_days":[63,126,252,504]}}
        with self.assertRaises(ValueError):
            inventory(SimpleNamespace(infolist=lambda:[]),cfg)

if __name__=="__main__":
    unittest.main()
