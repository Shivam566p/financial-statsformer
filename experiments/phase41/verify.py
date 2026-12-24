"""Reconcile an output directory to the two frozen result tables."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def verify(root):
    raw=pd.read_csv("results/phase4_ablation_raw.csv")
    summary=pd.read_csv(root/"summary.csv")
    inf=pd.read_csv(root/"inference.csv")
    prior=pd.read_csv("results/phase4_inference.csv")
    d=inf[inf.stage=="original"].merge(prior,on=["feature_set","comparison"],validate="one_to_one")
    if len(d)!=12:
        raise ValueError("Expected 12 matched comparisons")
    print("Historical paired comparisons",len(d))
    pairs=[("sharpe_diff","sharpe_diff_5bps"),("ic_diff","ic_diff_aligned"),
           ("ret_p","nw_ret_diff_p"),("ret_t","nw_ret_diff_t"),("ic_t","nw_ic_diff_t"),
           ("ic_p","nw_ic_diff_p"),("ret_p10","nw_ret_diff_p_lag10"),
           ("mse_dm","dm_mse_hln"),("mae_dm","dm_mae_hln"),
           ("mse_p","dm_mse_p"),("mae_p","dm_mae_p"),("mse_p_by","dm_mse_p_fdr_by"),
           ("ret_p_by","nw_ret_diff_p_fdr_by"),("ic_p_by","nw_ic_diff_p_fdr_by"),
           ("ic_lo","ic_diff_lo95"),("ic_hi","ic_diff_hi95"),
           ("sharpe_lo","sharpe_diff_lo95"),("sharpe_hi","sharpe_diff_hi95")]
    for a,b in pairs:
        print(a,(d[a]-d[b]).abs().max())
        np.testing.assert_allclose(d[a],d[b],atol=1e-10,rtol=0,equal_nan=True)
    raw["model"]=[r.prior_mode.replace("baseline_","") if r.seed<0 else f"s{r.seed}"
                  for r in raw.itertuples()]
    z=summary.query("stage=='original'").merge(raw,on=["feature_set","model"],validate="one_to_one")
    if len(z)!=32:
        raise ValueError("Expected 32 matched strategies")
    for a,b in [("gross_sr","gross_sharpe"),("net5","net_sharpe_5bps"),
                ("active_ic","rank_ic_active_only"),("aligned_ic","rank_ic_aligned"),
                ("ann_turnover_x","ann_turnover_y")]:
        print(a,(z[a]-z[b]).abs().max())
        np.testing.assert_allclose(z[a],z[b],atol=1e-10,rtol=0)
    print("Drawdowns changed by including initial wealth",
          int((abs(z.gross_mdd_x-z.gross_mdd_y)>1e-10).sum()))
    print("All comparisons passed")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir",type=Path)
    verify(parser.parse_args().results_dir)
