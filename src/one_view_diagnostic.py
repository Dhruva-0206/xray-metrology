"""Privileged measurement diagnostic only. Never train on these outputs."""
import csv
import numpy as np
from src.one_view import OUT, VISIBLE, evidence, N


def main():
    with (OUT/"decisions.csv").open() as f:
        rows = list(csv.DictReader(f))
    with np.load(OUT/"evaluation.npz") as z:
        baseline = z["reuse"]
        truth = z["truth"]
    prior = np.log(np.clip(baseline,1e-9,1)/np.clip(1-baseline,1e-9,1))
    stats = []
    for n in range(80,N):
        with np.load(OUT/f"{n}.npz") as z:
            mu = z["true"][np.argsort(z["labels"])]
            for k,bank in enumerate(z["banks"]):
                flux = (2000,20000)[k//2]
                i = (n-80)*4+k
                assert truth[i]==z["labels"][k%2]
                trial = rows[(n*4+k)*6:(n*4+k+1)*6]
                original = evidence(mu[:,:,VISIBLE]*flux,bank[:,VISIBLE])
                obs = []
                for row in trial:
                    j = int(row["index"])
                    sample = z["repeat"][k] if row["policy"]=="repeat" else bank[:,j]
                    llr = evidence(mu[:,:,j]*flux,sample)
                    obs.append((row["policy"],llr))
                for name,delta in [("none",0.),*obs]:
                    stats.append(dict(scene=n,flux=flux,slot=k%2,policy=name,
                                      privileged_update_wrong=int(((prior[i]+delta)>=0)!=truth[i]),
                                      exact_all_wrong=int(((original+delta)>=0)!=truth[i])))
    with (OUT/"privileged.csv").open("x",newline="") as f:
        wr = csv.DictWriter(f,fieldnames=stats[0])
        wr.writeheader()
        wr.writerows(stats)
    for name in dict.fromkeys(r["policy"] for r in stats):
        print(name,*[sum(r[key] for r in stats if r["policy"]==name)
                     for key in ("privileged_update_wrong","exact_all_wrong")])


if __name__=="__main__":
    main()
