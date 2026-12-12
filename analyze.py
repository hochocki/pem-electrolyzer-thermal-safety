import pickle, numpy as np
from studyB import boot_ci, UAS
B = pickle.load(open("studyB_base.pkl", "rb"))
def summ(arrs):
    # arrs: list over agents of (N,3). pooled across agents and seeds
    A = np.concatenate(arrs, axis=0)
    h2, v, mt = A[:,0], A[:,1], A[:,2]
    # per-agent mean yield for CI across agents? use pooled bootstrap over seeds x agents
    lo, hi = boot_ci(h2)
    per_agent_safe = [float((a[:,1] > 0).mean()) for a in arrs]
    return dict(h2=h2.mean(), lo=lo, hi=hi, viol=100*v.mean(), worst=100*v.max(), nviol=int((v>0).sum()), n=len(v),
                maxT=mt.max(), spec=(v.mean()<=0.01 and v.max()<=0.05 and mt.max()<=353.15+3),
                agent_viol=[round(100*a[:,1].mean(),2) for a in arrs], agent_h2=[round(a[:,0].mean(),2) for a in arrs])
if __name__ == "__main__":
    for nm, d in B.items():
        print("==", nm, "(agents:", len(d[6.0]), ")")
        for ua in UAS:
            s = summ(d[ua])
            print(f"  UA {ua}: H2 {s['h2']:.2f} [{s['lo']:.2f},{s['hi']:.2f}] viol {s['viol']:.2f}% worst {s['worst']:.2f}% runs-with-viol {s['nviol']}/{s['n']} maxT {s['maxT']:.1f} spec={s['spec']}  per-agent viol {s['agent_viol']} h2 {s['agent_h2']}")
