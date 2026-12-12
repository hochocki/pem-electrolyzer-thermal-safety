import pickle, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from studyB import *
from analyze import summ
plt.rcParams.update({"font.family": ["Liberation Sans"], "font.size": 9, "axes.linewidth": 0.8,
                     "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic"})
CM = 1/2.54
# ---------- Figure 2: sweep over 20 profiles ----------
fz = FuzzyController(pickle.load(open("fuzzy_best.pkl", "rb"))["params"])
UAG = [7.0, 6.0, 5.0, 4.0, 3.5, 3.0, 2.5, 2.2, 2.0, 1.8, 1.5, 1.2, 1.0]
sw = {}
for ua in UAG:
    r = np.array([run(ua, s, fz, "agent") for s in SEEDS]); sw[ua] = r
pickle.dump(sw, open("sweep20.pkl", "wb"))
fig, ax = plt.subplots(1, 2, figsize=(17.5*CM, 7.0*CM))
x = np.array(UAG)
for k, (col, ylab, idx, sc) in enumerate([("#1f77b4", "Cumulative H$_2$ yield / g", 0, 1.0), ("#d62728", "Violation time / %", 1, 100.0)]):
    mean = np.array([sw[u][:, idx].mean() for u in UAG]) * sc
    lo = np.array([sw[u][:, idx].min() for u in UAG]) * sc; hi = np.array([sw[u][:, idx].max() for u in UAG]) * sc
    a = ax[k]; a.axvspan(3.5, 7.0, color="#2ca02c", alpha=0.12, label="Design range")
    a.fill_between(x, lo, hi, color=col, alpha=0.18, lw=0, label="Min–max over 20 profiles")
    a.plot(x, mean, "-o", color=col, ms=3.5, lw=1.5, label="Mean")
    a.set_xlabel("$UA$ / W K$^{-1}$"); a.set_ylabel(ylab); a.invert_xaxis(); a.grid(alpha=0.25)
    a.text(0.02, 0.90, "(a)" if k == 0 else "(b)", transform=a.transAxes, fontweight="bold")
    a.legend(loc="upper right" if k == 0 else "center left", bbox_to_anchor=(0.12, 0.8) if k == 1 else None, fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig("Figure_2.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"}); plt.close(fig)
# ---------- Figure 3: main comparison ----------
B = pickle.load(open("studyB_base.pkl", "rb"))
rows = [("Naive MPPT", "Naive MPPT"), ("PI (original)", "PI (hand-tuned)"), ("PI-ABC (single-UA)", "PI-ABC (single-$UA$)"),
        ("PI-ABC (domain-rand.)", "PI-ABC (domain-rand.)"), ("DRL-ReLU", "DRL-ReLU"), ("DRL-Linear", "DRL-Linear"),
        ("DRL-Barrier", "DRL-Barrier"), ("DRL-Lagrangian", "DRL-Lagrangian"), ("DRL-ReLU + DR training", "DRL-ReLU (DR training)"),
        ("DRL-Lagrangian + DR training", "DRL-Lagrangian (DR training)"), ("Fuzzy-ABC (single-UA)", "Fuzzy-ABC (single-$UA$)"),
        ("Fuzzy-ABC (domain-rand.)", "Fuzzy-ABC (domain-rand.)")]
cols = ["#2ca02c", "#ff7f0e", "#d62728"]; names = ["Nominal ($UA$ = 6.0 W K$^{-1}$)", "Restricted ($UA$ = 3.5 W K$^{-1}$)", "Severe ($UA$ = 2.5 W K$^{-1}$)"]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(17.5*CM, 15.0*CM), sharex=True)
xs = np.arange(len(rows)); wd = 0.26
for j, ua in enumerate(UAS):
    S = [summ(B[k][ua]) for k, _ in rows]
    h = [s["h2"] for s in S]; e = [[s["h2"]-s["lo"] for s in S], [s["hi"]-s["h2"] for s in S]]
    a1.bar(xs + (j-1)*wd, h, wd, color=cols[j], label=names[j], yerr=e, error_kw=dict(lw=0.6, capsize=1.2))
    v = [s["viol"] for s in S]; w_ = [s["worst"] for s in S]
    a2.bar(xs + (j-1)*wd, v, wd, color=cols[j])
    a2.plot(xs + (j-1)*wd, w_, "k_", ms=4, mew=0.9, label="Worst profile" if j == 0 else None)
a1.set_ylabel("Cumulative H$_2$ yield / g"); a2.set_ylabel("Violation time / %")
a1.text(0.01, 0.9, "(a)", transform=a1.transAxes, fontweight="bold"); a2.text(0.01, 0.9, "(b)", transform=a2.transAxes, fontweight="bold")
a1.legend(loc="upper right", fontsize=7, frameon=False, ncol=1); a2.legend(loc="upper center", fontsize=7, frameon=False)
a2.set_xticks(xs); a2.set_xticklabels([l for _, l in rows], rotation=35, ha="right", fontsize=7.5)
for a in (a1, a2): a.grid(axis="y", alpha=0.25); a.set_axisbelow(True)
a2.set_ylim(0, 100)
fig.tight_layout(); fig.savefig("Figure_3.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"}); plt.close(fig)
print("done")
