"""
KL divergence as a function of l_max, from ONE matrix computed at l_max = 25.

Why this works: the (l, m) index is ordered by l (index = l(l+1) + m - 4, l_min = 2),
so the block C[:, :n, :n] with n = (L+1)^2 - 4 is exactly the matrix for l <= L.
The k cutoff in topology.py is set per l (k_max_list[l]), independent of l_max,
so this block equals what a run with l_max = L would give.

For each file and each L = 5..25 it computes D_KL for TT, TT+EE+BB and full TEB,
prints the untilted/tilted ratio and the KL added by each new l, and makes a plot.
It also prints the diagonal check <C_ll> / C_l(CAMB) at high l (numerical sanity).

Run from this folder:  python kl_vs_lmax.py
"""
import os
import numpy as np
import camb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

L_FULL = 25                     # l_max of the computed matrices
L_LIST = np.arange(5, L_FULL + 1)

# (topology, case) -> file.  Edit paths/names here to match what run_file.py saved.
FILES = {
    ("E7", "untilted"): "c_lmlpmp_untilted_E7_LA0.90_LAy0.0_Ly1.4_L2x0.7_L2z1_x=0_0_0_lmax25.npy",
    ("E7", "tilted"):   "c_lmlpmp_tilted_E7_LA0.64_LAy0.0_Ly1.4_L2x0.7_L2z1_x=-0.1_0.35_0.0_lmax25.npy",
    ("E9", "untilted"): "c_lmlpmp_untilted_E9_LA0.90_LAy0.0_Ly1.4_L2x0.7_L2z1_x=0_0_0_lmax25.npy",
    ("E9", "tilted"):   "c_lmlpmp_tilted_E9_LA0.64_LAy0.0_Ly1.4_L2x0.7_L2z1_x=-0.1_0.35_0.0_lmax25.npy",
    # previous tilted case (y0 = 0.34), already computed, for comparison:
    ("E7", "tilted_y0.34"): "../tests/kl_tests_lowell/fix_modes_c_lmlpmp_tilted_E7_LA0.66_LAy0.0_Ly1.4_L2x0.7_L2z1_x=-0.1_0.34_0.0_lmax25.npy",
}


# ------------------------------------------------------------------ CAMB reference (once)
pars = camb.CAMBparams()
pars.set_cosmology(H0=67.5, ombh2=0.022, omch2=0.122, mnu=0.06, omk=0, tau=0.06)
pars.InitPower.set_params(As=2e-9, ns=0.965, r=0.1)
pars.set_for_lmax(L_FULL)
pars.WantTensors = True
pars.set_accuracy(AccuracyBoost=3, lAccuracyBoost=3, lSampleBoost=100)
pars.Accuracy.IntkAccuracyBoost = 3
pars.Accuracy.SourcekAccuracyBoost = 3
cl = camb.get_results(pars).get_cmb_power_spectra(pars, raw_cl=True, CMB_unit='muK')['tensor']
# cl[l, 0..3] = TT, EE, BB, TE


# ------------------------------------------------------------------ KL helpers
def n_of(L):
    return (L + 1) ** 2 - 4                       # number of (l, m) with 2 <= l <= L

def ells_of(L):
    return np.concatenate([[l] * (2 * l + 1) for l in range(2, L + 1)])

def kl_from_eigs(w):
    w = np.real(w)
    if w.min() <= 0:
        print(f"    WARNING: non-positive eigenvalue {w.min():.3g}")
    return 0.5 * np.sum(np.log(np.abs(w)) + 1 / w - 1)        # D_KL(p||q)

def kl_diag(C, c_ref):
    s = 1 / np.sqrt(c_ref)
    W = C * s[:, None] * s[None, :]
    return kl_from_eigs(np.linalg.eigvalsh((W + W.conj().T) / 2))

def kl_full(M, R):
    Linv = np.linalg.inv(np.linalg.cholesky(R))
    W = Linv @ M @ Linv.conj().T
    return kl_from_eigs(np.linalg.eigvalsh((W + W.conj().T) / 2))

def kl_all(C_full, L):
    n = n_of(L)
    C = C_full[:, :n, :n]
    e = ells_of(L)
    cTT, cEE, cBB, cTE = (cl[e, i] for i in range(4))
    tt = kl_diag(C[0], cTT)
    tt_ee_bb = tt + kl_diag(C[1], cEE) + kl_diag(C[2], cBB)
    M = np.block([[C[0],          C[3],          C[5]],
                  [C[3].conj().T, C[1],          C[4]],
                  [C[5].conj().T, C[4].conj().T, C[2]]])
    Z = np.zeros((n, n))
    R = np.block([[np.diag(cTT), np.diag(cTE), Z],
                  [np.diag(cTE), np.diag(cEE), Z],
                  [Z,            Z,            np.diag(cBB)]])
    return tt, tt_ee_bb, kl_full(M, R)


# ------------------------------------------------------------------ main
results = {}
for key, path in FILES.items():
    if not os.path.exists(path):
        print(f"MISSING {key}: {path}")
        continue
    C_full = np.load(path)
    assert C_full.shape[1] == n_of(L_FULL), f"{path}: size {C_full.shape[1]} is not l_max = {L_FULL}"
    res = np.array([kl_all(C_full, L) for L in L_LIST])       # (len(L_LIST), 3)
    results[key] = res

    # numerical sanity: mean diagonal per l / CAMB C_l (should be ~1 at the high-l end)
    print(f"\n{key}  diagonal check <C_ll>/C_l(CAMB) for TT, EE, BB:")
    for l in range(L_FULL - 5, L_FULL + 1):
        idx = np.arange(l * l - 4, l * l - 4 + 2 * l + 1)
        r = [np.mean(np.real(np.diag(C_full[k])[idx])) / cl[l, k] for k in range(3)]
        print(f"   l={l:2d}  " + "  ".join(f"{x:6.3f}" for x in r))

np.save("kl_vs_lmax_results.npy", {"L": L_LIST, "results": results}, allow_pickle=True)


# ------------------------------------------------------------------ tables: ratio and increments
STATS = ["TT", "TT+EE+BB", "TEB"]
for top in ("E7", "E9"):
    for tilt_key in ("tilted", "tilted_y0.34"):
        ku, kt = results.get((top, "untilted")), results.get((top, tilt_key))
        if ku is None or kt is None:
            continue
        for j, stat in enumerate(STATS):
            print(f"\n{top} {stat}: untilted vs {tilt_key}")
            print("  L    unt       tilt      ratio   dKL_unt  dKL_tilt")
            for i, L in enumerate(L_LIST):
                du = ku[i, j] - ku[i - 1, j] if i else np.nan
                dt = kt[i, j] - kt[i - 1, j] if i else np.nan
                print(f" {L:2d}  {ku[i, j]:8.3f}  {kt[i, j]:8.3f}  {ku[i, j] / kt[i, j]:6.3f}  {du:7.3f}  {dt:7.3f}")


# ------------------------------------------------------------------ plot
colors = {"untilted": "tab:blue", "tilted": "tab:red", "tilted_y0.34": "tab:orange"}
labels = {"untilted": r"$\boldsymbol{x}_0=(0,0,0)$",
          "tilted": r"$y_0=0.35$",
          "tilted_y0.34": r"$y_0=0.34$"}
for top in ("E7", "E9"):
    keys = [k for k in results if k[0] == top]
    if not keys:
        continue
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for j, (ax, stat) in enumerate(zip(axes, STATS)):
        for k in keys:
            ax.plot(L_LIST, results[k][:, j], "o-", ms=4, color=colors[k[1]], label=labels[k[1]])
        ax.set_yscale("log")
        ax.set_xlabel(r"$\ell_{\max}$")
        ax.set_title(f"{top}: {stat}, $L_{{A_x}}/L_{{\\rm circle}}=0.9$")
        ax.grid(True, which="both", ls="--", lw=0.5, alpha=0.5)
    axes[0].set_ylabel(r"$D_{\rm KL}(p\|q)$")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(f"kl_vs_lmax_{top}.png", dpi=150)
    print(f"saved kl_vs_lmax_{top}.png")
