"""
KL divergence between the topology covariance matrices (E7, E8, E9, E10; untilted and tilted)
and the isotropic (covering space, CAMB) covariance, for tensor modes.

For every topology / case / LAx it computes D_KL for:
  - TT only
  - TT + EE + BB (each block separately, summed: no cross correlations)
  - full TEB matrix (TT, EE, BB, TE, EB, TB)
and saves, per topology and case, arrays of shape (len(LAx_list), 2) = (kl_P_Q, kl_Q_P):
  TT_{case}_kl_list_{topology}_lmax_{l_max}.npy
  TT_EE_BB_{case}_kl_list_{topology}_lmax_{l_max}.npy
  TEB_{case}_kl_list_{topology}_lmax_{l_max}.npy

Run from this folder:  python kl_computation.py
"""
import os
import numpy as np
import camb

directory_path = "./"
LAx_list = [0.9, 1.0, 1.1, 1.2, 1.3]          # LAx / L_circle
top_list = ["E7", "E8", "E9", "E10"]
cases = {
    "untilted": dict(L_circle=1.0,  x0="0_0_0"),
    "tilted":   dict(L_circle=0.73, x0="-0.1_0.34_0.0"),
}

# File names as written by run_file.py (E7/E9 use the label "lmax60", E8/E10 the real l_max)
fname = {
    "E7":  "fix_modes_c_lmlpmp_{case}_E7_LA{LA:.2f}_LAy0.0_Ly1.4_L2x0.7_L2z1_x={x0}_lmax60.npy",
    "E9":  "fix_modes_c_lmlpmp_{case}_E9_LA{LA:.2f}_LAy0.0_Ly1.4_L2x0.7_L2z1_x={x0}_lmax60.npy",
    "E8":  "fix_modes_c_lmlpmp_{case}_E8_LA{LA:.2f}_LAy0.0_LBx0.7_LBz1_LCy1.4_x={x0}_lmax15.npy",
    "E10": "fix_modes_c_lmlpmp_{case}_E10_LA{LA:.2f}_LAy0.0_LBx0.7_LBz1_LCy1.4_x={x0}_lmax15.npy",
}


# ------------------------------------------------------------------ CAMB reference spectra
_powers_cache = {}

def get_powers(l_max):
    """Tensor C_ell (TT, EE, BB, TE) in muK^2, same CAMB settings as the topology code."""
    if l_max not in _powers_cache:
        pars = camb.CAMBparams()
        pars.set_cosmology(H0=67.5, ombh2=0.022, omch2=0.122, mnu=0.06, omk=0, tau=0.06)
        pars.InitPower.set_params(As=2e-9, ns=0.965, r=0.1)
        pars.set_for_lmax(l_max)
        pars.WantTensors = True
        pars.set_accuracy(AccuracyBoost=3, lAccuracyBoost=3, lSampleBoost=100)
        pars.Accuracy.IntkAccuracyBoost = 3
        pars.Accuracy.SourcekAccuracyBoost = 3
        results = camb.get_results(pars)
        _powers_cache[l_max] = results.get_cmb_power_spectra(pars, raw_cl=True, CMB_unit='muK')['tensor']
    return _powers_cache[l_max]


def l_max_from_size(n):
    """n = sum_{l=2}^{l_max} (2l+1) = (l_max+1)^2 - 4."""
    l_max = int(round(np.sqrt(n + 4))) - 1
    assert (l_max + 1) ** 2 - 4 == n, f"matrix size {n} does not correspond to l_min = 2"
    return l_max


# ------------------------------------------------------------------ KL divergence
def kl_from_eigenvalues(w):
    w = np.real(w)
    if w.min() <= 0:
        print(f"    WARNING: non-positive eigenvalue {w.min():.3g} (matrix is not a valid covariance)")
    return (0.5 * np.sum(np.log(np.abs(w)) + 1 / w - 1),     # kl_P_Q
            0.5 * np.sum(-np.log(np.abs(w)) + w - 1))         # kl_Q_P


def kl_divergence(C, C_ref):
    """Eigenvalues of C_ref^{-1} C via Cholesky whitening: L^{-1} C L^{-H} is Hermitian
    and has the same eigenvalues, so eigvalsh can be used (real, stable)."""
    L = np.linalg.cholesky(C_ref)
    Linv = np.linalg.inv(L)
    W = Linv @ C @ Linv.conj().T
    W = (W + W.conj().T) / 2               # remove round-off asymmetry
    return kl_from_eigenvalues(np.linalg.eigvalsh(W))


def kl_diagonal_reference(C, c_ref):
    """Same as kl_divergence when the reference is diagonal (c_ref = its diagonal)."""
    s = 1 / np.sqrt(c_ref)
    W = C * s[:, None] * s[None, :]
    W = (W + W.conj().T) / 2
    return kl_from_eigenvalues(np.linalg.eigvalsh(W))


def compute_all_kl(path):
    C = np.load(path)                       # shape (6, n, n): TT, EE, BB, TE, EB, TB
    n = C.shape[1]
    l_max = l_max_from_size(n)
    powers = get_powers(l_max)
    ells = np.concatenate([[l] * (2 * l + 1) for l in range(2, l_max + 1)])
    cTT, cEE, cBB, cTE = (powers[ells, i] for i in range(4))

    kl_TT = kl_diagonal_reference(C[0], cTT)
    kl_EE = kl_diagonal_reference(C[1], cEE)
    kl_BB = kl_diagonal_reference(C[2], cBB)
    kl_TT_EE_BB = tuple(np.add(np.add(kl_TT, kl_EE), kl_BB))

    # Full TEB: rows/columns ordered (T, E, B); reference has TT, EE, BB, TE (no TB, EB)
    M = np.block([
        [C[0],          C[3],          C[5]],
        [C[3].conj().T, C[1],          C[4]],
        [C[5].conj().T, C[4].conj().T, C[2]],
    ])
    Z = np.zeros((n, n))
    R = np.block([
        [np.diag(cTT), np.diag(cTE), Z],
        [np.diag(cTE), np.diag(cEE), Z],
        [Z,            Z,            np.diag(cBB)],
    ])
    kl_TEB = kl_divergence(M, R)
    return l_max, kl_TT, kl_TT_EE_BB, kl_TEB


# ------------------------------------------------------------------ main loop
if __name__ == "__main__":
    for case, p in cases.items():
        for topology in top_list:
            res = {k: np.full((len(LAx_list), 2), np.nan) for k in ("TT", "TT_EE_BB", "TEB")}
            l_max_used = None
            for i, r in enumerate(LAx_list):
                path = directory_path + fname[topology].format(case=case, LA=r * p["L_circle"], x0=p["x0"])
                if not os.path.exists(path):
                    print(f"MISSING {case} {topology} LAx/Lcircle={r}: {path}")
                    continue
                l_max, kl_TT, kl_TT_EE_BB, kl_TEB = compute_all_kl(path)
                if l_max_used is not None and l_max != l_max_used:
                    print(f"    WARNING: l_max changes inside {case} {topology} ({l_max_used} -> {l_max})")
                l_max_used = l_max
                res["TT"][i], res["TT_EE_BB"][i], res["TEB"][i] = kl_TT, kl_TT_EE_BB, kl_TEB
                print(f"{case:8s} {topology:3s} LAx/Lcircle={r:.1f} (l_max={l_max}): "
                      f"KL_TT={kl_TT[0]:9.4f}  KL_TT+EE+BB={kl_TT_EE_BB[0]:9.4f}  KL_TEB={kl_TEB[0]:9.4f}   (kl_P_Q)")

            if l_max_used is None:
                continue
            for k, arr in res.items():
                np.save(f"{k}_{case}_kl_list_{topology}_lmax_{l_max_used}.npy", arr)
