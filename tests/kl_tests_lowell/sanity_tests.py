"""
Sanity tests for every fix_modes_c_lmlpmp_*.npy correlation matrix in this folder.
The four tests are the ones in Correlation_matrix_symmetries.ipynb:

  Test 1:  C^{XY}_{l m, l' -m'} = (-1)^{m+m'} C^{XY*}_{l -m, l' m'}     (m' < 0 only, as in the notebook)
  Test 2:  C^{XX}_{l m, l' m'}  = C^{XX*}_{l' m', l m}                  (Hermiticity, auto-correlations only)
  Test 3:  C^{XY}_{l -m, l' -m'} = (-1)^{m+m'} C^{XY*}_{l m, l' m'}     (all m, m')
  Test 4:  C_l = sum_m C_{lm,lm} / (2l+1) compared with the covering-space CAMB C_l
           (TT, EE, BB, TE; EB and TB must vanish in the covering space)

Matrix layout: C has shape (6, n, n) with spectra (TT, EE, BB, TE, EB, TB),
index (l, m) -> l(l+1) + m - 4, l_min = 2.

Run from this folder:   python sanity_tests.py
Outputs:  sanity_tests_results.txt  (human readable, APPROVED / REPROVED per test)
          sanity_tests_results.npy  (dict with all numbers, load with allow_pickle=True)
"""
import glob
import os
import numpy as np

SPECTRA = ["TT", "EE", "BB", "TE", "EB", "TB"]
AUTO = [0, 1, 2]

# Symmetry tolerance: max|lhs - rhs| / max|C^{XY}|.
# The matrices are only accurate to ~1e-6 relative, so 1e-14 (notebook value) would fail everything.
SYM_RTOL = 1e-5

# Test 4 (diagonal vs covering space): the topology legitimately suppresses/modifies the
# low multipoles, so the comparison is made only for l >= L4_MIN with a relative tolerance.
L4_MIN = 10
DIAG_RTOL = 0.10
# EB and TB are zero in the covering space: |C_l^{XY}| / sqrt(C_l^{XX} C_l^{YY}) must stay below this
DIAG_CROSS_ATOL = 0.10

directory = os.path.dirname(os.path.abspath(__file__))
OUT_TXT = os.path.join(directory, "sanity_tests_results.txt")
OUT_NPY = os.path.join(directory, "sanity_tests_results.npy")


# ------------------------------------------------------------------ helpers
def l_max_from_size(n):
    l_max = int(round(np.sqrt(n + 4))) - 1
    assert (l_max + 1) ** 2 - 4 == n, f"matrix size {n} does not correspond to l_min = 2"
    return l_max


def lm_arrays(l_max):
    ls = np.concatenate([[l] * (2 * l + 1) for l in range(2, l_max + 1)])
    ms = np.concatenate([np.arange(-l, l + 1) for l in range(2, l_max + 1)])
    return ls, ms


_powers_cache = {}

def get_powers(l_max):
    """Tensor C_ell (TT, EE, BB, TE) in muK^2, same CAMB settings as kl_computation.py."""
    if l_max not in _powers_cache:
        import camb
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


def worst(diff_abs, ls, ms, rows, cols):
    """(l, m, l', m') of the largest violation."""
    i, j = np.unravel_index(np.argmax(diff_abs), diff_abs.shape)
    return int(ls[rows[i]]), int(ms[rows[i]]), int(ls[cols[j]]), int(ms[cols[j]])


def verdict(ok):
    return "APPROVED" if ok else "REPROVED"


# ------------------------------------------------------------------ tests
def symmetry_tests(C, ls, ms):
    n = len(ls)
    flip = ls * (ls + 1) - ms - 4               # index of (l, -m)
    sign = (-1.0) ** ms
    S = np.outer(sign, sign)                    # (-1)^{m+m'}
    all_idx = np.arange(n)
    neg_mp = np.where(ms < 0)[0]                # columns with m' < 0 (test 1)

    res = {"test1": {}, "test2": {}, "test3": {}}
    for t, name in enumerate(SPECTRA):
        A = C[t]
        scale = np.abs(A).max()
        scale = scale if scale > 0 else 1.0

        # Test 1: C_{lm, l'm'} (m'<0)  vs  (-1)^{m+m'} C*_{l-m, l'-m'}
        lhs = A[:, neg_mp]
        rhs = S[:, neg_mp] * np.conj(A[np.ix_(flip, flip[neg_mp])])
        d = np.abs(lhs - rhs)
        res["test1"][name] = dict(rel_err=d.max() / scale, passed=d.max() / scale < SYM_RTOL,
                                  worst=worst(d, ls, ms, all_idx, neg_mp))

        # Test 3: C_{l-m, l'-m'}  vs  (-1)^{m+m'} C*_{lm, l'm'}   (all m, m')
        d = np.abs(A[np.ix_(flip, flip)] - S * np.conj(A))
        res["test3"][name] = dict(rel_err=d.max() / scale, passed=d.max() / scale < SYM_RTOL,
                                  worst=worst(d, ls, ms, all_idx, all_idx))

        # Test 2: Hermiticity, only for auto-correlations
        if t in AUTO:
            d = np.abs(A - A.conj().T)
            res["test2"][name] = dict(rel_err=d.max() / scale, passed=d.max() / scale < SYM_RTOL,
                                      worst=worst(d, ls, ms, all_idx, all_idx))
    return res


def diagonal_test(C, ls, l_max):
    powers = get_powers(l_max)
    ells = np.arange(2, l_max + 1)
    c_l = np.array([[np.real(np.diag(C[t])[ls == l]).mean() for l in ells] for t in range(6)])
    camb_cl = {"TT": powers[ells, 0], "EE": powers[ells, 1], "BB": powers[ells, 2], "TE": powers[ells, 3]}
    sel = ells >= L4_MIN

    res = {"ells": ells, "c_l": c_l}
    for t, name in enumerate(SPECTRA):
        if name in camb_cl:
            ref = camb_cl[name]
            if name == "TE":    # TE crosses zero: normalise by sqrt(TT EE) instead of TE itself
                rel = (c_l[t] - ref) / np.sqrt(powers[ells, 0] * powers[ells, 1])
            else:
                rel = (c_l[t] - ref) / ref
        else:                   # EB, TB: should be zero
            a, b = (1, 2) if name == "EB" else (0, 2)
            rel = c_l[t] / np.sqrt(np.abs(c_l[a] * c_l[b]))
        tol = DIAG_CROSS_ATOL if name in ("EB", "TB") else DIAG_RTOL
        err = np.abs(rel[sel]).max() if sel.any() else np.nan
        res[name] = dict(rel_dev=rel, max_rel_dev=err, passed=bool(err < tol),
                         worst_l=int(ells[sel][np.argmax(np.abs(rel[sel]))]) if sel.any() else None)
    return res


# ------------------------------------------------------------------ main
TEST_TITLES = {
    "test1": "Test 1: C_{l m, l' -m'} = (-1)^{m+m'} C*_{l -m, l' m'}   (m'<0)",
    "test2": "Test 2: C^{XX}_{l m, l' m'} = C^{XX*}_{l' m', l m}       (auto only)",
    "test3": "Test 3: C_{l -m, l' -m'} = (-1)^{m+m'} C*_{l m, l' m'}",
    "test4": f"Test 4: diagonal C_l vs covering space (CAMB), l >= {L4_MIN}",
}

if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(directory, "fix_modes_c_lmlpmp_*.npy")))
    all_results = {}
    lines = [
        "Sanity tests of fix_modes correlation matrices",
        f"Symmetry tolerance (tests 1-3): max|lhs-rhs| / max|C| < {SYM_RTOL:g}",
        f"Test 4 tolerance: |C_l/C_l^CAMB - 1| < {DIAG_RTOL:g} for TT,EE,BB "
        f"(TE normalised by sqrt(TT EE)); |C_l^XY|/sqrt(C_l^XX C_l^YY) < {DIAG_CROSS_ATOL:g} for EB,TB; l >= {L4_MIN}",
        "=" * 100,
    ]
    summary = []

    for f in files:
        name = os.path.basename(f)
        print(f"Testing {name}")
        C = np.load(f)
        l_max = l_max_from_size(C.shape[1])
        ls, ms = lm_arrays(l_max)

        res = symmetry_tests(C, ls, ms)
        res["test4"] = diagonal_test(C, ls, l_max)
        res["l_max"] = l_max
        all_results[name] = res

        lines += ["", name, f"  l_max = {l_max}"]
        file_ok = True
        for key in ("test1", "test2", "test3"):
            lines.append("  " + TEST_TITLES[key])
            for spec, r in res[key].items():
                l, m, lp, mp = r["worst"]
                lines.append(f"    {spec}: {verdict(r['passed'])}   rel_err = {r['rel_err']:.2e}"
                             f"   (worst at l,m,l',m' = {l},{m},{lp},{mp})")
                file_ok &= r["passed"]
        lines.append("  " + TEST_TITLES["test4"])
        for spec in SPECTRA:
            r = res["test4"][spec]
            lines.append(f"    {spec}: {verdict(r['passed'])}   max_rel_dev = {r['max_rel_dev']:.2e}"
                         f"   (worst at l = {r['worst_l']})")
            file_ok &= r["passed"]
        lines.append(f"  OVERALL: {verdict(file_ok)}")
        summary.append(f"{verdict(file_ok)}  {name}")

    lines += ["", "=" * 100, "SUMMARY", *summary]
    with open(OUT_TXT, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    np.save(OUT_NPY, all_results, allow_pickle=True)
    print("\n".join(["", "SUMMARY", *summary]))
    print(f"\nResults written to {OUT_TXT} and {OUT_NPY}")
