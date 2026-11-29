"""
Isolate the effect of the odd n_x modes (k_y = 0 subspace) in E7.

Both versions have the B sign fix ("Minus signal problem"); the ONLY difference is:
  - E7_fix_B_minus : original modes, only even n_x in subspace 1
  - E7_fix_modes   : all n_x (even + odd) in subspace 1

Computes 4 matrices at LAx / L_circle = 0.9:
  fix_B_minus untilted, fix_B_minus tilted, fix_modes untilted, fix_modes tilted

Run from this folder:  nohup python3 run_file.py > run.log 2>&1 &
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
from src.E7_fix_B_minus import E7 as E7_fix_B_minus
from src.E7_fix_modes import E7 as E7_fix_modes
import parameter_files.default_E7 as parameter_file

VERSIONS = {
    'fix_B_minus': E7_fix_B_minus,
    'fix_modes': E7_fix_modes,
}


def run_E7(E7_class, LAx, LAy, L1y, L2x, L2z, l_max, x0, l_min=2):
  param = dict(parameter_file.parameter)   # copy, so runs don't share state
  param['topology'] = 'E7'
  param['LAx'] = LAx
  param['LAy'] = LAy
  param['L1y'] = L1y
  param['L2x'] = L2x
  param['L2z'] = L2z
  param['l_max'] = l_max
  param['l_min'] = l_min
  param['node'] = 1
  param['x0'] = x0

  a = E7_class(param=param, make_run_folder=True)
  return a.calculate_c_lmlpmp(
    plot_param={
      'l_ranges': np.array([[l_min, l_max]]),
      'lp_ranges': np.array([[l_min, l_max]]),
    }
  )


if __name__ == '__main__':
  a = 0.9          # LAx / L_circle (topological point)
  l_max = 15
  L_1y = 1.4
  L_Ay = 0.0
  L_2x = 0.7
  L_2z = 1

  cases = {
    'untilted': dict(L_circle=1.0,  x0=np.array([0.0, 0.0, 0.0], dtype=np.float64),  x0_label='0_0_0'),
    'tilted':   dict(L_circle=0.73, x0=np.array([-0.1, 0.34, 0.0], dtype=np.float64), x0_label='-0.1_0.34_0.0'),
  }

  for version, E7_class in VERSIONS.items():
    for case, p in cases.items():
      LAx = a * p['L_circle']
      out = (f"{version}_c_lmlpmp_{case}_E7_LA{LAx:.2f}_LAy{L_Ay}_Ly{L_1y}_L2x{L_2x}_L2z{L_2z}"
             f"_x={p['x0_label']}_lmax{l_max}.npy")
      if os.path.exists(out):
        print(f'SKIP (already exists): {out}', flush=True)
        continue
      print(f'=== {version} {case} LAx={LAx:.3f} l_max={l_max}', flush=True)
      C = run_E7(E7_class, LAx=LAx, LAy=L_Ay, L1y=L_1y, L2x=L_2x, L2z=L_2z, l_max=l_max, x0=p['x0'])
      np.save(out, C)
      print(f'saved {out}', flush=True)
