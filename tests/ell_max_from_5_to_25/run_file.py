import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from numba import cuda
import os, multiprocessing as mp
#from src.E7  import E7
from src.E7 import E7
from src.E9  import E9
from src.E8_fix_modes  import E8
from src.E10_fix_modes import E10
import numpy as np
import time

def run_topology(topology, LAx, LAy, L1y = 0.1, L2x = 0.1, L2z = 0.1, LBx = 0.1, LBz = 0.1, LCy = 0.1,
                 l_max = 10, l_min = 2, x0 = np.array([0.0, 0.0, 0.0]), l_range= np.array([[2,2]]), lp_range= np.array([[2,2]])):
  # E7 / E9 use (LAx, LAy, L1y, L2x, L2z); E8 / E10 use (LAx, LAy, LBx, LBz, LCy)

  if topology in ('E7', 'E9'):
    import parameter_files.default_E7 as parameter_file

    param = parameter_file.parameter
    param['topology'] = topology
    param['LAx'] = LAx
    param['LAy'] = LAy
    param['L1y'] = L1y
    param['L2x'] = L2x
    param['L2z'] = L2z

  elif topology in ('E8', 'E10'):
    import parameter_files.default_E8 as parameter_file

    param = parameter_file.parameter
    param['topology'] = topology
    param['LAx'] = LAx
    param['LAy'] = LAy
    param['LBx'] = LBx
    param['LBz'] = LBz
    param['LCy'] = LCy

  else:
    raise ValueError(f'Unknown topology: {topology}')

  param['l_max'] = l_max
  param['l_min'] = l_min
  param['node'] = 1
  param['x0'] = x0

  if param['topology'] == 'E7':
    a = E7(param=param, make_run_folder=True)
  elif param['topology'] == 'E9':
    a = E9(param=param, make_run_folder=True)
  elif param['topology'] == 'E8':
    a = E8(param=param, make_run_folder=True)
  elif param['topology'] == 'E10':
    a = E10(param=param, make_run_folder=True)

  c_ell = a.calculate_c_lmlpmp(
    plot_param={
      'l_ranges':l_range,
      'lp_ranges': lp_range,
    }
  )

  return c_ell

#"/share/storage5/ricardogonzatto/cov_matrices_spaces/"
#x_points = np.array([0.9, 1, 1.1, 1.2, 1.3])
l_max_list = [25]

# ----------------------------------------------------------------- E7
L_circle = 1
L_1y = 1.4
L_Ay = 0.0
L_2x = 0.7
L_2z = 1

for l_max in l_max_list:
    a = 0.9
    C_lmlpmp_untilted = run_topology(topology = 'E7', LAx = a * L_circle, LAy = L_Ay, L1y = L_1y, L2x = L_2x, L2z = L_2z,
              l_max = l_max, x0= np.array([0.0, 0.0, 0.0], dtype=np.float64),
              l_range = np.array([[2,l_max]]), lp_range = np.array([[2,l_max]]))

    np.save(f'c_lmlpmp_untilted_E7_LA{a * L_circle:.2f}_LAy{L_Ay}_Ly{L_1y}_L2x{L_2x}_L2z{L_2z}_x=0_0_0_lmax{l_max}', C_lmlpmp_untilted)

L_circle = 0.714
L_1y = 1.4
L_Ay = 0.0
L_2x = 0.7
L_2z = 1

for l_max in l_max_list:
    a = 0.9
    C_lmlpmp_tilted = run_topology(topology = 'E7', LAx = a * L_circle, LAy = L_Ay, L1y = L_1y, L2x = L_2x, L2z = L_2z,
              l_max = l_max, x0= np.array([-0.1, 0.35, 0.0], dtype=np.float64),
              l_range = np.array([[2,l_max]]), lp_range = np.array([[2,l_max]]))
    np.save(f'c_lmlpmp_tilted_E7_LA{a * L_circle:.2f}_LAy{L_Ay}_Ly{L_1y}_L2x{L_2x}_L2z{L_2z}_x=-0.1_0.35_0.0_lmax{l_max}', C_lmlpmp_tilted)

# ----------------------------------------------------------------- E9
L_circle = 1
L_1y = 1.4
L_Ay = 0.0
L_2x = 0.7
L_2z = 1

for l_max in l_max_list:
    a = 0.9
    C_lmlpmp_untilted = run_topology(topology = 'E9', LAx = a * L_circle, LAy = L_Ay, L1y = L_1y, L2x = L_2x, L2z = L_2z,
              l_max = l_max, x0= np.array([0.0, 0.0, 0.0], dtype=np.float64),
              l_range = np.array([[2,l_max]]), lp_range = np.array([[2,l_max]]))

    np.save(f'c_lmlpmp_untilted_E9_LA{a * L_circle:.2f}_LAy{L_Ay}_Ly{L_1y}_L2x{L_2x}_L2z{L_2z}_x=0_0_0_lmax{l_max}', C_lmlpmp_untilted)

L_circle = 0.714
L_1y = 1.4
L_Ay = 0.0
L_2x = 0.7
L_2z = 1

for l_max in l_max_list:
    a = 0.9
    C_lmlpmp_tilted = run_topology(topology = 'E9', LAx = a * L_circle, LAy = L_Ay, L1y = L_1y, L2x = L_2x, L2z = L_2z,
             l_max = l_max, x0= np.array([-0.1, 0.35, 0.0], dtype=np.float64),
             l_range = np.array([[2,l_max]]), lp_range = np.array([[2,l_max]]))
    np.save(f'c_lmlpmp_tilted_E9_LA{a * L_circle:.2f}_LAy{L_Ay}_Ly{L_1y}_L2x{L_2x}_L2z{L_2z}_x=-0.1_0.34_0.0_lmax{l_max}', C_lmlpmp_tilted)

# # ----------------------------------------------------------------- E8 and E10
# LAy = 0.0
# LBx = 0.7
# LBz = 1
# LCy = 1.4

# for topology in ('E8', 'E10'):

#     L_circle = 1
#     for a in x_points:
#         C_lmlpmp_untilted = run_topology(topology = topology, LAx = a * L_circle, LAy = LAy, LBx = LBx, LBz = LBz, LCy = LCy,
#                   l_max = l_max, x0= np.array([0.0, 0.0, 0.0], dtype=np.float64),
#                   l_range = np.array([[2,l_max]]), lp_range = np.array([[2,l_max]]))
#         np.save(f'fix_modes_c_lmlpmp_untilted_{topology}_LA{a * L_circle:.2f}_LAy{LAy}_LBx{LBx}_LBz{LBz}_LCy{LCy}_x=0_0_0_lmax{l_max}', C_lmlpmp_untilted)

#     L_circle = 0.73
#     for a in x_points:
#         C_lmlpmp_tilted = run_topology(topology = topology, LAx = a * L_circle, LAy = LAy, LBx = LBx, LBz = LBz, LCy = LCy,
#                  l_max = l_max, x0= np.array([-0.1, 0.34, 0.0], dtype=np.float64),
#                  l_range = np.array([[2,l_max]]), lp_range = np.array([[2,l_max]]))
#         np.save(f'fix_modes_c_lmlpmp_tilted_{topology}_LA{a * L_circle:.2f}_LAy{LAy}_LBx{LBx}_LBz{LBz}_LCy{LCy}_x=-0.1_0.34_0.0_lmax{l_max}', C_lmlpmp_tilted)
