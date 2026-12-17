"""
STEP 2 -- What ee does the DFT free-energy profile predict?

Question  With the DFT barriers, what ee does the full model give, and why?
Why here  This is the main result; the later steps test it.

What it does
  Full model (Table S18) of both systems at the DFT barriers, 5 mM dissolved water
  held constant (main text): final ee, Curtin-Hammett limit, rotation and water-addition
  rates at the start (effective barriers), time course, and checks (conservation, water
  constant, no negative concentration, three solver settings).

Run       python step2_full_model.py      (inside this folder)
Output    results/report.txt, results/timecourse_<system>.csv,
          results/FigS_MKM_time.png/.pdf  (Figure S10)
"""
import numpy as np
from matplotlib.lines import Line2D
import mkm_core as mc

W = mc.COND['water_mM']['main']
L = mc.start(f'STEP 2 -- full model at the DFT barriers (M06-2X, 1 M, water {W} mM held constant)')
A = L.append
chk, summ, TC = [], {}, {}
for system in mc.SYSTEMS:
    G, lab = mc.energies(system)
    m = mc.Model(system, mc.full_network(), G, W)
    sol = m.run(npts=300)
    Y, t = sol.y, sol.t
    ee, conv, ch, rg = m.ee(Y[:, -1]), m.conversion(Y[:, -1]), m.ch_limit(), m.regime()
    ee_fast = mc.Model(system, mc.full_network(), mc.with_R1(G, 3.0), W).final_ee()
    spread_d, spread = m.solver_spread()
    c = mc.COND[system]
    x = c['x']
    A(f'\n-- {c["label"]} --')
    A(f'  [2{x}]0 = {c["sub2_mM"]} mM, [3{x}]0 = {c["sub3_mM"]} mM, CPA {c["CPA_mM"]} mM, '
      f'water {W} mM (constant), {mc.COND["time_h"]} h, {mc.T} K')
    A(f'  final ee                                   : {ee:10.4f} %   (er {50 + ee / 2:.2f} : {50 - ee / 2:.2f})')
    t99 = t[np.argmax(np.array([m.conversion(Y[:, i]) for i in range(len(t))]) >= 99)]
    A(f'  conversion                                 : {conv:10.4f} %   (99 % reached after {t99:.2g} s)')
    A(f'  Curtin-Hammett limit (Boltzmann, Si + Re)  : {ch:10.4f} %')
    A(f'  model with very fast rotation (R1 = 3)     : {ee_fast:10.4f} %')
    A(f'  water addition to 2{x}, start (pseudo-1st)   : {rg["k_add_2"]:10.4e} s^-1   effective barrier {rg["eff_barrier_2"]:.2f}')
    A(f'  water addition to 3{x}, start (pseudo-1st)   : {rg["k_add_3"]:10.4e} s^-1   effective barrier {rg["eff_barrier_3"]:.2f}')
    A(f'  free CPA after the complex pre-equilibrium : {rg["free_CPA_mM"]:10.4f} mM (of {c["CPA_mM"]} mM)')
    A(f'  rotation 2{x} -> 3{x} (R1)                     : {rg["k_rot"]:10.4e} s^-1')
    A(f'  rotation / fastest water addition          : {rg["ratio"]:10.4e}')
    A('  -> ' + ('rotation much faster than water addition: Curtin-Hammett control' if rg['ratio'] > 10 else
                 'rotation slower than water addition: ee below the Curtin-Hammett limit'))
    if ee > ch:
        A(f'  note: the ee is {ee - ch:.4f} % above the Boltzmann limit because a little 3{x}\' rotates back to 2{x}\' (R6)')
        A('        before ring opening; the limit counts only the water-addition TSs.')
    for k, v in spread_d.items():
        A(f'      solver {k:22s} ee {v:.8f} %')
    A('  final concentrations (mM):  ' + '  '.join(f'{mc.name(system, s)} {Y[m.ix[s], -1] / mc.MM:.4g}' for s in m.sp))
    chk += [(f'{system}: {a}', b, c_) for a, b, c_ in m.checks(sol)]
    chk.append((f'{system}: ee spread over three solver settings (%)', spread, spread < 1e-4))
    chk.append((f'{system}: conversion > 99.9 %', conv, conv > 99.9))
    chk.append((f'{system}: fast-rotation model reaches the C-H limit (within 0.01 %)',
                abs(ee_fast - ch), abs(ee_fast - ch) < 0.01))
    ee_t = np.array([m.ee(Y[:, i]) for i in range(len(t))])
    names = [mc.name(system, s).replace("''", '″').replace("'", '′') for s in m.sp]
    mc.write_csv(f'timecourse_{system}.csv', ['t_s'] + [n + '_mM' for n in names] + ['ee_percent'],
                 [[f'{t[i]:.6e}'] + [f'{Y[j, i] / mc.MM:.6e}' for j in range(len(m.sp))] +
                  ['' if not np.isfinite(ee_t[i]) else f'{ee_t[i]:.6f}'] for i in range(len(t))])
    TC[system] = (t, {n: Y[j] / mc.MM for j, n in enumerate(names)}, ee_t)
    summ[system] = dict(ee=ee, conversion=conv, t99_s=t99, ch_limit=ch, ee_fast_rotation=ee_fast, **rg, solver_spread=spread)

# ── Figure S10 ────────────────────────────────────────────────────────────
plt = mc.plt_setup()
fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.9))
for row, system in enumerate(('benzene', 'naphthalene')):
    x = mc.COND[system]['x']
    t, d, e = TC[system]
    s = summ[system]
    m = t > 0
    a = axs[row, 0]
    for k, c, ls in ((f'2{x}', mc.BLUE, '-'), (f'3{x}', mc.VERM, '-'), (f'1{x}″', mc.BLUE, '--'), (f'4{x}″', mc.VERM, '--')):
        a.semilogx(t[m], d[k][m], color=c, ls=ls, lw=1.5, label=k)
    a.set_ylabel('concentration (mM)')
    a.set_ylim(bottom=0)
    a.legend(frameon=False, fontsize=7, loc='center right')
    G, _ = mc.energies(system)
    nm = 'Benzene motor' if system == 'benzene' else 'Naphthalene model'
    a.set_title(f'({"ab"[row]}) {nm} (R$_1$ = {G["TSx_rot1"]:.2f})', loc='left', fontsize=9)
    a = axs[row, 1]
    a.semilogx(t[m], d['CPA'][m], color='k', lw=1.3)
    for k, c, ls in ((f'Int2{x}1', mc.BLUE, ':'), (f'Int3{x}1', mc.VERM, ':'), (f'Int2{x}2', mc.BLUE, '-.'),
                     (f'Int3{x}2', mc.VERM, '-.')):
        a.semilogx(t[m], d[k][m], color=c, ls=ls, lw=1.3)
    a.set_yscale('log')
    a.set_ylim(1e-6, 20)
    a.set_ylabel('concentration (mM)')
    hh = [Line2D([], [], color='k', lw=1.3), Line2D([], [], color='0.4', lw=1.3, ls=':'),
          Line2D([], [], color='0.4', lw=1.3, ls='-.')]
    a.legend(hh, ['CPA (free)', 'complexes', 'hemiaminals'], frameon=False, fontsize=6.5, loc='lower right',
             handlelength=1.6, borderaxespad=0.1, bbox_to_anchor=(1.03, 0.0))
    a = axs[row, 2]
    mm = m & np.isfinite(e)
    a.semilogx(t[mm], e[mm], color='0.15', lw=1.6)
    a.axhline(s['ch_limit'], color='0.5', ls=':', lw=0.9)
    a.text(2e-6, s['ch_limit'] + 2, f'Curtin–Hammett limit {s["ch_limit"]:.1f}%', fontsize=7, color='0.35')
    a.text(0.97, 0.06, f'final {s["ee"]:.1f}%', transform=a.transAxes, ha='right', fontsize=8)
    a.set_ylim(0, 100)
    a.set_ylabel('ee (%)')
    for a in axs[row]:
        a.set_xlim(1e-6, 1e5)
        a.grid(alpha=0.25, lw=0.5)
for a in axs[1]:
    a.set_xlabel('time (s)')
fig.tight_layout()
mc.save_fig(fig, 'FigS_MKM_time')

A('\n-- CHECKS --')
cl, ok_all = mc.check_lines(chk)
L += cl
A(f'\n  OVERALL: {"ALL CHECKS PASSED" if ok_all else "CHECK FAILED"}')
mc.write_report(L)
mc.save_summary(dict(all_checks_passed=ok_all, water_mM=W, **summ))
print(f'STEP 2  full model: benzene ee {summ["benzene"]["ee"]:.2f} % (limit {summ["benzene"]["ch_limit"]:.2f}), '
      f'naphthalene ee {summ["naphthalene"]["ee"]:.2f} % (limit {summ["naphthalene"]["ch_limit"]:.2f})  '
      f'{"PASS" if ok_all else "FAIL"}')
