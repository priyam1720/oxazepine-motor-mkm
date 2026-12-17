"""
STEP 8 -- Does the conclusion depend on how the entropy of the soft modes is treated?

Question  Is the rotation too slow with quasi-harmonic (qRRHO) free energies too?
Why here  Uses the small model (validated in step 6). Only R1 and the two Si-face TS
          energies are available for every treatment, so the pre-reaction complexes are
          left out; this script first shows (as step 3) that leaving them out changes the
          ee by < 0.1 %.

What it does
  Small model without complexes, harmonic and quasi-harmonic free energies (Grimme
  50/100/150 cm-1, Truhlar 100 cm-1), both systems, 5 mM water held constant
  (Table S22). Cross-check: without complexes and with CPA and water constant the
  model is linear, so its final ee is also obtained exactly from a 2x2 linear system.

Run       python step8_qrrho.py      (inside this folder)
Output    results/report.txt, results/table_S_MKM_QH.csv, results/scan_<system>_<treatment>.csv,
          results/Fig_step8_qrrho.png/.pdf
"""
import numpy as np
import mkm_core as mc

W = mc.COND['water_mM']['main']
MAX_CPLX = 0.1     # % -- allowed effect of leaving out the complexes
RANGE = {'naphthalene': (8.00, 18.88), 'benzene': (6.00, 15.00)}
STEP_R1 = 0.25
STYLE = {'harmonic': ('0.1', '-'), 'G50': (mc.ORANGE, '--'), 'G100': (mc.GREEN, '-.'), 'G150': (mc.VERM, ':'),
         'T100': (mc.BLUE, (0, (6, 2, 1, 2)))}


def analytic_ee(system, R1, ts2, ts3):
    """exact infinite-time ee of 2x <=> 3x, 2x/3x + CPA + H2O -> products (CPA, water constant)"""
    c = mc.COND[system]
    k1 = float(mc.eyring(R1))
    cw = c['CPA_mM'] * mc.MM * W * mc.MM
    ka2, ka3 = float(mc.eyring(ts2)) * cw, float(mc.eyring(ts3)) * cw
    A_ = np.array([[-k1 - ka2, k1], [k1, -k1 - ka3]])
    x0 = np.array([c['sub2_mM'], c['sub3_mM']]) * mc.MM
    y = -np.linalg.solve(A_, x0)               # time integrals of [2x] and [3x]
    p2, p3 = ka2 * y[0], ka3 * y[1]
    return (p2 - p3) / (p2 + p3) * 100.0


L = mc.start(f'STEP 8 -- small model without complexes, harmonic and qRRHO free energies (1 M, water {W} mM constant)')
A = L.append
chk, summ, table, SC = [], {}, [], {}
# leaving out the complexes: full model with and without them (as in step 3)
for system in mc.SYSTEMS:
    G, _ = mc.energies(system)
    e1 = mc.Model(system, mc.full_network(), G, W).final_ee()
    e2 = mc.Model(system, mc.full_network(complexes=False), G, W).final_ee()
    A(f'  {system}: full model ee {e1:.4f} %, without complexes {e2:.4f} % (change {e2 - e1:+.4f})')
    chk.append((f'{system}: effect of leaving out the complexes (%) < {MAX_CPLX}', abs(e2 - e1), abs(e2 - e1) < MAX_CPLX))
A('  note: the small model has only the Si-face TSs. For benzene its limit (Si only) is 0.18 % higher than the')
A('        full-model limit (Si + Re); for naphthalene the Re-face TSs make no difference.')
A('')
A(f'  {"system":12s} {"treatment":9s} {"R1":>6s} {"TS maj":>7s} {"TS min":>7s} {"ddG":>6s} {"ee %":>8s} '
  f'{"exact ee %":>10s} {"limit %":>8s} {"k_rot/k_add":>11s} {"lowering":>8s}')
for r in mc.read_csv('qrrho_barriers.csv'):
    system, tr = r['system'], r['treatment']
    R1, t2, t3 = float(r['R1']), float(r['TS_major']), float(r['TS_minor'])
    make = lambda R1_: mc.Model(system, mc.small_network(complexes=False), mc.small_energies(R1_, 0, 0, t2, t3), W)
    m0 = make(R1)
    sol = m0.run()
    ee = m0.ee(sol.y[:, -1])
    ex = analytic_ee(system, R1, t2, t3)
    ch, rg = m0.ch_limit(), m0.regime()
    R1_lim, low = mc.lowering_needed(lambda R1_: make(R1_).final_ee(), R1, ch)
    sc = mc.scan(make, mc.scan_grid(*RANGE[system], STEP_R1, R1))
    mc.write_csv(f'scan_{system}_{tr}.csv', ['R1_kcal_mol', 'ee_percent', 'conversion_percent'],
                 [[f'{a:.2f}', f'{e:.6f}', f'{c:.4f}'] for a, e, c in sc])
    A(f'  {system:12s} {tr:9s} {R1:6.2f} {t2:7.2f} {t3:7.2f} {t3 - t2:6.2f} {ee:8.3f} {ex:10.3f} {ch:8.2f} '
      f'{rg["ratio"]:11.3e} {low:8.2f}')
    chk += [(f'{system} {tr}: {a}', b, c) for a, b, c in m0.checks(sol)]
    chk.append((f'{system} {tr}: ODE ee = exact ee (%)', abs(ee - ex), abs(ee - ex) < 1e-4))
    conv = min(c for _, _, c in sc)
    chk += [(f'{system} {tr}: full conversion at every scan point (min %)', conv, conv > 99.9),
            (f'{system} {tr}: lowering found', low, low == low)]
    table.append([system, tr, f'{ee:.2f}', f'{rg["ratio"]:.1e}', f'{ch:.1f}', f'{low:.2f}'])
    SC[(system, tr)] = sc
    summ.setdefault(system, {})[tr] = dict(R1=R1, TS_major=t2, TS_minor=t3, ddG=t3 - t2, ee_dft=ee, ee_exact=ex,
                                           ch_limit=ch, ratio_dft=rg['ratio'], lowering=low)
mc.write_csv('table_S_MKM_QH.csv', ['system', 'treatment', 'ee_at_DFT_R1', 'rotation_over_addition', 'CH_limit',
                                    'lowering_needed'], table)

# ── figure: ee against R1 for every treatment ────────────────────────────────────
plt = mc.plt_setup()
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.6))
for ax, system in zip(axs, ('benzene', 'naphthalene')):
    for tr, (c, ls) in STYLE.items():
        v = summ[system][tr]
        sc = SC[(system, tr)]
        ax.plot([a for a, _, _ in sc], [e for _, e, _ in sc], ls=ls, color=c, lw=1.5,
                label=f'{tr} (limit {v["ch_limit"]:.1f}%)')
        ax.plot(v['R1'], v['ee_dft'], 'o', ms=6, mfc='white', mec=c, mew=1.4, zorder=5)
    ax.axhline(0, color='0.7', lw=0.6)
    ax.set_xlabel('rotation barrier R$_1$ (kcal mol$^{-1}$)')
    ax.set_ylabel('final ee (%)')
    ax.set_ylim(-50, 100)
    ax.grid(alpha=0.25, lw=0.5)
    ax.set_title(f'({"ab"[system == "naphthalene"]}) {mc.COND[system]["label"]}', loc='left', fontsize=9)
    if system == 'benzene':
        ax.legend(frameon=False, fontsize=6.5, loc='lower left')
    else:
        ax.legend(frameon=False, fontsize=6.3, loc='upper left', bbox_to_anchor=(0.0, 0.85), labelspacing=0.25)
fig.tight_layout()
mc.save_fig(fig, 'Fig_step8_qrrho')

A('\n-- CHECKS --')
cl, ok_all = mc.check_lines(chk)
L += cl
n, b = summ['naphthalene'], summ['benzene']
A(f'\n  CONCLUSION: naphthalene -- with every treatment the rotation is '
  f'{1 / max(v["ratio_dft"] for v in n.values()):.0f}-{1 / min(v["ratio_dft"] for v in n.values()):.0f} times slower '
  f'than water addition and R1 must be lowered by {min(v["lowering"] for v in n.values()):.2f}-'
  f'{max(v["lowering"] for v in n.values()):.2f} kcal/mol; benzene -- lowering needed '
  f'{max(v["lowering"] for v in b.values()):.2f} with every treatment (Curtin-Hammett control).')
mc.write_report(L)
mc.save_summary(dict(all_checks_passed=ok_all, water_mM=W, **summ))
print(f'STEP 8  qRRHO: naphthalene lowering {min(v["lowering"] for v in n.values()):.2f}-'
      f'{max(v["lowering"] for v in n.values()):.2f}, benzene max {max(v["lowering"] for v in b.values()):.2f}  '
      f'{"PASS" if ok_all else "FAIL"}')
