"""
STEP 7 -- Does the conclusion depend on the density functional?

Question  Is the rotation too slow with other functionals too?
Why here  Uses the small model, which step 6 showed to give the same result as the full model.

What it does
  Small model of the naphthalene model with single-point energies of M06-2X, wB97X-D,
  B3LYP-D3 and B3LYP-D3(BJ) (def2-TZVP, SMD(cyclohexane), on the M06-2X/def2-SVP
  geometries with M06-2X/def2-SVP thermal corrections), 5 mM water held constant:
  ee at the DFT R1, Curtin-Hammett limit, lowering needed, and an R1 scan
  (Table S21, Figure S12).

Run       python step7_functionals.py      (inside this folder)
Output    results/report.txt, results/scan_<level>.csv (w = omega), results/table_S_MKM3.csv,
          results/FigS_MKM_levels.png/.pdf
"""
import mkm_core as mc

SYSTEM = 'naphthalene'
W = mc.COND['water_mM']['main']
R1_MIN, STEP_R1 = 10.0, 0.20        # scan from the DFT R1 down to about 10 kcal/mol
EXP = mc.COND[SYSTEM]['exp_ee_percent']
STYLE = {'M06-2X': (mc.BLUE, '-'), 'ωB97X-D': (mc.ORANGE, '--'), 'B3LYP-D3': (mc.GREEN, '-.'),
         'B3LYP-D3(BJ)': (mc.VERM, ':')}

L = mc.start(f'STEP 7 -- small model at four levels of theory (naphthalene model, 1 M, water {W} mM constant)')
A = L.append
A('  energies relative to 2c/3c + CPA + H2O; def2-TZVP SMD(cyclohexane) single points on M06-2X/def2-SVP geometries\n')
A(f'  {"level":14s} {"R1":>6s} {"Int2c1":>7s} {"Int3c1":>7s} {"TS2c1":>6s} {"TS3c1":>6s} {"ddG":>5s} {"eff.":>6s} '
  f'{"ee %":>7s} {"limit %":>8s} {"lowering":>8s} {"k_rot/k_add":>11s}')
chk, summ, table, SC = [], {}, [], {}
for row in mc.read_csv('small_model_functionals.csv'):
    lv = row['level']
    v = [float(row[k]) for k in ('R1', 'Int2c1(Si)', 'Int3c1(Si)', 'TS2c1(Si)', 'TS3c1(Si)')]
    R1_dft = v[0]
    make = lambda R1: mc.Model(SYSTEM, mc.small_network(), mc.small_energies(R1, *v[1:]), W)
    m0 = make(R1_dft)
    sol = m0.run()
    ee, ch, rg = m0.ee(sol.y[:, -1]), m0.ch_limit(), m0.regime()
    R1_lim, low = mc.lowering_needed(lambda R1: make(R1).final_ee(), R1_dft, ch)
    grid = [round(R1_dft - STEP_R1 * i, 2) for i in range(int((R1_dft - R1_MIN) / STEP_R1 + 1e-9) + 1)][::-1]
    sc = mc.scan(make, grid)
    mc.write_csv(f'scan_{lv.replace("ω", "w")}.csv', ['R1_kcal_mol', 'lowering_kcal_mol', 'ee_percent', 'conversion_percent'],
                 [[f'{R1:.2f}', f'{R1_dft - R1:.2f}', f'{e:.6f}', f'{c:.4f}'] for R1, e, c in sc])
    ddg = v[4] - v[3]
    A(f'  {lv:14s} {v[0]:6.2f} {v[1]:7.2f} {v[2]:7.2f} {v[3]:6.2f} {v[4]:6.2f} {ddg:5.2f} {rg["eff_barrier_2"]:6.2f} '
      f'{ee:7.2f} {ch:8.2f} {low:8.2f} {rg["ratio"]:11.3e}')
    chk += [(f'{lv}: {a}', b, c) for a, b, c in m0.checks(sol)]
    conv = min(c for _, _, c in sc)
    chk += [(f'{lv}: full conversion at every scan point (min %)', conv, conv > 99.9),
            (f'{lv}: lowering found', low, low == low)]
    table.append([lv, f'{v[0]:.2f}', f'{v[1]:+.2f}' if v[1] > 0 else f'{v[1]:.2f}', f'{v[2]:.2f}', f'{v[3]:.2f}',
                  f'{v[4]:.2f}', f'{ddg:.2f}', f'{rg["eff_barrier_2"]:.2f}', f'{ee:.2f}', f'{ch:.2f}', f'{low:.2f}'])
    SC[lv] = sc
    summ[lv] = dict(R1=v[0], Int2=v[1], Int3=v[2], TS2=v[3], TS3=v[4], ddG=ddg, eff_barrier=rg['eff_barrier_2'],
                    ee_dft=ee, ch_limit=ch, lowering=low, R1_at_limit=R1_lim, ratio_dft=rg['ratio'],
                    gap_R1_minus_eff=v[0] - rg['eff_barrier_2'])
mc.write_csv('table_S_MKM3.csv', ['level', 'R1', 'Int2c1(Si)', 'Int3c1(Si)', 'TS2c1(Si)', 'TS3c1(Si)', 'ddG',
                                  'effective_barrier', 'ee_at_DFT_R1', 'CH_limit', 'lowering_needed'], table)

# ── Figure S12 ──────────────────────────────────────────────────────────
plt = mc.plt_setup()
fig, ax = plt.subplots(figsize=(6.3, 3.9))
for lv, (c, ls) in STYLE.items():
    v = summ[lv]
    ax.plot([r[0] for r in SC[lv]], [r[1] for r in SC[lv]], ls=ls, lw=1.8, color=c, label=f'{lv} (limit {v["ch_limit"]:.1f}%)')
    ax.plot(v['R1'], v['ee_dft'], 'o', ms=7, mfc='white', mec=c, mew=1.6, zorder=5)
ax.axhline(EXP, color=mc.GREY, ls=(0, (6, 2, 1, 2)), lw=1)
ax.text(10.15, EXP + 1.5, f'experiment {EXP:.0f}%', fontsize=8, color=mc.GREY)
ax.set_xlabel('rotation barrier R$_1$ (kcal mol$^{-1}$)')
ax.set_ylabel('final ee (%)')
ax.set_xlim(10, 18.2)
ax.set_ylim(-2, 100)
ax.grid(alpha=0.25, lw=0.5)
ax.legend(frameon=False, loc='lower left')
fig.tight_layout()
mc.save_fig(fig, 'FigS_MKM_levels')

A('\n-- CHECKS --')
cl, ok_all = mc.check_lines(chk)
L += cl
A(f'\n  CONCLUSION: at every level the rotation is slower than water addition (gap R1 - effective barrier '
  f'{min(s["gap_R1_minus_eff"] for s in summ.values()):.2f}-{max(s["gap_R1_minus_eff"] for s in summ.values()):.2f}); '
  f'ee {min(s["ee_dft"] for s in summ.values()):.1f}-{max(s["ee_dft"] for s in summ.values()):.1f} %; '
  f'lowering needed {min(s["lowering"] for s in summ.values()):.2f}-{max(s["lowering"] for s in summ.values()):.2f} kcal/mol.')
mc.write_report(L)
mc.save_summary(dict(all_checks_passed=ok_all, water_mM=W, levels=summ))
print('STEP 7  functionals: ' + ', '.join(f'{k} ee {s["ee_dft"]:.2f} %/low {s["lowering"]:.2f}' for k, s in summ.items())
      + f'  {"PASS" if ok_all else "FAIL"}')
