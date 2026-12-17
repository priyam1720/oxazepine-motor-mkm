"""
STEP 5 -- Does the answer of step 4 depend on how much water is dissolved?

Question  Is the "lowering needed" of step 4 robust to the amount of dissolved water?
Why here  Steps 2-4 use 5 mM dissolved water, which is an estimate.

What it does
  Repeats the naphthalene R1 scan of step 4 (full model) for
    3.0 mM held constant (solubility of water in cyclohexane at 25 C),
    5 mM held constant (main text),
    5 mM without pre-reaction complexes,
    138.4 mM, consumed (all added water dissolved; closed system)
  (Table S20 and Figure S11).

Run       python step5_water_amount.py      (inside this folder)
Output    results/report.txt, results/scan_<case>.csv, results/table_S_MKM_water.csv,
          results/FigS_MKM_water.png/.pdf
"""
import mkm_core as mc

SYSTEM = 'naphthalene'
WM = mc.COND['water_mM']
LO, HI, STEP_R1 = 8.00, 18.88, 0.25           # same grid as step 4
EXP = mc.COND[SYSTEM]['exp_ee_percent']
CASES = [  # tag, label, water (mM), water mode, complexes, colour, line style
    ('w3.0', f'{WM["solubility"]} mM, held constant (solubility)', WM['solubility'], 'constant', True, '#9ECAE9', '-'),
    ('w5', f'{WM["main"]:g} mM, held constant (main text)', WM['main'], 'constant', True, '#2171B5', '-'),
    ('w5_nocplx', f'{WM["main"]:g} mM, held constant, no pre-reaction complexes', WM['main'], 'constant', False,
     '#2171B5', (0, (4, 2))),
    ('w138.4', f'{WM["all_added"]} mM, fully dissolved and consumed', WM['all_added'], 'consumed', True, '#08306B', '-'),
]
G, _ = mc.energies(SYSTEM)
R1_dft = G['TSx_rot1'] - G[mc.S2]
L = mc.start('STEP 5 -- amount of dissolved water (naphthalene model, full model, M06-2X, 1 M)')
A = L.append
chk, summ, table, SC = [], {}, [], {}
for tag, lbl, w, mode, cx, _, _ in CASES:
    make = lambda R1: mc.Model(SYSTEM, mc.full_network(complexes=cx), mc.with_R1(G, R1), w, water=mode)
    m0 = make(R1_dft)
    ch, rg = m0.ch_limit(), m0.regime()
    kadd = max(rg['k_add_2'], rg['k_add_3'])
    sc = mc.scan(make, mc.scan_grid(LO, HI, STEP_R1, R1_dft))
    mc.write_csv(f'scan_{tag}.csv', ['R1_kcal_mol', 'lowering_kcal_mol', 'ee_percent', 'conversion_percent', 'rotation_over_addition'],
                 [[f'{R1:.2f}', f'{R1_dft - R1:.2f}', f'{e:.6f}', f'{c:.4f}', f'{float(mc.eyring(R1)) / kadd:.6e}'] for R1, e, c in sc])
    sol = m0.run()
    ee_dft = m0.ee(sol.y[:, -1])
    R1_lim, low = mc.lowering_needed(lambda R1: make(R1).final_ee(), R1_dft, ch)
    A(f'\n-- {lbl} --')
    A(f'  ee at DFT R1 {ee_dft:.4f} %   C-H limit {ch:.4f} %   rotation/addition {rg["ratio"]:.4e}   '
      f'R1 at limit {R1_lim:.2f}   lowering needed {low:.2f}')
    chk += [(f'{tag}: {a}', b, c) for a, b, c in m0.checks(sol)]
    conv = m0.conversion(sol.y[:, -1])
    chk.append((f'{tag}: conversion at DFT R1 (%)', conv, conv > 99.9))
    table.append([lbl, f'{ee_dft:.2f}', f'{rg["ratio"]:.2e}', f'{R1_lim:.2f}', f'{low:.2f}'])
    SC[tag] = sc
    summ[tag] = dict(label=lbl, water_mM=w, mode=mode, complexes=cx, ee_dft=ee_dft, ch_limit=ch,
                     ratio_dft=rg['ratio'], R1_at_limit=R1_lim, lowering=low)
mc.write_csv('table_S_MKM_water.csv', ['dissolved_water', 'ee_at_DFT_R1_percent', 'rotation_over_addition',
                                       'R1_at_limit', 'lowering_needed'], table)

# ── Figure S11 ───────────────────────────────────────────────────────────
plt = mc.plt_setup()
ch = summ['w5']['ch_limit']
fig, ax = plt.subplots(figsize=(6.3, 3.9))
for tag, lbl, _, _, _, c, ls in CASES:
    ax.plot([r[0] for r in SC[tag]], [r[1] for r in SC[tag]], ls=ls, lw=1.8, color=c, label=lbl)
    ax.plot(R1_dft, summ[tag]['ee_dft'], 'o', ms=6, mfc='white', mec=c, mew=1.4, zorder=5)
ax.axvline(R1_dft, color='0.5', lw=0.8, ls='--')
ax.text(R1_dft - 0.13, 55, 'DFT R$_1$', fontsize=8, color='0.35', ha='right')
ax.axhline(ch, color='0.5', lw=0.8, ls=':')
ax.text(8.2, ch - 3.8, f'Curtin–Hammett limit {ch:.1f}%', fontsize=8, color='0.35')
ax.axhline(EXP, color=mc.GREY, ls='-.', lw=1)
ax.text(8.2, EXP + 1.5, f'experiment {EXP:.0f}%', fontsize=8, color=mc.GREY)
ax.set_xlabel('rotation barrier R$_1$ (kcal mol$^{-1}$)')
ax.set_ylabel('final ee (%)')
ax.set_xlim(8, 19)
ax.set_ylim(-2, 100)
ax.grid(alpha=0.25, lw=0.5)
ax.legend(frameon=False, loc='lower left', title='dissolved water', title_fontsize=8)
fig.tight_layout()
mc.save_fig(fig, 'FigS_MKM_water')

A('\n-- CHECKS --')
cl, ok_all = mc.check_lines(chk)
L += cl
lows = [v['lowering'] for v in summ.values()]
A(f'\n  CONCLUSION: the lowering needed is {min(lows):.2f}-{max(lows):.2f} kcal/mol for every amount of water; '
  f'more water makes water addition faster, so the rotation must be lowered more.')
mc.write_report(L)
mc.save_summary(dict(all_checks_passed=ok_all, **summ))
print(f'STEP 5  water amount: lowering {min(lows):.2f}-{max(lows):.2f} kcal/mol  {"PASS" if ok_all else "FAIL"}')
