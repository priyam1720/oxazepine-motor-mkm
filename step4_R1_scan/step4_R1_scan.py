"""
STEP 4 -- How much faster must the rotation be?

Question  By how much must the rotation barrier R1 drop to reach the Curtin-Hammett limit?
Why here  Step 3 showed that the ee is set by the rotation R1 against the first water
          addition, so R1 is the quantity to scan.

What it does
  Scans R1 in the full model with all other energies fixed, 5 mM water held constant,
  for both systems (Figure 6 of the main text). "Lowering needed" = drop in R1 at which
  the final ee comes within 0.586 % (relative) of its Curtin-Hammett limit (bisection). Also: R1 at
  which the rotation is 10 times faster than the fastest water addition.

Run       python step4_R1_scan.py      (inside this folder)
Output    results/report.txt, results/scan_<system>.csv, results/Figure6_R1_scan.png/.pdf
"""
import mkm_core as mc

W = mc.COND['water_mM']['main']
RANGE = {'naphthalene': (8.00, 18.88), 'benzene': (6.00, 15.00)}
STEP_R1 = 0.25
EXP = mc.COND['naphthalene']['exp_ee_percent']

L = mc.start(f'STEP 4 -- R1 scan, full model (M06-2X, 1 M, water {W} mM held constant)')
A = L.append
chk, summ, SC = [], {}, {}
for system in mc.SYSTEMS:
    G, _ = mc.energies(system)
    R1_dft = G['TSx_rot1'] - G[mc.S2]
    make = lambda R1: mc.Model(system, mc.full_network(), mc.with_R1(G, R1), W)
    m0 = make(R1_dft)
    ch, rg = m0.ch_limit(), m0.regime()
    kadd = max(rg['k_add_2'], rg['k_add_3'])
    grid = mc.scan_grid(*RANGE[system], STEP_R1, R1_dft)
    sc = mc.scan(make, grid)
    rows = [[f'{R1:.2f}', f'{R1_dft - R1:.2f}', f'{e:.6f}', f'{c:.4f}', f'{float(mc.eyring(R1)) / kadd:.6e}'] for R1, e, c in sc]
    mc.write_csv(f'scan_{system}.csv',
                 ['R1_kcal_mol', 'lowering_kcal_mol', 'ee_percent', 'conversion_percent', 'rotation_over_addition'], rows)
    R1_lim, low = mc.lowering_needed(lambda R1: make(R1).final_ee(), R1_dft, ch)
    R1_10 = mc.R1_for_ratio(kadd)
    ee_dft = [e for R1, e, c in sc if abs(R1 - R1_dft) < 1e-6][0]
    A(f'\n-- {mc.COND[system]["label"]} --')
    A(f'  DFT R1 = {R1_dft:.2f}   ee at DFT R1 = {ee_dft:.4f} %   Curtin-Hammett limit = {ch:.4f} %')
    A(f'  rotation / fastest water addition at DFT R1 = {rg["ratio"]:.4e}')
    A(f'  rotation 10x faster than water addition below R1 = {R1_10:.2f}')
    A('  ee is already within 0.586 % of the limit at the DFT R1 -> no lowering needed' if low == 0 else
      f'  ee within 0.586 % (relative) of the limit at R1 = {R1_lim:.2f}  ->  LOWERING NEEDED = {low:.2f} kcal/mol')
    A(f'  {"R1":>6s} {"lowering":>8s} {"ee %":>10s} {"conv %":>8s} {"k_rot/k_add":>12s}')
    for r in rows:
        A(f'  {r[0]:>6s} {r[1]:>8s} {float(r[2]):10.4f} {float(r[3]):8.2f} {float(r[4]):12.4e}')
    conv_min = min(c for _, _, c in sc)
    chk.append((f'{system}: full conversion at every scan point (min %)', conv_min, conv_min > 99.9))
    chk.append((f'{system}: lowering found', low, low == low))
    if system == 'naphthalene':
        # how the lowering depends on the tolerance (relative distance from the limit)
        A('  lowering needed for other tolerances (relative distance from the Curtin-Hammett limit):')
        sens = []
        for tol in (0.001, mc.REL_TOL, 0.01, 0.02, 0.05, 0.5):
            _, lw = mc.lowering_needed(lambda R1: make(R1).final_ee(), R1_dft, ch, rel=tol)
            sens.append([f'{tol * 100:.3g}', f'{(1 - tol) * ch:.2f}', f'{lw:.2f}'])
            A(f'    within {tol * 100:6.3g} %  (ee >= {(1 - tol) * ch:6.2f} %)  ->  lowering {lw:.2f} kcal/mol')
        mc.write_csv('lowering_vs_tolerance_naphthalene.csv', ['tolerance_percent_of_limit', 'ee_target_percent',
                                                                'lowering_kcal_mol'], sens)
        summ['tolerance_sensitivity'] = sens
    SC[system] = sc
    summ[system] = dict(R1_dft=R1_dft, ee_dft=ee_dft, ch_limit=ch, R1_at_limit=R1_lim, lowering=low,
                        R1_rotation_10x_faster=R1_10, ratio_dft=rg['ratio'],
                        ee_min_in_scan=min(e for _, e, _ in sc))

# ── Figure 6 (main text) ──────────────────────────────────────────────────────────
plt = mc.plt_setup()
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
for ax, system, col, title in ((axs[0], 'benzene', mc.GREEN, '(a) Benzene motor (2a ↔ 3a)'),
                               (axs[1], 'naphthalene', mc.BLUE, '(b) Naphthalene model (2c ↔ 3c)')):
    s = summ[system]
    ax.plot([r[0] for r in SC[system]], [r[1] for r in SC[system]], '-o', color=col, lw=1.6, ms=2.6)
    ax.plot(s['R1_dft'], s['ee_dft'], 'o', ms=9, mfc='white', mec=col, mew=1.8, zorder=5)
    ax.axvline(s['R1_dft'], color='0.45', ls='--', lw=0.8)
    ax.axhline(s['ch_limit'], color='0.35', ls=':', lw=1.1)
    if system == 'benzene':
        ax.text(0.97, s['ch_limit'] + 2.5, f'Curtin–Hammett limit {s["ch_limit"]:.1f}%',
                transform=ax.get_yaxis_transform(), fontsize=7.5, color='0.3', ha='right')
        txt_xy = (s['R1_dft'] + 1.2, 50)
    else:
        ax.text(0.03, s['ch_limit'] - 7, f'C–H limit {s["ch_limit"]:.1f}%',
                transform=ax.get_yaxis_transform(), fontsize=7.5, color='0.3')
        txt_xy = (s['R1_dft'] - 8.9, 10)
    ax.annotate(f'DFT R$_1$ = {s["R1_dft"]:.2f}\nee = {s["ee_dft"]:.1f}%', xy=(s['R1_dft'], s['ee_dft']),
                xytext=txt_xy, textcoords='data', fontsize=7.5,
                arrowprops=dict(arrowstyle='-', color='0.3', lw=0.7, shrinkB=5))
    ax.set_title(title, loc='left', fontsize=9)
    ax.set_xlabel('rotation barrier R$_1$ (kcal mol$^{-1}$)')
    ax.set_ylabel('final ee (%)')
    ax.set_ylim(-2, 100)
    ax.grid(alpha=0.25, lw=0.5)
ax, s = axs[1], summ['naphthalene']
ax.axhline(EXP, color=mc.VERM, ls='-.', lw=1.2)
ax.text(0.03, EXP + 2, f'experiment {EXP:.0f}%', transform=ax.get_yaxis_transform(), fontsize=7.5, color=mc.VERM)
ylo, yhi = ax.get_ylim()
ax.axvline(s['R1_at_limit'], color=mc.BLUE, ls=':', lw=1.0, ymax=((1 - mc.REL_TOL) * s['ch_limit'] - ylo) / (yhi - ylo))
ax.annotate('', xy=(s['R1_at_limit'], 45), xytext=(s['R1_dft'], 45), arrowprops=dict(arrowstyle='->', color=mc.BLUE, lw=1.4))
ax.text(s['R1_at_limit'] - 0.2, 45, f'H$_2$O: R$_1$ − {s["lowering"]:.2f}', color=mc.BLUE, fontsize=8, ha='right', va='center')
fig.tight_layout()
mc.save_fig(fig, 'Figure6_R1_scan')

A('\n-- CHECKS --')
cl, ok_all = mc.check_lines(chk)
L += cl
A(f'\n  OVERALL: {"ALL CHECKS PASSED" if ok_all else "CHECK FAILED"}')
mc.write_report(L)
mc.save_summary(dict(all_checks_passed=ok_all, water_mM=W, **summ))
print(f'STEP 4  R1 scan: naphthalene lowering needed {summ["naphthalene"]["lowering"]:.2f} kcal/mol, '
      f'benzene {summ["benzene"]["lowering"]:.2f}  {"PASS" if ok_all else "FAIL"}')
