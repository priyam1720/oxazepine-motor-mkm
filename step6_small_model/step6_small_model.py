"""
STEP 6 -- Can a small model replace the full model?

Question  Does a small model (rotation R1, pre-reaction complex formation and
          irreversible Si-face water addition) give the same ee and the same
          lowering as the full model?
Why here  Step 3 showed that the ee is fixed at the first water addition, so it should.
          This must be shown before the small model is used for the other functionals
          (step 7) and the qRRHO free energies (step 8), which only exist for these species.

What it does
  Runs the full model (as in steps 2 and 4) and the small model with the same M06-2X
  energies (naphthalene model, 5 mM water held constant) and compares the ee at the
  DFT R1, the lowering needed and the whole ee-against-R1 curve.

Run       python step6_small_model.py      (inside this folder)
Output    results/report.txt, results/scan_small_vs_full.csv, results/Fig_step6_small_vs_full.png/.pdf
"""
import mkm_core as mc

SYSTEM = 'naphthalene'
W = mc.COND['water_mM']['main']
TOL_EE, TOL_LOW = 0.1, 0.2          # % and kcal/mol
LO, HI, STEP_R1 = 8.00, 18.88, 0.25
EXP = mc.COND[SYSTEM]['exp_ee_percent']

G, _ = mc.energies(SYSTEM)
row = [r for r in mc.read_csv('small_model_functionals.csv') if r['level'] == 'M06-2X'][0]
v = [float(row[k]) for k in ('R1', 'Int2c1(Si)', 'Int3c1(Si)', 'TS2c1(Si)', 'TS3c1(Si)')]
R1_dft = v[0]
make_s = lambda R1: mc.Model(SYSTEM, mc.small_network(), mc.small_energies(R1, *v[1:]), W)
make_f = lambda R1: mc.Model(SYSTEM, mc.full_network(), mc.with_R1(G, R1), W)
L = mc.start(f'STEP 6 -- small model vs full model (naphthalene, M06-2X, 1 M, water {W} mM constant)')
A = L.append
res = {}
for tag, make in (('small', make_s), ('full', make_f)):
    m0 = make(R1_dft)
    sol = m0.run()
    ch, rg = m0.ch_limit(), m0.regime()
    R1_lim, low = mc.lowering_needed(lambda R1: make(R1).final_ee(), R1_dft, ch)
    res[tag] = dict(m=m0, sol=sol, ee=m0.ee(sol.y[:, -1]), ch=ch, rg=rg, R1_lim=R1_lim, low=low,
                    scan=mc.scan(make, mc.scan_grid(LO, HI, STEP_R1, R1_dft)))
s, f = res['small'], res['full']
spread_d, spread = s['m'].solver_spread()
mc.write_csv('scan_small_vs_full.csv', ['R1_kcal_mol', 'ee_small_percent', 'ee_full_percent'],
             [[f'{a[0]:.2f}', f'{a[1]:.6f}', f'{b[1]:.6f}'] for a, b in zip(s['scan'], f['scan'])])
A('  small model: R1; 2c/3c + CPA + H2O <=> Int2c1(Si)/Int3c1(Si); Int -> product (Si-face TS, irreversible)')
A(f'\n  {"":34s} {"small":>10s} {"full":>10s}')
A(f'  {"ee at DFT R1 (%)":34s} {s["ee"]:10.4f} {f["ee"]:10.4f}')
A(f'  {"Curtin-Hammett limit (%)":34s} {s["ch"]:10.4f} {f["ch"]:10.4f}')
A(f'  {"R1 at the limit":34s} {s["R1_lim"]:10.2f} {f["R1_lim"]:10.2f}')
A(f'  {"lowering needed (kcal/mol)":34s} {s["low"]:10.2f} {f["low"]:10.2f}')
A(f'  {"effective barrier, 2c (kcal/mol)":34s} {s["rg"]["eff_barrier_2"]:10.2f} {f["rg"]["eff_barrier_2"]:10.2f}')
dmax = max(abs(a[1] - b[1]) for a, b in zip(s['scan'], f['scan']))
A(f'  largest ee difference along the whole R1 scan: {dmax:.3f} %')
chk = [(a, b, c) for a, b, c in s['m'].checks(s['sol'])]
chk += [('solver spread, small model (%)', spread, spread < 1e-4),
        (f'ee small - ee full at DFT R1 (%), must be < {TOL_EE}', abs(s['ee'] - f['ee']), abs(s['ee'] - f['ee']) < TOL_EE),
        (f'lowering small - full (kcal/mol), must be < {TOL_LOW}', abs(s['low'] - f['low']), abs(s['low'] - f['low']) < TOL_LOW)]

# ── figure: small model on top of the full model ─────────────────────────────────
plt = mc.plt_setup()
fig, ax = plt.subplots(figsize=(6.3, 3.6))
ax.plot([r[0] for r in f['scan']], [r[1] for r in f['scan']], '-', color=mc.BLUE, lw=3.2, alpha=0.35,
        label='full model (Table S18)')
ax.plot([r[0] for r in s['scan']], [r[1] for r in s['scan']], '--', color=mc.BLUE, lw=1.4,
        label='small model (R$_1$, complexes, $Si$-face additions)')
ax.plot(R1_dft, s['ee'], 'o', ms=7, mfc='white', mec=mc.BLUE, mew=1.6, zorder=5)
ax.axhline(s['ch'], color='0.5', lw=0.8, ls=':')
ax.text(8.2, s['ch'] - 4, f'Curtin–Hammett limit {s["ch"]:.1f}%', fontsize=8, color='0.35')
ax.axhline(EXP, color=mc.GREY, ls='-.', lw=1)
ax.text(8.2, EXP + 1.5, f'experiment {EXP:.0f}%', fontsize=8, color=mc.GREY)
ax.text(0.30, 0.45, f'ee at DFT R$_1$: {s["ee"]:.2f}% (small), {f["ee"]:.2f}% (full)\n'
        f'lowering needed: {s["low"]:.2f} (small), {f["low"]:.2f} (full) kcal mol$^{{-1}}$', transform=ax.transAxes,
        ha='center', fontsize=7.5, color='0.25')
ax.set_xlabel('rotation barrier R$_1$ (kcal mol$^{-1}$)')
ax.set_ylabel('final ee (%)')
ax.set_xlim(8, 19)
ax.set_ylim(-2, 100)
ax.grid(alpha=0.25, lw=0.5)
ax.legend(frameon=False, loc='lower left')
fig.tight_layout()
mc.save_fig(fig, 'Fig_step6_small_vs_full')

A('\n-- CHECKS --')
cl, ok_all = mc.check_lines(chk)
L += cl
A('\n  CONCLUSION: ' + ('the small model gives the same ee and lowering as the full model, so it can be used '
                        'for the other functionals (step 7) and for qRRHO (step 8).' if ok_all else
                        'the small model does NOT reproduce the full model -- steps 7 and 8 are not justified.'))
mc.write_report(L)
mc.save_summary(dict(all_checks_passed=ok_all, level='M06-2X', R1_dft=R1_dft, ee_small=s['ee'], ee_full=f['ee'],
                     ch_limit=s['ch'], lowering_small=s['low'], lowering_full=f['low'], max_scan_difference=dmax))
print(f'STEP 6  small model: ee {s["ee"]:.2f} % (full {f["ee"]:.2f}), lowering {s["low"]:.2f} (full {f["low"]:.2f})  '
      f'{"PASS" if ok_all else "FAIL"}')
