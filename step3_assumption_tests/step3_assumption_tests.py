"""
STEP 3 -- Is the low ee real, or a result of how the model was built?

Question  Does the result of step 2 depend on the modelling choices?
Why here  Before explaining the low ee of the naphthalene model (steps 4-8) we must
          show it is not an artefact of the model.

What it does
  Runs the full model at the DFT barriers (as in step 2) and again with one assumption
  changed at a time (Table S19):
    Re-face TSs removed; pre-reaction complexes removed; complex formation
    diffusion-limited instead of a pre-equilibrium; k_diff 1e8 and 1e10 instead of 1e9;
    ring opening from the hemiaminal (R7/R8) 100 times slower.
  If every change moves the ee by less than 0.5 % points (small next to the 80-point gap
  between the naphthalene ee and its limit), the ee is fixed at the first water addition. Then only R1 against water addition matters (step 4) and a small model
  with only these steps is enough (steps 6-8).

Run       python step3_assumption_tests.py      (inside this folder)
Output    results/report.txt, results/table_S_MKM2.csv, results/Fig_step3_assumption_tests.png/.pdf
"""
import mkm_core as mc

W = mc.COND['water_mM']['main']
TESTS = [
    ('Re-face TSs removed (Si-face TSs only)', dict(net=dict(include_re=False))),
    ('Pre-reaction complexes removed', dict(net=dict(complexes=False))),
    ('Complex formation diffusion-limited (1e9 M-2 s-1), not pre-equilibrium', dict(cf='diffusion')),
    ('k_diff = 1e8 instead of 1e9', dict(kdiff=1e8)),
    ('k_diff = 1e10 instead of 1e9', dict(kdiff=1e10)),
    ('Ring opening from the hemiaminal (R7, R8) 100 times slower', dict(scale={'R7': 1e-2, 'R8': 1e-2})),
]
LIMIT = 0.5       # % points -- largest change accepted as "no effect" (small next to the 80-point gap
                  #   between the naphthalene ee and its Curtin-Hammett limit)

L = mc.start(f'STEP 3 -- assumption tests (full model, M06-2X, 1 M, water {W} mM held constant)')
A = L.append
chk, summ, base, res = [], {}, {}, {s: {} for s in mc.SYSTEMS}
for system in mc.SYSTEMS:
    G, _ = mc.energies(system)
    m = mc.Model(system, mc.full_network(), G, W)
    base[system] = (m.final_ee(), m.ch_limit())
    for lbl, opt in TESTS:
        mt = mc.Model(system, mc.full_network(**opt.get('net', {})), G, W, kdiff=opt.get('kdiff', mc.K_DIFF),
                      scale=opt.get('scale'), complex_formation=opt.get('cf'))
        res[system][lbl] = mt.final_ee()
rows = [['Full model (Si- and Re-face TSs, pre-reaction complexes)',
         f'{base["benzene"][0]:.3f}', f'{base["naphthalene"][0]:.3f}']]
rows += [[lbl, f'{res["benzene"][lbl]:.3f}', f'{res["naphthalene"][lbl]:.3f}'] for lbl, _ in TESTS]
rows.append(['Curtin–Hammett limit', f'{base["benzene"][1]:.3f}', f'{base["naphthalene"][1]:.3f}'])
mc.write_csv('table_S_MKM2.csv', ['model', 'benzene_ee_percent', 'naphthalene_ee_percent'], rows)
for system in mc.SYSTEMS:
    e0 = base[system][0]
    A(f'\n-- {mc.COND[system]["label"]}: full model ee {e0:.4f} % --')
    for lbl, v in res[system].items():
        A(f'  {lbl:70s} ee {v:9.4f} %   change {v - e0:+.4f}')
        chk.append((f'{system}: {lbl[:46]} (change, %)', abs(v - e0), abs(v - e0) < LIMIT))
    summ[system] = dict(full=e0, ch_limit=base[system][1], tests=res[system],
                        max_change=max(abs(v - e0) for v in res[system].values()))

# ── figure: change of the ee for every test ──────────────────────────────────────
plt = mc.plt_setup()
fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.8), sharey=True)
labels = [lbl for lbl, _ in TESTS]
short = ['Re-face TSs removed', 'complexes removed', 'complex formation diffusion-limited', 'k$_{diff}$ = 10$^8$',
         'k$_{diff}$ = 10$^{10}$', 'R$_7$/R$_8$ 100× slower']
for ax, system, col in zip(axs, ('benzene', 'naphthalene'), (mc.GREEN, mc.BLUE)):
    e0 = base[system][0]
    d = [res[system][l] - e0 for l in labels]
    ax.barh(range(len(d)), d, color=col, height=0.6)
    ax.axvspan(-LIMIT, LIMIT, color='0.92', zorder=0)
    ax.axvline(0, color='0.3', lw=0.8)
    ax.set_xlim(-0.6, 0.6)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(short, fontsize=7.5)
    ax.set_xlabel('change of the final ee (% points)')
    ax.set_title(f'({"ab"[system == "naphthalene"]}) {mc.COND[system]["label"]}: ee {e0:.2f}%', loc='left', fontsize=9)
    for i, v in enumerate(d):
        v = 0.0 if abs(v) < 5e-4 else v
        ax.text(v + (0.008 if v >= 0 else -0.008), i, f'{v:+.3f}' if v else '0.000', va='center',
                ha='left' if v >= 0 else 'right', fontsize=6.8)
axs[0].invert_yaxis()          # shared y axis: invert once, so the first test is at the top
fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=2.5)
fig.text(0.5, 0.01, f'grey band: change within ±{LIMIT} % points (no effect)', ha='center', fontsize=7, color='0.35')
mc.save_fig(fig, 'Fig_step3_assumption_tests')

A(f'\n-- CHECKS (a change below {LIMIT} % counts as no effect) --')
cl, ok_all = mc.check_lines(chk)
L += cl
A('\n  CONCLUSION: ' + ('every change moves the ee by less than %.1f %%: the ee is fixed at the first water '
                        'addition. Only R1 against water addition matters (step 4), and a small model with '
                        'only these steps is enough (steps 6-8).' % LIMIT if ok_all else
                        'some assumption changes the ee -- the later steps are not justified.'))
mc.write_report(L)
mc.save_summary(dict(all_checks_passed=ok_all, limit_percent=LIMIT, **summ))
print(f'STEP 3  assumption tests: largest change benzene {summ["benzene"]["max_change"]:.3f} %, '
      f'naphthalene {summ["naphthalene"]["max_change"]:.3f} %  {"PASS" if ok_all else "FAIL"}')
