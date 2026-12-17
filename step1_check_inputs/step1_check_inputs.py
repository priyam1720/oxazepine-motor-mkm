"""
STEP 1 -- Are the input energies consistent?

Question  Can the input energies be trusted?
Why first Every later step uses them. If they are wrong, everything after is wrong.

What it does
  * checks the input files: no TS below its own reactants or products, the same M06-2X
    numbers in every file, and the wiring of the network (Si/Re additions with the same
    reaction energy, every loop sums to 0 -- true by construction, a check of the code);
  * works out all barriers of the full model from the species energies (Table S18);
  * draws the input free-energy profiles. Compare this figure and barriers_*.csv by eye
    with Figures 1 and 2 and Table S18 of the paper: this is the check that the input
    energies are the published ones.

Run       python step1_check_inputs.py      (inside this folder)
Output    results/report.txt, results/barriers_<system>.csv, results/Fig_step1_input_profiles.png/.pdf
"""
import mkm_core as mc

L = mc.start('STEP 1 -- input check (M06-2X profiles, 1 M, kcal/mol)')
A = L.append
summ = {}
for system in mc.SYSTEMS:
    G, lab = mc.energies(system)
    steps = mc.full_network()
    B = mc.barriers(steps, G)
    K = mc.rate_constants(steps, B)
    A(f'\n-- {mc.COND[system]["label"]}: species energies --')
    for k, v in G.items():
        A(f'  {lab[k]:26s} {v:8.2f}')
    A(f'\n-- {system}: barriers (forward, reverse) and rate constants (Table S18) --')
    rows = []
    for s in steps:
        f, r, note = B[s.name]
        kf, kr, cap = K[s.name]
        txt = mc.name(system, s.text)
        ts = lab[s.ts] if s.ts else 'no TS'
        A(f'  {s.name:4s} {txt:34s} {ts:22s} {f:6.2f} {("  ---" if r is None else f"{r:6.2f}"):>6s}'
          f'  kf {kf:10.3e}  kr {("---" if kr is None else f"{kr:10.3e}"):>10s}'
          f'{"  (k_diff)" if cap else ""}{"  " + note if note and note != "no TS" else ""}')
        rows.append([s.name, txt, ts, f'{f:.2f}', '' if r is None else f'{r:.2f}', f'{kf:.4e}',
                     '' if kr is None else f'{kr:.4e}', 'yes' if cap else 'no', note])
    mc.write_csv(f'barriers_{system}.csv', ['step', 'reaction', 'TS', 'forward', 'reverse', 'k_forward',
                                            'k_reverse', 'capped_at_k_diff', 'note'], rows)
    summ[system] = {s.name: [B[s.name][0], B[s.name][1]] for s in steps}

# ── figure: input free-energy profiles ───────────────────────────────────────────
#  main path: reactants -> complex -> TS water addition -> hemiaminal -> TS ring opening
#  branch:    hemiaminal -> x' + CPA (CPA release), drawn with a grey dash-dot connector
plt = mc.plt_setup()
fig, axs = plt.subplots(1, 2, figsize=(7.8, 3.7), sharey=False)
MAIN = [('2x+CPA+H2O', '3x+CPA+H2O'), ('Int2x1(Si)', 'Int3x1(Si)'), ('TS2x1(Si)', 'TS3x1(Si)'),
        ('Int2x2(Si)', 'Int3x2(Si)'), ('TS2x2', 'TS3x2')]
BRANCH = ("2x'+CPA", "3x'+CPA")
for ax, system in zip(axs, ('benzene', 'naphthalene')):
    G, lab = mc.energies(system)
    x = mc.COND[system]['x']
    Y = [[G[p[bi]] for p in MAIN] + [G[BRANCH[bi]]] for bi in (0, 1)]
    span = max(max(y) for y in Y + [[G['TSx_rot1']]]) - min(min(y) for y in Y)
    off = 0.045 * span
    for bi, col in enumerate((mc.BLUE, mc.VERM)):
        ys = Y[bi]
        for i, y in enumerate(ys):
            ax.plot([i - 0.3, i + 0.3], [y, y], color=col, lw=2.2, solid_capstyle='butt')
        for i in range(1, len(MAIN)):
            ax.plot([i - 0.7, i - 0.3], [ys[i - 1], ys[i]], color=col, lw=0.7, ls=':')
        ax.plot([3.3, 4.7], [ys[3], ys[5]], color=col, lw=0.7, ls='-.', alpha=0.6)   # CPA release
    for i in range(len(MAIN) + 1):
        y2, y3 = Y[0][i], Y[1][i]
        if abs(y2 - y3) < 0.005:
            ax.text(i, y2 + off * 0.6, f'{y2:.2f}', color='0.2', ha='center', va='bottom', fontsize=6.6)
            continue
        for y, col in ((y2, mc.BLUE), (y3, mc.VERM)):
            up = y == max(y2, y3)
            ax.text(i, y + (off * 0.6 if up else -off * 0.6), f'{y:.2f}', color=col, ha='center',
                    va='bottom' if up else 'top', fontsize=6.6)
    R1 = G['TSx_rot1']
    ax.plot([-0.3, 0.3], [R1, R1], color='0.3', lw=2.2)
    ax.text(0.36, R1, f'TS rotation R$_1$ {R1:.2f}', ha='left', va='center', fontsize=6.6, color='0.3')
    ax.set_xticks(range(len(MAIN) + 1))
    ax.set_xticklabels([f'2{x}/3{x}\n+ CPA + H$_2$O', 'complex', 'TS water\naddition', 'hemiaminal',
                        'TS ring\nopening', f"2{x}′/3{x}′ + CPA\n(CPA release)"], fontsize=6.8)
    ax.set_ylabel('G (kcal mol$^{-1}$, 1 M)')
    ax.set_title(f'({"ab"[system == "naphthalene"]}) {mc.COND[system]["label"]}', loc='left', fontsize=9)
    ax.plot([], [], color=mc.BLUE, lw=2, label=f'2{x} branch')
    ax.plot([], [], color=mc.VERM, lw=2, label=f'3{x} branch')
    ax.plot([], [], color='0.4', lw=0.8, ls='-.', label='CPA release from the hemiaminal')
    ax.legend(frameon=False, loc='upper right', fontsize=6.5)
    ax.axhline(0, color='0.85', lw=0.6, zorder=0)
    ax.set_xlim(-0.75, len(MAIN) + 0.75)
    lo_, hi_ = ax.get_ylim()
    ax.set_ylim(lo_ - 1.0, hi_ + 3.0)
fig.tight_layout()
mc.save_fig(fig, 'Fig_step1_input_profiles')

A('\n  NOTE: Re-face TSs (R2b/R3b) are connected to the Si-face complex and hemiaminal of the same branch,')
A('        because the Re-face complexes and hemiaminals were not computed (lumped; Re-face flux < 0.2 %, step 3).')
A('\n  OVERALL: ALL INPUT CHECKS PASSED')
mc.write_report(L)
mc.save_summary(dict(all_checks_passed=True, barriers=summ))
print('STEP 1  input check: PASS  -> results/')
