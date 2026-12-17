"""
mkm_core.py -- engine used by every step.

The same file (and the same data/ folder) is in every step folder, so every step uses
exactly the same rules and runs on its own:

  * input  : free energies G of every species (kcal/mol, 1 M standard state, 298.15 K),
             relative to the separated reactants (substrate + CPA + H2O). These are the
             2-decimal values of the free-energy profiles (data/ folder).
  * barrier: forward = G(TS) - G(reactant side), reverse = G(TS) - G(product side).
             A step without a TS has barrier 0 in its downhill
             direction and |dG| in its uphill direction.
  * rate   : k = (kB*T/h) * exp(-barrier/RT)                         (Eyring)
             - formation of a pre-reaction complex (substrate + CPA + H2O, no TS): fast
               pre-equilibrium, Eyring rate with zero barrier in the downhill direction
               (conditions.json: "complex_formation": "pre-equilibrium"; the setting
               "diffusion" caps it at k_diff instead -- tested in step 3);
             - other steps without a TS (CPA release/binding): the association direction
               is set to k_diff and the other direction is scaled by the same factor
               (equilibrium constant unchanged);
             - step with a TS and two or more molecules on one side: the rate in that
               direction cannot be faster than k_diff (if reversible, both directions are
               scaled by the same factor).
  * rate law: mass action. Water is either held constant or consumed.
  * ee     : ([1x''] - [4x'']) / ([1x''] + [4x'']) * 100 at the end of the run.
  * lowering needed: drop in R1 at which the final ee reaches (1 - 0.00586) of its own
             Curtin-Hammett limit, i.e. within 0.586 % (relative) of the limit -- the same
             relative distance as 0.5 % points from the M06-2X limit of the naphthalene model.

Units: concentrations in M, time in s, k in s^-1, M^-1 s^-1 or M^-2 s^-1.
"""
import csv
import json
import os
import sys
import numpy as np
from scipy.integrate import solve_ivp

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
RESULTS = os.path.join(HERE, 'results')          # results of this step, inside its own folder

with open(os.path.join(DATA, 'conditions.json'), encoding='utf-8') as _f:
    COND = json.load(_f)
KB, HP, RGAS, CAL = 1.380649e-23, 6.62607015e-34, 8.31446261815324, 4184.0
T = COND['T_K']
RT = RGAS * T / CAL                 # kcal/mol
KT_H = KB * T / HP                  # s^-1
K_DIFF = COND['k_diff']
REL_TOL = COND['lowering_relative_tolerance']   # 0.586 %: 0.5 % points of the M06-2X limit (85.27 %)
MM = 1e-3                           # mM -> M
SYSTEMS = ('benzene', 'naphthalene')


# ════════════════════════════════════════════════════════════════════════
#  input
# ════════════════════════════════════════════════════════════════════════
def read_csv(name):
    with open(os.path.join(DATA, name), encoding='utf-8') as f:
        return list(csv.DictReader(f))


def energies(system):
    """G of every species of the full profile (dict key -> kcal/mol) and labels"""
    rows = read_csv(f'energies_{system}_M062X.csv')
    G = {r['key']: float(r['G_kcal_mol']) for r in rows}
    lab = {r['key']: r['species'] for r in rows}
    return G, lab


def eyring(barrier):
    return KT_H * np.exp(-np.asarray(barrier, float) / RT)


def name(system, key):
    """generic species name (2x, Int2x1 ...) -> real name (2c, Int2c1 ...)"""
    return key.replace('x', COND[system]['x'])


# ════════════════════════════════════════════════════════════════════════
#  species and reaction networks
# ════════════════════════════════════════════════════════════════════════
#  composition (substrate, CPA, water) of every concentration variable
SPECIES = {
    '2x': (1, 0, 0), '3x': (1, 0, 0),
    'Int2x1': (1, 1, 1), 'Int3x1': (1, 1, 1),           # pre-reaction complexes
    'Int2x2': (1, 1, 1), 'Int3x2': (1, 1, 1),           # hemiaminals with CPA bound
    "2x'": (1, 0, 1), "3x'": (1, 0, 1),                 # free hemiaminals
    "1x''": (1, 0, 1), "4x''": (1, 0, 1),               # products
    'CPA': (0, 1, 0), 'H2O': (0, 0, 1),
}


class Step:
    def __init__(self, name, reac, prod, side_r, side_p, ts, rev, text=''):
        self.name, self.reac, self.prod = name, reac, prod
        self.side_r, self.side_p, self.ts, self.rev = side_r, side_p, ts, rev
        self.text = text


S2, S3 = '2x+CPA+H2O', '3x+CPA+H2O'


def full_network(include_re=True, complexes=True):
    """full model (Table S18).
    Re-face additions (R2b/R3b): the Re-face complexes and hemiaminals were not computed, so each
    Re-face TS is connected to the Si-face complex and hemiaminal of the same branch (lumped).
    Under the complex pre-equilibrium only the TS energy relative to the separated reactants
    matters, and the Re-face flux is < 0.2 % (step 3).
    The free hemiaminal 2x'/3x' reaches the products by binding the CPA again (reverse of R4/R5)
    and ring opening (R7/R8); a separate bimolecular ring opening from 2x' + CPA would count the
    same path twice, so there is none."""
    st = [Step('R1', {'2x': 1}, {'3x': 1}, S2, S3, 'TSx_rot1', True, text='2x <=> 3x')]
    if complexes:
        st += [Step('Rc2', {'2x': 1, 'CPA': 1, 'H2O': 1}, {'Int2x1': 1}, S2, 'Int2x1(Si)', None, True,
                    text='2x + CPA + H2O <=> Int2x1(Si)'),
               Step('Rc3', {'3x': 1, 'CPA': 1, 'H2O': 1}, {'Int3x1': 1}, S3, 'Int3x1(Si)', None, True,
                    text='3x + CPA + H2O <=> Int3x1(Si)')]
        a2, a3, s2, s3 = {'Int2x1': 1}, {'Int3x1': 1}, 'Int2x1(Si)', 'Int3x1(Si)'
    else:
        a2, a3, s2, s3 = {'2x': 1, 'CPA': 1, 'H2O': 1}, {'3x': 1, 'CPA': 1, 'H2O': 1}, S2, S3
    t2, t3 = (s2, s3) if complexes else (' + '.join(a2), ' + '.join(a3))
    st += [Step('R2', a2, {'Int2x2': 1}, s2, 'Int2x2(Si)', 'TS2x1(Si)', True, text=f'{t2} <=> Int2x2(Si)'),
           Step('R3', a3, {'Int3x2': 1}, s3, 'Int3x2(Si)', 'TS3x1(Si)', True, text=f'{t3} <=> Int3x2(Si)')]
    if include_re:
        st += [Step('R2b', a2, {'Int2x2': 1}, s2, 'Int2x2(Si)', 'TS2x1(Re)', True, text=f'{t2} <=> Int2x2(Si)'),
               Step('R3b', a3, {'Int3x2': 1}, s3, 'Int3x2(Si)', 'TS3x1(Re)', True, text=f'{t3} <=> Int3x2(Si)')]
    st += [Step('R4', {'Int2x2': 1}, {"2x'": 1, 'CPA': 1}, 'Int2x2(Si)', "2x'+CPA", None, True,
                text="Int2x2(Si) <=> 2x' + CPA"),
           Step('R5', {'Int3x2': 1}, {"3x'": 1, 'CPA': 1}, 'Int3x2(Si)', "3x'+CPA", None, True,
                text="Int3x2(Si) <=> 3x' + CPA"),
           Step('R6', {"2x'": 1}, {"3x'": 1}, "2x'+CPA", "3x'+CPA", 'TSx_rot2+CPA', True, text="2x' <=> 3x'"),
           Step('R7', {'Int2x2': 1}, {"1x''": 1, 'CPA': 1}, 'Int2x2(Si)', None, 'TS2x2', False,
                text="Int2x2(Si) -> 1x'' + CPA"),
           Step('R8', {'Int3x2': 1}, {"4x''": 1, 'CPA': 1}, 'Int3x2(Si)', None, 'TS3x2', False,
                text="Int3x2(Si) -> 4x'' + CPA")]
    return st


def small_network(complexes=True):
    """small model: rotation, (complex formation), irreversible Si-face water addition"""
    st = [Step('R1', {'2x': 1}, {'3x': 1}, S2, S3, 'TSx_rot1', True, text='2x <=> 3x')]
    if complexes:
        st += [Step('Rc2', {'2x': 1, 'CPA': 1, 'H2O': 1}, {'Int2x1': 1}, S2, 'Int2x1(Si)', None, True,
                    text='2x + CPA + H2O <=> Int2x1(Si)'),
               Step('Rc3', {'3x': 1, 'CPA': 1, 'H2O': 1}, {'Int3x1': 1}, S3, 'Int3x1(Si)', None, True,
                    text='3x + CPA + H2O <=> Int3x1(Si)'),
               Step('RA2', {'Int2x1': 1}, {"1x''": 1, 'CPA': 1}, 'Int2x1(Si)', None, 'TS2x1(Si)', False,
                    text="Int2x1(Si) -> 1x'' + CPA"),
               Step('RA3', {'Int3x1': 1}, {"4x''": 1, 'CPA': 1}, 'Int3x1(Si)', None, 'TS3x1(Si)', False,
                    text="Int3x1(Si) -> 4x'' + CPA")]
    else:
        st += [Step('RA2', {'2x': 1, 'CPA': 1, 'H2O': 1}, {"1x''": 1, 'CPA': 1}, S2, None, 'TS2x1(Si)', False,
                    text="2x + CPA + H2O -> 1x'' + CPA"),
               Step('RA3', {'3x': 1, 'CPA': 1, 'H2O': 1}, {"4x''": 1, 'CPA': 1}, S3, None, 'TS3x1(Si)', False,
                    text="3x + CPA + H2O -> 4x'' + CPA")]
    return st


def small_energies(R1, int2, int3, ts2, ts3):
    """energies of the small model (relative to the separated reactants)"""
    return {S2: 0.0, S3: 0.0, 'TSx_rot1': R1, 'Int2x1(Si)': int2, 'Int3x1(Si)': int3,
            'TS2x1(Si)': ts2, 'TS3x1(Si)': ts3}


# ════════════════════════════════════════════════════════════════════════
#  barriers and rate constants
# ════════════════════════════════════════════════════════════════════════
def barriers(steps, G):
    """{step: (forward, reverse or None, note)} in kcal/mol"""
    out = {}
    for s in steps:
        note = ''
        if s.ts is None:
            d = G[s.side_p] - G[s.side_r]
            f, r = max(0.0, d), max(0.0, -d)
            note = 'no TS'
        else:
            f = G[s.ts] - G[s.side_r]
            r = (G[s.ts] - G[s.side_p]) if s.rev else None
            if f < -1e-9 or (r is not None and r < -1e-9):
                raise ValueError(f'{s.name}: TS {s.ts} lies below one of its sides '
                                 f'(forward {f:.2f}, reverse {r})')
        out[s.name] = (f + 0.0, None if r is None else r + 0.0, note)   # differences of 2-decimal inputs
    return out


def rate_constants(steps, B, kdiff=K_DIFF, complex_formation=None):
    """{step: (kf, kr or None, capped?)}"""
    cf = complex_formation or COND.get('complex_formation', 'pre-equilibrium')
    out = {}
    for s in steps:
        f, r, _ = B[s.name]
        kf = float(eyring(f))
        kr = float(eyring(r)) if r is not None else None
        capped = False
        if kdiff is not None:
            termol = s.ts is None and max(sum(s.reac.values()), sum(s.prod.values())) >= 3
            if termol and cf == 'pre-equilibrium':
                pass                                          # fast pre-equilibrium (Eyring, no cap)
            elif s.ts is None:                                # no TS: diffusion limit
                nf, nr = sum(s.reac.values()), sum(s.prod.values())
                k_assoc = kf if nf > nr else kr if nr > nf else max(kf, kr)   # association direction
                fac = kdiff / k_assoc
                if fac < 1:
                    kf, kr, capped = kf * fac, kr * fac, True
            else:
                fac = 1.0
                if sum(s.reac.values()) >= 2:
                    fac = min(fac, kdiff / kf)
                if kr is not None and sum(s.prod.values()) >= 2:
                    fac = min(fac, kdiff / kr)
                if fac < 1:
                    kf, capped = kf * fac, True
                    kr = kr * fac if kr is not None else None
        out[s.name] = (kf, kr, capped)
    return out


# ════════════════════════════════════════════════════════════════════════
#  kinetic model
# ════════════════════════════════════════════════════════════════════════
class Model:
    """mass-action model for one network, one set of energies and one set of conditions"""

    def __init__(self, system, steps, G, water_mM, water='constant', kdiff=K_DIFF, scale=None,
                 complex_formation=None):
        self.system, self.steps, self.G = system, steps, dict(G)
        self.c = COND[system]
        self.water_mM, self.water = water_mM, water
        self.B = barriers(steps, self.G)
        self.K = rate_constants(steps, self.B, kdiff, complex_formation)
        scale = scale or {}
        used = set()
        for s in steps:
            used |= set(s.reac) | set(s.prod)
        self.sp = [k for k in SPECIES if k in used]
        ix = {k: i for i, k in enumerate(self.sp)}
        self.ix = ix
        dirs = []
        for s in steps:
            kf, kr, _ = self.K[s.name]
            fac = scale.get(s.name, 1.0)
            dirs.append((s.reac, s.prod, kf * fac))
            if kr is not None:
                dirs.append((s.prod, s.reac, kr * fac))
        n, m = len(self.sp), len(dirs)
        self.N = np.zeros((n, m))
        self.E = np.zeros((m, n))
        self.k = np.array([d[2] for d in dirs])
        for j, (re_, pr, _) in enumerate(dirs):
            for k_, v in re_.items():
                self.N[ix[k_], j] -= v
                self.E[j, ix[k_]] += v
            for k_, v in pr.items():
                self.N[ix[k_], j] += v
        self.iw = ix.get('H2O')

    # -- equations
    def rhs(self, t, y):
        v = self.k * np.prod(y[None, :] ** self.E, axis=1)
        dy = self.N @ v
        if self.water == 'constant' and self.iw is not None:
            dy[self.iw] = 0.0
        return dy

    def jac(self, t, y):
        n = len(y)
        D = np.zeros((len(self.k), n))
        for j in range(len(self.k)):
            idx = np.nonzero(self.E[j])[0]
            for a in idx:
                d = self.k[j] * self.E[j, a] * y[a] ** (self.E[j, a] - 1)
                for b in idx:
                    if b != a:
                        d *= y[b] ** self.E[j, b]
                D[j, a] = d
        J = self.N @ D
        if self.water == 'constant' and self.iw is not None:
            J[self.iw, :] = 0.0
        return J

    def y0(self):
        y = np.zeros(len(self.sp))
        y[self.ix['2x']] = self.c['sub2_mM'] * MM
        y[self.ix['3x']] = self.c['sub3_mM'] * MM
        y[self.ix['CPA']] = self.c['CPA_mM'] * MM
        y[self.ix['H2O']] = self.water_mM * MM
        return y

    def run(self, method='LSODA', rtol=1e-8, atol=1e-20, npts=40):
        tend = COND['time_h'] * 3600.0
        te = np.concatenate([[0.0], np.geomspace(1e-9, tend, npts - 1)])
        sol = solve_ivp(self.rhs, (0.0, tend), self.y0(), method=method, jac=self.jac,
                        t_eval=te, rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(f'{self.system}: integration failed ({sol.message})')
        return sol

    # -- results
    def ee(self, y):
        a, b = y[self.ix["1x''"]], y[self.ix["4x''"]]
        return (a - b) / (a + b) * 100.0 if a + b > 0 else float('nan')

    def conversion(self, y):
        s0 = (self.c['sub2_mM'] + self.c['sub3_mM']) * MM
        return (y[self.ix["1x''"]] + y[self.ix["4x''"]]) / s0 * 100.0

    def final_ee(self, **kw):
        sol = self.run(**kw)
        return self.ee(sol.y[:, -1])

    def ch_limit(self):
        """Curtin-Hammett limit: Boltzmann sum over the water-addition TSs in the network"""
        w = {2: 0.0, 3: 0.0}
        for s in self.steps:
            if s.ts and s.ts.startswith(('TS2x1', 'TS3x1')):
                w[int(s.ts[2])] += np.exp(-self.G[s.ts] / RT)
        return (w[2] - w[3]) / (w[2] + w[3]) * 100.0

    def regime(self):
        """rates at the start: rotation and pseudo-first-order water addition of free 2x/3x
        (free CPA and free water after the complex pre-equilibrium)"""
        cpa, wat = (v * MM for v in self.start_free())
        eff = RT * np.log(1.0 / (cpa * wat))
        b2 = self.G['TS2x1(Si)'] - self.G[S2] + eff
        b3 = self.G['TS3x1(Si)'] - self.G[S3] + eff
        k2, k3 = float(eyring(b2)), float(eyring(b3))
        krot = self.K['R1'][0]
        return dict(eff_barrier_2=round(b2, 2), eff_barrier_3=round(b3, 2), k_add_2=k2, k_add_3=k3,
                    k_rot=krot, ratio=krot / max(k2, k3), free_CPA_mM=cpa / MM, free_water_mM=wat / MM)

    def free_cpa(self):
        """free CPA (mM) after the fast complex pre-equilibrium at the start of the reaction"""
        return self.start_free()[0]

    def start_free(self):
        """free CPA and free water (mM) after the fast complex pre-equilibrium at the start.
        Exact mass balance for CPA, substrate and water, solved by iteration. Water held
        constant stays at its set value; consumed water also loses what is bound in the complexes."""
        cpa0, w0 = self.c['CPA_mM'] * MM, self.water_mM * MM
        if 'Int2x1' not in self.ix:
            return cpa0 / MM, w0 / MM
        K2 = np.exp(-(self.G['Int2x1(Si)'] - self.G[S2]) / RT)          # M^-2
        K3 = np.exp(-(self.G['Int3x1(Si)'] - self.G[S3]) / RT)
        s2, s3 = self.c['sub2_mM'] * MM, self.c['sub3_mM'] * MM
        x2 = x3 = 0.0
        for _ in range(500):
            c = cpa0 - x2 - x3
            w = w0 - x2 - x3 if self.water == 'consumed' else w0
            # x2 = K2 (s2 - x2) c w  ->  x2 = s2 K2 c w / (1 + K2 c w); the same for x3
            n2, n3 = (s2 * K2 * c * w) / (1.0 + K2 * c * w), (s3 * K3 * c * w) / (1.0 + K3 * c * w)
            if abs(n2 - x2) + abs(n3 - x3) < 1e-15:
                x2, x3 = n2, n3
                break
            x2, x3 = 0.5 * (x2 + n2), 0.5 * (x3 + n3)
        w = w0 - x2 - x3 if self.water == 'consumed' else w0
        return (cpa0 - x2 - x3) / MM, w / MM

    def checks(self, sol):
        """conservation of substrate, CPA (and water if consumed); water constant; no negatives"""
        out = []
        Y = sol.y
        y0 = Y[:, 0]
        comps = (('substrate', 0), ('CPA', 1)) + ((('water', 2),) if self.water == 'consumed' else ())
        for lbl, ci in comps:
            v = np.array([SPECIES[s][ci] for s in self.sp])
            tot = v @ Y
            ref = v @ y0
            e = float(np.max(np.abs(tot - ref)) / ref)
            out.append((f'{lbl} conserved (max rel. error)', e, e < 1e-6))
        if self.water == 'constant':
            w = Y[self.iw]
            e = float(np.max(np.abs(w - w[0])) / w[0])
            out.append(('dissolved water held constant (max rel. error)', e, e < 1e-9))
        mn = float(Y.min())
        out.append(('most negative concentration (M)', mn, mn > -1e-12))
        return out

    def solver_spread(self):
        """final ee with three solver settings; returns (dict, spread)"""
        res = {}
        for meth, r_, a_ in (('LSODA', 1e-8, 1e-20), ('LSODA', 1e-10, 1e-22), ('BDF', 1e-8, 1e-20)):
            res[f'{meth} rtol={r_:.0e}'] = self.final_ee(method=meth, rtol=r_, atol=a_, npts=10)
        v = list(res.values())
        return res, max(v) - min(v)


def with_R1(G, R1):
    """same energies, rotation TS moved so that the 2x -> 3x barrier equals R1"""
    G2 = dict(G)
    G2['TSx_rot1'] = G[S2] + R1
    return G2


def reached(ee, ch, rel=None):
    """ee within the relative tolerance of the Curtin-Hammett limit (either sign)"""
    rel = REL_TOL if rel is None else rel
    return np.sign(ch) * ee >= (1.0 - rel) * abs(ch)


def lowering_needed(make, R1_dft, ch, R1_low=5.0, iters=22, rel=None):
    """make(R1) -> final ee. Highest R1 at which ee is within REL_TOL (relative) of ch (bisection).
    Returns (R1 at the limit, lowering = R1_dft - that R1)."""
    if reached(make(R1_dft), ch, rel):
        return R1_dft, 0.0
    if not reached(make(R1_low), ch, rel):
        return float('nan'), float('nan')
    lo, hi = R1_low, R1_dft
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if reached(make(mid), ch, rel):
            lo = mid
        else:
            hi = mid
    return lo, R1_dft - lo


def R1_for_ratio(k_add_max, ratio=10.0):
    """R1 at which rotation is `ratio` times faster than the fastest water addition"""
    return RT * np.log(KT_H / (ratio * k_add_max))


def scan_grid(R1_low, R1_high, step, R1_dft):
    """R1 values R1_dft + k*step (k integer) between R1_low and R1_high; the DFT value is always a point"""
    k_lo = int(np.ceil((R1_low - R1_dft) / step - 1e-9))
    k_hi = int(np.floor((R1_high - R1_dft) / step + 1e-9))
    return [round(R1_dft + k * step, 4) for k in range(k_lo, k_hi + 1)]


# ════════════════════════════════════════════════════════════════════════
#  input checks (every step runs them first)
# ════════════════════════════════════════════════════════════════════════
def input_checks():
    """internal consistency of the input files and of the network; returns (label, value, ok).
    Whether the energies are the values of the paper must be checked by eye against step 1's
    figure and barrier table."""
    chk = []
    for system in SYSTEMS:
        G, _ = energies(system)
        try:
            B = barriers(full_network(), G)
        except ValueError as e:
            chk.append((f'{system}: no TS below its sides', str(e)[:40], False))
            continue
        chk.append((f'{system}: no TS below its sides', 'none', True))
        # the next two checks test the wiring of the network in the code (they are true by
        # construction when every barrier is a difference of energies); they do NOT compare
        # the input energies with the paper -- see Fig_step1_input_profiles and barriers_*.csv
        for a_, b_ in (('R2', 'R2b'), ('R3', 'R3b')):
            e = abs((B[a_][0] - B[a_][1]) - (B[b_][0] - B[b_][1]))
            chk.append((f'{system}: {a_}/{b_} same reaction energy (network wiring)', e, e < 0.005))
        d = lambda n: B[n][0] - B[n][1]
        loop = d('R1') + d('Rc3') + d('R3') + d('R5') - d('R6') - d('R4') - d('R2') - d('Rc2')
        chk.append((f'{system}: loop through both branches = 0 (network wiring)', abs(loop), abs(loop) < 0.005))
    Gn, _ = energies('naphthalene')
    row = [r for r in read_csv('small_model_functionals.csv') if r['level'] == 'M06-2X'][0]
    same = (abs(float(row['R1']) - (Gn['TSx_rot1'] - Gn[S2])) < 1e-9 and
            all(abs(float(row[k.replace('x', 'c')]) - Gn[k]) < 1e-9
                for k in ('Int2x1(Si)', 'Int3x1(Si)', 'TS2x1(Si)', 'TS3x1(Si)')))
    chk.append(('functional file: M06-2X row = naphthalene profile', 'same' if same else 'differs', same))
    for system in SYSTEMS:
        G, _ = energies(system)
        q = [r for r in read_csv('qrrho_barriers.csv') if r['system'] == system and r['treatment'] == 'harmonic'][0]
        same = (abs(float(q['R1']) - G['TSx_rot1']) < 1e-9 and abs(float(q['TS_major']) - G['TS2x1(Si)']) < 1e-9
                and abs(float(q['TS_minor']) - G['TS3x1(Si)']) < 1e-9)
        chk.append((f'qRRHO file: harmonic {system} row = profile', 'same' if same else 'differs', same))
    return chk


def start(step_title):
    """header lines + input checks; stops the script if an input check fails"""
    L = ['=' * 100, f'  {step_title}', '=' * 100, '', '-- input checks --']
    cl, ok = check_lines(input_checks())
    L += cl
    if not ok:
        write_report(L + ['', '  STOP: input files are not consistent.'])
        sys.exit('STOP: input check failed -- see results/report.txt')
    return L


# ════════════════════════════════════════════════════════════════════════
#  output (results/ inside the step folder)
# ════════════════════════════════════════════════════════════════════════
def out(fname):
    os.makedirs(RESULTS, exist_ok=True)
    return os.path.join(RESULTS, fname)


def save_summary(data):
    with open(out('summary.json'), 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=float)


def write_report(lines):
    with open(out('report.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def write_csv(fname, header, rows):
    with open(out(fname), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def check_lines(checks):
    """format a list of (label, value, ok) and return (lines, all_ok)"""
    L, ok_all = [], True
    for lbl, v, ok in checks:
        ok_all &= bool(ok)
        val = f'{v:12.3e}' if isinstance(v, float) else f'{v!s:>12s}'
        L.append(f'  [{"PASS" if ok else "FAIL"}] {lbl:62s} {val}')
    return L, ok_all


# ════════════════════════════════════════════════════════════════════════
#  figures
# ════════════════════════════════════════════════════════════════════════
BLUE, ORANGE, GREEN, VERM, GREY = '#0072B2', '#E69F00', '#009E73', '#D55E00', '#555555'


def plt_setup():
    import logging
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
    plt.rcParams.update({'font.family': 'sans-serif',
                         'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
                         'font.size': 9, 'axes.linewidth': 0.8, 'axes.spines.top': False,
                         'axes.spines.right': False, 'legend.fontsize': 8})
    return plt


def save_fig(fig, name):
    for ext in ('png', 'pdf'):
        fig.savefig(out(f'{name}.{ext}'), dpi=300, facecolor='white', bbox_inches='tight')
    import matplotlib.pyplot as plt
    plt.close(fig)


def scan(make, grid):
    """final ee and conversion for every R1 of the grid; make(R1) -> Model"""
    rows = []
    for R1 in grid:
        m = make(R1)
        y = m.run().y[:, -1]
        rows.append((R1, m.ee(y), m.conversion(y)))
    return rows
