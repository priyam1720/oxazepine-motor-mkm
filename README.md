# Microkinetic model: water addition in an oxazepine-based chemically fuelled molecular motor

Code for the microkinetic modelling (MKM) in
**"Water as a Hidden Lubricant: Entropy-Driven Selectivity and Rotation Control in an
Oxazepine-Based Chemically Fuelled Molecular Motor"** (P. Bajpai, K. Vanka).

The model describes the chiral phosphoric acid (CPA)-catalysed addition of water to the
biaryl oxazepine for two systems:

* **benzene motor** 2a/3a → 1a″/4a″
* **naphthalene model** 2c/3c → 1c″/4c″ (experimental ee 88 %)

It asks whether the DFT free-energy profile can explain the measured ee, and if not, how
much faster the 2 ⇌ 3 rotation has to be.

## Layout: one folder per step

Every step is a **self-contained folder**:

```
stepN_name/
    stepN_name.py     the script of this step
    mkm_core.py       the engine (the same file in every folder)
    data/             the input energies (the same files in every folder)
    run_pbs.sh        job script for PBS clusters
    run_slurm.sh      job script for SLURM clusters
    results/          written by the script: report.txt, tables (.csv), figures (.png and .pdf)
```

A step never reads the results of another step. If it needs an earlier result, for
example the full-model ee to compare with, it calculates that result itself. So each
folder can be copied anywhere and run on its own.

## Requirements

Python ≥ 3.9 with `numpy`, `scipy` and `matplotlib` (`pip install -r requirements.txt`).
Use `python3` where `python` is not available.
Each step needs 1 core, < 1 GB memory and a few seconds (step 5: about 15 s).

## How to run

Inside a step folder:

```
python step4_R1_scan.py
```

The script prints one line with its main result and PASS or FAIL. The full output is
in `results/report.txt`. To run all steps one after the other: `bash run_all.sh`.

On a cluster, do this once on the login node:

```
module load python                 # or: module load anaconda3   (see "module avail python")
python3 -m venv ~/mkm_env
source ~/mkm_env/bin/activate
pip install -r requirements.txt
```

Then, inside a step folder, run `qsub run_pbs.sh` (PBS) or `sbatch run_slurm.sh` (SLURM).
You can also run the script directly on the login node or in an interactive job,
because it takes only seconds. Change the `module load` line in the job script to the
Python module of your cluster.

## The order of the steps, and why

The steps can run in any order. They are numbered in the order of the argument: each
answers one question, and the next question only makes sense after that answer.

| Step | Question | Why it comes here | Figure | Table in the paper |
|---|---|---|---|---|
| 1 `step1_check_inputs` | Are the input energies consistent? | Every later step uses them. | input free-energy profiles | S18 |
| 2 `step2_full_model` | What ee does the DFT profile predict? | Main result. Benzene: rotation much faster than water addition (Curtin–Hammett). Naphthalene: rotation slower, so the ee is far below the limit. | Figure S10 | – |
| 3 `step3_assumption_tests` | Is the low ee real, or a result of how the model was built? | It must be shown not to be an artefact before it is explained. Result: every change moves the ee by < 0.5 % points, so the ee is fixed at the first water addition. | change of ee for each test | S19 |
| 4 `step4_R1_scan` | How much faster must the rotation be? | Step 3 showed that only R₁ against water addition matters, so R₁ is scanned. | Figure 6 (main text) | – |
| 5 `step5_water_amount` | Does the answer depend on how much water is dissolved? | The 5 mM water of steps 2–4 is an estimate. | Figure S11 | S20 |
| 6 `step6_small_model` | Can a small model replace the full one? | Step 3 says it should. This is shown before steps 7 and 8 use the small model. | small model on top of full model | – |
| 7 `step7_functionals` | Does the conclusion depend on the functional? | Uses the small model, validated in step 6. | Figure S12 | S21 |
| 8 `step8_qrrho` | Does it depend on the entropy treatment (soft modes)? | Small model without complexes. The script first shows that leaving them out changes the ee by < 0.1 %. | ee against R₁ for each treatment | S22 |

Every script first checks all input files, and stops if they are not consistent.

## Input data (`data/`)

All energies are the 2-decimal values shown in the free-energy profiles of the paper
(kcal/mol, 298.15 K, 1 M standard state, harmonic unless stated). They are relative to
the separated reactants (substrate + CPA + H₂O). Level: M06-2X/def2-TZVP,
SMD(cyclohexane)//M06-2X/def2-SVP.

| File | Content |
|---|---|
| `conditions.json` | temperature, time, concentrations (from the experimental procedure), dissolved water, k_diff, complex-formation rule |
| `energies_naphthalene_M062X.csv`, `energies_benzene_M062X.csv` | free energy of every species and TS of the full model |
| `small_model_functionals.csv` | R₁, pre-reaction complexes and Si-face TSs at four levels (def2-TZVP single points on the M06-2X geometries, M06-2X/def2-SVP thermal corrections) |
| `qrrho_barriers.csv` | R₁ and Si-face TS energies, harmonic and quasi-harmonic |

The `data/` folder is the same in every step folder. To change an input, change it in
every folder (or copy one `data/` folder over the others).

## Model rules (`mkm_core.py`)

* Barrier: forward = G(TS) − G(reactant side), reverse = G(TS) − G(product side).
* Rate constant: Eyring, k = (k_B T / h) exp(−ΔG‡/RT), at 298.15 K.
* Rate law: mass action. CPA and water take part in the steps in which they bind.
* Pre-reaction complex formation (substrate + CPA + H₂O, no TS): a fast pre-equilibrium
  (Eyring rate with zero barrier in the downhill direction). Step 3 shows that a
  diffusion-limited complex formation instead (10⁹ M⁻² s⁻¹) gives the same result.
* Other steps without a TS (CPA release/binding): association direction = k_diff =
  10⁹ M⁻¹ s⁻¹. The other direction comes from the DFT equilibrium constant.
* The free hemiaminal reaches the products by binding the CPA again (reverse of R4/R5)
  and ring opening (R7/R8). There is no separate ring opening from free hemiaminal + CPA,
  which would count the same path twice.
* Re-face additions (R2b/R3b): the Re-face complexes and hemiaminals were not computed,
  so each Re-face TS is connected to the Si-face complex and hemiaminal of its branch
  (Re-face flux < 0.2 %).
* Ring opening is irreversible. Water is held constant (excess water) unless stated.
* ee = ([1x″] − [4x″]) / ([1x″] + [4x″]) × 100 after 12 h (full conversion).
* Curtin–Hammett limit: Boltzmann sum over the water-addition TSs in the model.
* "Lowering needed": drop in R₁ at which the final ee comes within 0.586 % (relative) of
  its own Curtin–Hammett limit, i.e. 0.5 % points below the M06-2X limit of 85.27 %
  (bisection). A relative tolerance treats methods with smaller limits the same way.
  Step 4 also reports the lowering for other tolerances.
* Rates "at the start" (effective barriers, rotation/addition ratio) use the free CPA
  and free water after the complex pre-equilibrium, from an exact mass balance of CPA,
  substrate and water (it agrees with the ODE solution at 10⁻⁷ s).
* The model holds the dissolved water constant and converts the substrate in < 1 s. If
  water is replenished from the droplets more slowly than it is used, water addition is
  slower; this acts in the same direction as a faster rotation.
* Solver: SciPy LSODA (rtol 10⁻⁸, atol 10⁻²⁰) with an analytic Jacobian, checked against
  LSODA (rtol 10⁻¹⁰) and BDF.
