# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Sensitivity analysis of a cooled CSTR
#
# **CHME 5137, homework after Lecture 15 (October 30, 2026).** In class we ran SALib on
# someone else's model, the electric-car battery. Here you run the whole workflow yourself,
# on a reactor.
#
# *Written for 2026 by Claude Code (Claude Opus 5.5) and checked by Prof. West.*
#
# ---
#
# A **continuous stirred-tank reactor (CSTR)** is a tank with liquid flowing in and out. A
# stirrer keeps the contents well mixed, so the outgoing liquid has the same temperature and
# composition as the liquid in the tank. Water flows through a separate jacket around the tank
# and exchanges heat with it. At **steady state**, the temperature and composition stay constant
# while liquid continues to flow.
#
# The feed contains A, which can turn into B and back again ($\mathrm{A} \rightleftharpoons
# \mathrm{B}$). The forward reaction releases heat, so we call it **exothermic**. The model
# returns the reactor temperature $T$ in kelvin and the **conversion** $X$, the fraction of the
# incoming A consumed. For example, $X=0.70$ means 70% of the A entering the tank is consumed.
#
# - **Kinetics** tells us how fast the reaction proceeds. At low temperatures, little A reacts
#   in the time the liquid spends in the tank (its *residence time*).
# - **Equilibrium** tells us how far the reaction can go at a given temperature. Warming the
#   reactor speeds up the approach to equilibrium, but higher temperatures favor A over B for
#   this exothermic reaction, lowering the equilibrium conversion.
#
# The model is provided. Start with the function's **Arguments** and **Returns** and the input
# table below. The code comments explain how the model calculates conversion at each trial
# temperature and finds where the heat entering and leaving the tank balances. The coolant
# temperature `T_cool` is an input. The reactor temperature $T$ is an output that also depends
# on the heat from the reaction, the feed temperature and the rate of heat transfer through the
# jacket. Assume the reactor contents never boil at the temperatures considered. The jacket
# contains water at atmospheric pressure.
#
# ### How to work
#
# - **Use SALib 1.6.** The first code cell prints the installed version. See the repository
#   README or the top of the Lecture 15 notebook for installation help.
# - **Use the Lecture 15 examples.** The Morris and Sobol sections show how to sample inputs,
#   run the model, and analyze the outputs in SALib.
# - **Use `seed=2026`** wherever SALib takes a seed, so that your numbers can be compared with
#   other people's.
# - **Commit as you go.** After each numbered task, commit the `.ipynb` and its paired `.py`
#   together and push. Before your final commit, use **Restart & Run All** and check the results.
# - **Answer the questions in words**, in the markdown cells marked *Answer*. A sentence or
#   two each.
#
# **AI assistance:** Codex assisted with the analysis code, numerical execution, and draft interpretations; these answers should be reviewed before submission.

# %%
from importlib.metadata import version
import time
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['figure.figsize'] = [5, 3]
print('SALib', version('SALib'))

# %% [markdown]
# ## The model

# %%
R = 8.314  # gas constant, J/mol/K


def cstr_steady_state(log10_A=9.1, Ea=80e3, dH=-60e3, dS=-146.0,
                      tau=600.0, T_feed=310.0, T_cool=365.0,
                      U=500.0, area=6.0, C_feed=3000.0,
                      rho_cp=1.7e6, W_stir=1000.0):
    """
    Steady state of a jacketed CSTR running the reversible, exothermic,
    first-order liquid-phase reaction A <=> B.

    Arguments, all in SI units:
        log10_A  log10 of the forward pre-exponential factor (A in 1/s)
        Ea       forward activation energy, J/mol
        dH       enthalpy of reaction, J/mol (negative: exothermic)
        dS       entropy of reaction, J/mol/K
        tau      residence time V/q, s
        T_feed   feed temperature, K
        T_cool   coolant temperature in the jacket, K (the jacket is well mixed)
        U        overall heat-transfer coefficient, W/m2/K
        area     heat-transfer area of the jacket, m2
        C_feed   concentration of A in the feed, mol/m3 (no B in the feed)
        rho_cp   volumetric heat capacity of the liquid, J/m3/K
        W_stir   power the stirrer puts into the liquid, W

    Returns:
        X        conversion of A, between 0 and 1
        T        reactor temperature, K
    """
    V = 1.0          # reactor volume, m3
    q = V / tau      # volumetric flow rate, m3/s

    # We don't know the reactor temperature yet, so try every temperature
    # from 250 K to 700 K, in steps of 0.1 K, all at once (NumPy arrays).
    T = np.linspace(250.0, 700.0, 4501)

    # Kinetics: the forward rate constant, from Arrhenius.
    k_f = 10**log10_A * np.exp(-Ea / (R * T))
    # Thermodynamics: K = k_f / k_r, and -RT ln K = dG = dH - T dS.
    K = np.exp(dS / R - dH / (R * T))
    k_r = k_f / K

    # Mole balance on A at steady state, in = out + reacted:
    #     q C_feed = q C_A + V (k_f C_A - k_r C_B),
    # with C_A = C_feed (1 - X) and C_B = C_feed X. Solved for X:
    X = k_f * tau / (1 + (k_f + k_r) * tau)

    # Energy balance at steady state, in watts. The reaction and stirrer add heat.
    # The feed and jacket terms remove heat when they are cooler than the reactor.
    # A warmer jacket adds heat (the U * area term is then negative).
    heat_released = -dH * q * C_feed * X + W_stir
    heat_removed = q * rho_cp * (T - T_feed) + U * area * (T - T_cool)
    imbalance = heat_released - heat_removed

    # A steady state is a temperature where the imbalance is zero. There can be
    # more than one (ignition and extinction). Take the lowest: it's the one the
    # reactor settles at when it's started up cold.
    crossings = np.nonzero(np.diff(np.sign(imbalance)))[0]
    i = crossings[0]
    # Interpolate between the grid points either side of that crossing.
    fraction = imbalance[i] / (imbalance[i] - imbalance[i + 1])
    T_ss = T[i] + fraction * (T[i + 1] - T[i])
    X_ss = X[i] + fraction * (X[i + 1] - X[i])
    return X_ss, T_ss


# %% [markdown]
# The **base case** is one reference set of inputs. The ranges describe where you will explore
# the model. Some describe settings or designs you can choose and conditions that can change.
# Others describe how uncertain you are about a property. For Sobol analysis here, the inputs
# vary independently and equal-width intervals within each range are equally likely. For
# `log10_A` this uniform distribution is on the log scale. The rankings depend on these choices.
#
# | Input | Base | Range | Why that range |
# |---|---|---|---|
# | `log10_A` | 9.1 | 8.8 – 9.4 | *task 1(c)* |
# | `Ea` (kJ/mol) | 80 | 78 – 82 | Fitted from rate data, ± 2 kJ/mol |
# | `dH` (kJ/mol) | −60 | −65 – −55 | Heat-of-reaction measurements, ± 5 kJ/mol |
# | `dS` (J/mol/K) | −146 | −153 – −139 | Estimate based on molecular structure |
# | `tau` (s) | 600 | 300 – 1000 | The flow rate the pumps can deliver |
# | `T_feed` (K) | 310 | 290 – 330 | The feed tank is outdoors: winter to summer |
# | `T_cool` (K) | 365 | 320 – 373 | *task 1(c)* |
# | `U` (W/m²/K) | 500 | 300 – 700 | Heat-transfer estimate, ± 40% |
# | `area` (m²) | 6 | 4 – 8 | A design choice: the jacket size |
# | `C_feed` (mol/m³) | 3000 | 2500 – 3500 | The feed specification |
# | `rho_cp` (MJ/m³/K) | 1.7 | 1.6 – 1.8 | The solvent's density × heat capacity |
# | `W_stir` (kW) | 1 | 0.5 – 2 | The stirrer motor |
#
# `base` is a Python dictionary that maps each input name to its reference value. SALib's
# `problem` dictionary lists the input names and their bounds in the same order. In the code,
# use J/mol, J/m³/K and W for the quantities listed in kJ/mol, MJ/m³/K and kW in the table.

# %%
problem = {
    'num_vars': 12,
    'names': ['log10_A', 'Ea', 'dH', 'dS', 'tau', 'T_feed', 'T_cool',
              'U', 'area', 'C_feed', 'rho_cp', 'W_stir'],
    'bounds': [[8.8, 9.4],         # log10_A: see task 1(c)
               [78e3, 82e3],       # Ea, J/mol
               [-65e3, -55e3],     # dH, J/mol
               [-153.0, -139.0],   # dS, J/mol/K
               [300.0, 1000.0],    # tau, s
               [290.0, 330.0],     # T_feed, K
               [320.0, 373.0],     # T_cool, K: see task 1(c)
               [300.0, 700.0],     # U, W/m2/K
               [4.0, 8.0],         # area, m2
               [2500.0, 3500.0],   # C_feed, mol/m3
               [1.6e6, 1.8e6],     # rho_cp, J/m3/K
               [500.0, 2000.0]],   # W_stir, W
}
base = dict(log10_A=9.1, Ea=80e3, dH=-60e3, dS=-146.0, tau=600.0, T_feed=310.0,
            T_cool=365.0, U=500.0, area=6.0, C_feed=3000.0, rho_cp=1.7e6, W_stir=1000.0)

# %% [markdown]
# ## Task 1. The base case, one input at a time
#
# **(a) Worked example.** Run the model with the reference inputs. `**base` passes the values
# by name, as if you had written `log10_A=9.1, Ea=80000, ...` inside the function call. The
# function returns two numbers. The assignment below stores the conversion in `X0` and the
# reactor temperature in `T0`.

# %%
X0, T0 = cstr_steady_state(**base)
print(f'Base case: X = {X0:.3f}, T = {T0:.1f} K')

# %% [markdown]
# **(b)** Vary the coolant temperature from 320 to 400 K in 1 K steps, with everything else
# at its base value. For each temperature, copy `base` and change `T_cool` in the copy.
# For example, `dict(base, T_cool=340)` makes a copy with a coolant temperature of 340 K.
#
# Plot both conversion and reactor temperature against `T_cool`. Mark 373 K, approximately
# the boiling point of water at atmospheric pressure. Label the region above 373 K as **model
# extrapolation**. The equations there still return numbers for liquid coolant, even though water
# would boil. Which coolant temperature at or below 373 K gives the highest conversion? Why does
# the conversion rise and then fall?

# %%
coolant_grid = np.arange(320.0, 401.0, 1.0)
sweep = np.array([cstr_steady_state(**dict(base, T_cool=t)) for t in coolant_grid])
sweep_X, sweep_T = sweep.T
physical = coolant_grid <= 373.0
opt_index = np.flatnonzero(physical)[np.argmax(sweep_X[physical])]
opt_coolant = coolant_grid[opt_index]
print(f'Best admissible coolant: {opt_coolant:.0f} K; X={sweep_X[opt_index]:.6f}; '
      f'reactor T={sweep_T[opt_index]:.3f} K')
fig, axes = plt.subplots(2, 1, figsize=(6, 5), sharex=True)
for ax, values, label in zip(axes, [sweep_X, sweep_T], ['Conversion X', 'Reactor temperature (K)']):
    ax.plot(coolant_grid, values)
    ax.axvline(373, color='black', linestyle='--', label='373 K liquid-water limit')
    ax.axvspan(373, 400, color='tab:orange', alpha=0.15, label='Model extrapolation')
    ax.set_ylabel(label)
    ax.grid(alpha=0.2)
axes[0].scatter(opt_coolant, sweep_X[opt_index], color='tab:red', zorder=3)
axes[0].legend(fontsize=8)
axes[-1].set_xlabel('Coolant temperature (K)')
fig.tight_layout()
plt.show()
task_results = {'base_X': float(X0), 'base_T': float(T0),
                'opt_coolant': float(opt_coolant), 'opt_X': float(sweep_X[opt_index]),
                'opt_T': float(sweep_T[opt_index])}

# %% [markdown]
# **Answer:** The base case gives X = 0.7313 and reactor T = 376.07 K; the best coolant temperature on the admissible 1 K grid is 367 K, giving X = 0.7318. Initially warming accelerates the reaction and improves conversion, but at higher temperature the unfavorable equilibrium shift toward A outweighs the kinetic benefit, so conversion falls.

# %% [markdown]
# **(c)** The available cooling water can be as cold as 320 K. Explain why the upper end of
# the `T_cool` range is a physical limit for this model. For `log10_A`, by what factor do you
# multiply or divide $A$ when `log10_A` moves by 0.3 from its base value? Why is a log scale a
# convenient way to express that uncertainty?

# %% [markdown]
# **Answer:** About 373 K is the atmospheric-pressure boiling limit for the water jacket; above it, the model's single-phase liquid-coolant assumption fails even though the equations still return values. A shift of +0.3 in log10_A multiplies A by 10^0.3 = 1.995 (approximately two), and -0.3 divides it by the same factor, so a log scale conveniently expresses multiplicative uncertainty while keeping A positive.

# %% [markdown]
# ## Task 2. Running the model on a sample, and local sensitivities
#
# **(a)** SALib gives us a two-dimensional array. Each row is a set of inputs for one model run.
# Its columns follow the order in `problem['names']`, which matches the order of the model's
# arguments. In the example below, `*first_row` passes those values to the model in that order.
# The model uses a temperature array internally to solve for one reactor temperature for that
# row. In the vehicle-to-grid example from class, the model could evaluate all rows at once.
#
# Complete `run_model(sample)`. Loop over the rows and collect the results into two NumPy
# arrays, one for conversion and one for reactor temperature. Keep the outputs in the same
# order as the input rows so you can pass them to SALib later. Test with `test_sample[:5]` and
# check that you get five values in each array and that the first pair matches the example.
# Time the first 1000 rows using `time.perf_counter()` before and after the call. Use the elapsed
# time to estimate how long 10 000 and 100 000 runs would take. Report those estimates and
# explain how you got them in your answer.

# %%
from SALib.sample import sobol as sobol_sample

test_sample = sobol_sample.sample(problem, 128, calc_second_order=False, seed=2026)
first_row = test_sample[0]
X_first, T_first = cstr_steady_state(*first_row)
print(f'First row: X = {X_first:.3f}, T = {T_first:.1f} K')


# %%
def run_model(sample):
    """Return one conversion and reactor temperature per row, preserving row order."""
    conversions, temperatures = [], []
    for row in sample:
        conversion, temperature = cstr_steady_state(*row)
        conversions.append(conversion)
        temperatures.append(temperature)
    return np.asarray(conversions), np.asarray(temperatures)

five_X, five_T = run_model(test_sample[:5])
assert five_X.shape == five_T.shape == (5,)
assert np.allclose([five_X[0], five_T[0]], [X_first, T_first])
print('First five conversions:', five_X)
print('First five reactor temperatures (K):', five_T)
start = time.perf_counter()
timed_X, timed_T = run_model(test_sample[:1000])
elapsed = time.perf_counter() - start
print(f'1000 runs: {elapsed:.4f} s')
print(f'Estimated 10,000 runs: {elapsed * 10:.3f} s; 100,000 runs: {elapsed * 100:.3f} s')
task_results.update(timing_seconds=elapsed, first_X=float(X_first), first_T=float(T_first))

# %% [markdown]
# **Answer:** Both test arrays contain five values and their first pair matches the direct model call (X = 0.9032, T = 377.58 K). The first 1000 rows took 0.1755 s, giving approximate estimates of 1.755 s for 10,000 and 17.553 s for 100,000 runs by multiplying the measured time by 10 and 100; this assumes comparable cost per run and excludes sampling and analysis overhead.

# %% [markdown]
# **(b) Local sensitivity.** At the base case, compute the normalised local sensitivity
# $$S_i^\mathrm{local} = \frac{\partial \ln X}{\partial \ln |p_i|}
# \approx \frac{\ln X(p_i(1+\delta)) - \ln X(p_i(1-\delta))}{2\delta}$$
# of the conversion to each input $p_i$. Use $\delta = 0.01$. For each input, make two copies
# of `base`. Multiply that input by 1.01 in one copy and by 0.99 in the other. Run the model with
# each copy and use the two conversions in the formula. For negative inputs such as `dH` and
# `dS`, multiplying by 1.01 makes the value more negative. The sign stays fixed, so the
# derivative is with respect to the log of the input's magnitude.
#
# A sensitivity of +2 means that increasing the magnitude of the input by 1% increases $X$ by
# about 2% near the base case. For `log10_A`, apply the change to the input `log10_A` itself.
# A 1% increase there multiplies $A$ by about 1.23 at the base case.
#
# Print a table sorted by the absolute size of the sensitivities. Which inputs matter most by
# this measure? What does it say about `T_cool`?

# %%
delta = 0.01
local = {}
for name in problem['names']:
    plus, minus = base.copy(), base.copy()
    plus[name] *= 1 + delta
    minus[name] *= 1 - delta
    X_plus, _ = cstr_steady_state(**plus)
    X_minus, _ = cstr_steady_state(**minus)
    local[name] = (np.log(X_plus) - np.log(X_minus)) / (2 * delta)
local_order = sorted(local, key=lambda name: abs(local[name]), reverse=True)
print(f'{"Input":<12} {"Local sensitivity":>18}')
for name in local_order:
    print(f'{name:<12} {local[name]:18.6f}')
task_results['local'] = {name: float(local[name]) for name in local_order}

# %% [markdown]
# **Answer:** The largest absolute local sensitivities are Ea (-3.529), dH (2.934), and log10_A (2.838). T_cool has local sensitivity 0.258, so its conversion response is small near this base case, which lies close to the top of the coolant-temperature conversion curve; this local result does not imply it is unimportant over its whole range.

# %% [markdown]
# ## Task 3. Morris screening
#
# Morris screens inputs by taking one-input-at-a-time steps from different starting points.
# Each route through the input grid is called a *trajectory*. Use 100 trajectories, 4 levels
# and `seed=2026`. Count the rows of your sample to find the number of model runs. Use
# `run_model` and pass the conversions to the Morris analyzer.
#
# Print μ (average signed effect), μ\* (average absolute effect) and σ (spread of the effects)
# for each input. Make the two Morris plots (`horizontal_bar_plot` and `covariance_plot`). See
# the Morris section of Lecture 15 for the plotting calls.
#
# Which inputs rank highest by μ\*, and which are candidates for fixing? Which have σ larger
# than μ\*, and what does that suggest about how their effects vary across the input ranges?

# %%
from SALib.sample import morris as morris_sample
from SALib.analyze import morris as morris_analyze
from SALib.plotting import morris as morris_plot

morris_X = morris_sample.sample(problem, 100, num_levels=4, seed=2026)
morris_Y, morris_T = run_model(morris_X)
Mi = morris_analyze.analyze(problem, morris_X, morris_Y, num_levels=4, seed=2026)
print(f'Morris sample: {len(morris_X)} runs = 100 trajectories x (12 + 1)')
morris_order = np.argsort(Mi['mu_star'])[::-1]
print(f'{"Input":<12} {"mu":>10} {"mu_star":>10} {"sigma":>10}')
for i in morris_order:
    print(f"{problem['names'][i]:<12} {Mi['mu'][i]:10.5f} {Mi['mu_star'][i]:10.5f} {Mi['sigma'][i]:10.5f}")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
morris_plot.horizontal_bar_plot(axes[0], Mi, {})
morris_plot.covariance_plot(axes[1], Mi, {})
fig.tight_layout()
plt.show()
task_results['morris'] = {name: {key: float(Mi[key][i]) for key in ['mu', 'mu_star', 'sigma']}
                          for i, name in enumerate(problem['names'])}
task_results['morris_order'] = [problem['names'][i] for i in morris_order]
task_results['sigma_gt_mu_star'] = [name for i, name in enumerate(problem['names']) if Mi['sigma'][i] > Mi['mu_star'][i]]

# %% [markdown]
# **Answer:** Morris needs 1300 runs and ranks T_cool, T_feed, Ea, log10_A, tau highest by mu-star; the low-ranked inputs C_feed, area, rho_cp, W_stir are initial candidates for fixing, to be checked with total Sobol indices. Sigma exceeds mu-star for log10_A, Ea, dH, dS, tau, T_feed, T_cool, U, area, C_feed, rho_cp, W_stir, indicating effects that vary substantially across the ranges, consistent with nonlinear responses, interactions, or changes in the selected steady-state branch; Morris alone does not separate those causes.

# %% [markdown]
# ## Task 4. Sobol indices
#
# **(a)** Sobol indices describe how much of the variation in conversion is associated with
# each input. $S_1$ measures the contribution of one input alone. $S_T$ adds that contribution
# and every interaction involving the input. $S_2$ measures the contribution of a pair beyond
# the two inputs' individual effects.
#
# Use $N = 1024$ (the base sample size), `calc_second_order=True` for both sampling and
# analysis, and `seed=2026`. Save the sample as `sobol_X` and the two model outputs as
# `sobol_Y` (conversion) and `sobol_T` (reactor temperature) for reuse. How many rows are in
# the sample? Print $S_1$ and $S_T$ for each input, largest $S_T$ first. Report the approximate
# 95% interval as $S_T$ ± `ST_conf`. SALib returns the half-width in `ST_conf`.

# %%
from SALib.analyze import sobol as sobol_analyze

sobol_X = sobol_sample.sample(problem, 1024, calc_second_order=True, seed=2026)
sobol_Y, sobol_T = run_model(sobol_X)
Si = sobol_analyze.analyze(problem, sobol_Y, calc_second_order=True, seed=2026)
sobol_order = np.argsort(Si['ST'])[::-1]
print(f'Sobol sample: {len(sobol_X)} runs = 1024 x (2 x 12 + 2)')
print(f'{"Input":<12} {"S1":>9} {"ST":>9} {"95% half-width":>15} {"Approximate 95% ST interval":>30}')
for i in sobol_order:
    lo, hi = Si['ST'][i] - Si['ST_conf'][i], Si['ST'][i] + Si['ST_conf'][i]
    print(f"{problem['names'][i]:<12} {Si['S1'][i]:9.5f} {Si['ST'][i]:9.5f} "
          f"{Si['ST_conf'][i]:15.5f} [{lo:.5f}, {hi:.5f}]")
task_results['sobol'] = {name: {key: float(Si[key][i]) for key in ['S1', 'ST', 'ST_conf']}
                         for i, name in enumerate(problem['names'])}
task_results['sobol_order'] = [problem['names'][i] for i in sobol_order]

# %% [markdown]
# **(b)** Answer in words:
#
# 1. Rank the inputs by $S_T$. Does it agree with the Morris ranking from task 3? Morris used
#    far fewer runs: was it good enough to tell you which inputs matter?
# 2. Which input has the biggest gap between $S_T$ and $S_1$? What does that gap mean?
# 3. Compare with your local sensitivities from task 2(b). Pick the input where local and
#    global disagree most, and explain why. (Look back at your plot from task 1(b).)
# 4. Find the largest estimated second-order index above the diagonal in `Si['S2']`. Use the
#    corresponding entry in `Si['S2_conf']` as the ± half-width. Does the interval include zero?
#    What physical reason could make those two inputs interact?

# %%
gap_index = np.argmax(Si['ST'] - Si['S1'])
i_upper, j_upper = np.triu_indices(problem['num_vars'], k=1)
max_pair = np.nanargmax(Si['S2'][i_upper, j_upper])
i, j = i_upper[max_pair], j_upper[max_pair]
pair_S2, pair_conf = Si['S2'][i, j], Si['S2_conf'][i, j]
print('Largest ST-S1 gap:', problem['names'][gap_index], Si['ST'][gap_index] - Si['S1'][gap_index])
print(f"Largest S2 pair: {problem['names'][i]} and {problem['names'][j]}: "
      f'{pair_S2:.5f} +/- {pair_conf:.5f}; '
      f'interval [{pair_S2-pair_conf:.5f}, {pair_S2+pair_conf:.5f}]')
task_results['largest_gap'] = problem['names'][gap_index]
task_results['largest_gap_value'] = float(Si['ST'][gap_index] - Si['S1'][gap_index])
task_results['largest_pair'] = [problem['names'][i], problem['names'][j]]
task_results['largest_S2'] = float(pair_S2)
task_results['largest_S2_conf'] = float(pair_conf)

# %% [markdown]
# **Answer:** (1) The 26,624-run Sobol ranking by ST is T_cool, T_feed, Ea, log10_A, tau, dH, C_feed, U, area, dS, rho_cp, W_stir. Morris identifies the same main influential inputs and the weakest inputs with only 1300 runs, although intermediate rankings differ; it is adequate for screening rather than precise variance attribution. (2) T_cool has the largest ST-S1 gap (0.217), representing its participation in interactions rather than its isolated main effect.
#
# (3) T_cool is the clearest local/global disagreement: its normalized local sensitivity is only 0.258 near the broad conversion optimum, but its global total index is 0.465 because the full range spans cold kinetically limited conditions and strong nonlinear changes; local derivatives and variance indices also use different scaling. (4) The largest estimated second-order pair is dH and tau: S2 = 0.027 +/- 0.034, with interval [-0.007, 0.061] that includes zero, so this pair is not clearly resolved from zero at this sampling level. Physically, dH changes equilibrium and reaction heat release, while tau changes kinetic residence time and flow-related heat removal, so the conversion response to enthalpy can depend on residence time.

# %% [markdown]
# ## Task 5. Can we fix the least influential inputs?
#
# Factor fixing means holding some inputs at a constant value to reduce the number you have to
# vary. Choose the inputs with estimated $S_T < 0.03$ using the unrounded values. Fix them at
# their base values, then check how closely the predictions agree.
#
# 1. Take your Sobol sample from task 4, set the fixed columns to their base values, and run
#    the model again on the same rows. (Copy the array first: `reduced = sobol_X.copy()`.)
# 2. Plot the reduced model's conversion against the full model's, one point per row, with
#    the line $y = x$.
# 3. Use the formula below to compute the **agreement score** for the paired predictions.
#    $1 - \sum (X_\mathrm{full} - X_\mathrm{reduced})^2 / \sum (X_\mathrm{full} - \bar X_\mathrm{full})^2$.
#    The score is 1 for exact agreement and 0 if the squared error equals that of predicting
#    the full-model mean for every row. Compare it with $1 - \sum S_T$ of the inputs you fixed.
#    Treat that number as a rough check. For example, a single interaction between two fixed
#    inputs contributes to both of their total indices.
# 4. Find the largest absolute difference between the two predictions for any row. Report both
#    conversions for that row. Given the plot and this difference, when would you trust the
#    reduced model?

# %%
fixed_indices = np.flatnonzero(Si['ST'] < 0.03)
fixed_names = [problem['names'][i] for i in fixed_indices]
reduced = sobol_X.copy()
for i in fixed_indices:
    reduced[:, i] = base[problem['names'][i]]
reduced_Y, reduced_T = run_model(reduced)
agreement = 1 - np.sum((sobol_Y - reduced_Y)**2) / np.sum((sobol_Y - sobol_Y.mean())**2)
rough_score = 1 - np.sum(Si['ST'][fixed_indices])
worst = np.argmax(np.abs(sobol_Y - reduced_Y))
max_difference = abs(sobol_Y[worst] - reduced_Y[worst])
print('Inputs fixed using unrounded ST < 0.03:', fixed_names)
print(f'Agreement score: {agreement:.6f}; 1-sum(ST_fixed): {rough_score:.6f}')
print(f'Worst row {worst}: difference={max_difference:.6f}; '
      f'full X={sobol_Y[worst]:.6f}; reduced X={reduced_Y[worst]:.6f}')
print('Full row inputs:', dict(zip(problem['names'], sobol_X[worst])))
fig, ax = plt.subplots(figsize=(5, 4))
ax.scatter(sobol_Y, reduced_Y, s=3, alpha=0.25, rasterized=True)
ax.plot([0, 1], [0, 1], color='black', linestyle='--', label='Exact agreement')
ax.set(xlabel='Full model conversion', ylabel='Reduced model conversion', xlim=(0, 1), ylim=(0, 1))
ax.legend()
fig.tight_layout()
plt.show()
task_results.update(fixed_names=fixed_names, agreement_score=float(agreement), rough_score=float(rough_score),
                    max_difference=float(max_difference), worst_row=int(worst),
                    worst_full=float(sobol_Y[worst]), worst_reduced=float(reduced_Y[worst]))

# %% [markdown]
# **Answer:** Fixing dS, U, area, rho_cp, W_stir gives an agreement score of 0.9172, compared with the rough check 1-sum(ST_fixed) = 0.9099; they need not coincide because fixing inputs at their base values is not averaging over them, and interaction terms can be counted in more than one total index. The worst row (13395) differs by 0.7934 (79.34 conversion percentage points), with full X = 0.0333 and reduced X = 0.8267, so I would use the reduced model for broad screening within these ranges but verify the full model near ignition/extinction or whenever individual-case conversion accuracy matters.

# %% [markdown]
# ## Task 6. What should you measure better? It depends how you run the reactor
#
# You've designed the reactor and are considering three coolant temperatures. At each setting,
# the six uncertain properties are `log10_A`, `Ea`, `dH`, `dS`, `U` and `rho_cp`. You have money
# for one set of measurements.
#
# **(a)** Make a new `problem` with those six inputs and their original ranges. Generate one
# Sobol sample with $N = 1024$ and `seed=2026`. Set `calc_second_order=False` in both sampling
# and analysis. Run the same sample at 325 K, 350 K and 373 K (the model's near-boiling limit).
# At each temperature, vary the six sampled inputs and keep the remaining inputs at their base
# values. Print a table of total Sobol indices for conversion with one row per input and one
# column per coolant temperature.
#
# Each sample row now holds only six of the model's twelve inputs. For each run start with a
# fresh `inputs = base.copy()`, then set `inputs['T_cool']` to the chosen temperature. Match
# the six names with the six values in the row, update `inputs`, and pass `**inputs` to the model.
# Keep the conversion for Sobol analysis.

# %%
property_names = ['log10_A', 'Ea', 'dH', 'dS', 'U', 'rho_cp']
property_problem = {'num_vars': len(property_names), 'names': property_names,
                    'bounds': [problem['bounds'][problem['names'].index(name)] for name in property_names]}
property_sample = sobol_sample.sample(property_problem, 1024, calc_second_order=False, seed=2026)
property_Si = {}
for coolant in [325.0, 350.0, 373.0]:
    conversions = []
    for row in property_sample:
        inputs = base.copy()
        inputs['T_cool'] = coolant
        inputs.update(zip(property_names, row))
        conversion, _ = cstr_steady_state(**inputs)
        conversions.append(conversion)
    property_Si[coolant] = sobol_analyze.analyze(property_problem, np.asarray(conversions),
                                               calc_second_order=False, seed=2026)
print(f'{len(property_sample)} rows per coolant; {3*len(property_sample)} model runs total')
print(f'{"Property":<12} {"ST at 325 K":>14} {"ST at 350 K":>14} {"ST at 373 K":>14}')
for i, name in enumerate(property_names):
    print(f'{name:<12}' + ''.join(f" {property_Si[t]['ST'][i]:14.5f}" for t in [325.0, 350.0, 373.0]))
colder_index = np.flatnonzero(coolant_grid == opt_coolant - 10)[0]
loss_pp = 100 * (sweep_X[opt_index] - sweep_X[colder_index])
print(f'At coolant {opt_coolant-10:.0f} K: X={sweep_X[colder_index]:.6f}; loss={loss_pp:.4f} percentage points')
task_results['property_sobol'] = {str(int(t)): {name: float(property_Si[t]['ST'][i])
                                 for i, name in enumerate(property_names)} for t in [325.0, 350.0, 373.0]}
task_results['lower_coolant_X'] = float(sweep_X[colder_index])
task_results['loss_pp'] = float(loss_pp)

# %% [markdown]
# **(b)** Which property would you prioritize for measurement with cold coolant? With coolant
# near boiling? Explain the change using kinetics and equilibrium. Which property would you
# give the lowest measurement priority across these three settings?

# %% [markdown]
# **Answer:** At 325 K I would prioritize Ea (ST = 0.640), because the cold reactor is kinetically limited and Arrhenius rate uncertainty strongly affects conversion and ignition. At 373 K I would prioritize dH (ST = 0.602), because faster kinetics bring the reactor closer to equilibrium, making thermodynamic uncertainty more important; rho_cp has the lowest measurement priority across all three settings.

# %% [markdown]
# **(c)** Would you run the reactor at the coolant temperature that gave the highest conversion
# in Task 1? Give two reasons for caution, including a physical effect the model leaves out.
# Use your sweep to estimate how many percentage points of conversion you'd lose by lowering
# the coolant temperature 10 K from that optimum.

# %% [markdown]
# **Answer:** I would not select the nominal 367 K optimum solely from this sweep: uncertain kinetics and heat-transfer inputs can shift the optimum or the selected steady-state branch, and the steady-state model omits transient stability and possible jacket boiling. Lowering the coolant by 10 K to 357 K gives X = 0.7188 instead of 0.7318, a loss of 1.304 conversion percentage points; that modest nominal penalty provides a reason to compare a cooler setting, but does not by itself establish safe operation.

# %% [markdown]
# ---
#
# ### Stretch (optional)
#
# - **Scatter plots.** Plot $X$ against each input for the Sobol sample, as in class. Which
#   inputs show a clear trend? Can you see `T_cool`'s optimum?
# - **Reactor temperature.** Repeat task 4 for the reactor temperature (`sobol_T`) instead of
#   the conversion. Which inputs control the temperature, and how is that different?
# - **Convergence.** Repeat task 4(a) with $N$ = 128, 256 and 512. How much do the $S_T$ values
#   and their intervals change? What $N$ would you have been happy with?
# - **More than one steady state.** The model takes the lowest steady state when there's more than
#   one. For how many rows of your Sobol sample is there more than one? Where in the input space
#   are they? How does that help explain the largest difference you found in task 5?
