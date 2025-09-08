# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pymc as pm
import arviz as az
import corner
import pytensor.tensor as at
import gc

from signal_mhc_calc import v_cell_T, Cp_h2o_V, HH_PSV, k_in_buff
from dsc_fit_help_funcs import dh_matrices, polynomial_to_matrix, matrix_vw

# --------------------------------------------------
# Plot and numeric settings
# --------------------------------------------------
plt.rcParams.update({
    'font.family': 'Arial',
    'axes.labelsize': 8,
    'figure.figsize': (7, 5),
    'figure.dpi': 300,
})

T0 = 273.15  # reference temperature in K
R = 1.987e-3  # gas constant [kcal/(mol K)]
UNIT = 0.239  
DPI = 600

# VW matrix size
v_pow_max, w_pow_max = 23, 31

# Partition function polynomials (precomputed files)
prip = "_new"
polys = {}
for n in (7, 17, 22, 27, 32):
    fname = f"./q_stat_total/q_{n}{prip}.txt"

    with open(fname) as f:
        polys[n] = f.readlines()[0]


# ------------------------------------------------------------------
# cp_calc: heat capacity model
# ------------------------------------------------------------------
def cp_calc(dg_mc, dh_mc, dcp_mc, v_mc, t_mc, ns_mc, params_poly_mc, coef_matrix_polys_total_mc, m_h1_mc):

    t_k = t_mc + 273.15

    # basic W from thermodynamics expression (kept symbolic using pytensor)
    dcp_t_w = dcp_mc + 0 * (t_k - T0)
    H_t_w = dh_mc

    w_mc = at.exp((-1 / R) * (dg_mc / T0 + H_t_w * (1 / t_k - 1 / T0) + dcp_t_w * (1 - (T0 / t_k) - at.log(t_k / T0))))

    VW = matrix_vw(v_mc, w_mc, v_pow_max, w_pow_max)

    # Repeat VW for number of peptides
    vws = at.as_tensor_variable([VW for _ in range(len(ns_mc))])

    matrices_polys_tot = coef_matrix_polys_total_mc[:, None, :] * vws
    sum_matrix_t = at.sum(matrices_polys_tot, axis=2)
    pi_t = matrices_polys_tot / sum_matrix_t[:, :, None]

    # Temperature-dependent enthalpy SIGNAL (dH, dCp)
    dcp_t = m_h1_mc[None, :] * (dcp_mc + 0 * (t_k - T0))[:, None]
    H_t = m_h1_mc[None, :] * (dh_mc + dcp_mc * (t_k - T0))[:, None]
    H_t = H_t + dcp_t

    A, B, C, E, F = params_poly_mc

    baseline = (at.as_tensor_variable(ns_mc) // 5)[:, None] * (A + B * (t_k - 273.15) + C * ((t_k - 273.15) ** 2)) + (E + F * (t_k - 273.15))

    fluct_term = 4184 * (at.sum(dcp_t[None, :, :] * pi_t, axis=2) + (at.sum((H_t * H_t)[None, :, :] * pi_t, axis=2) - (at.sum((H_t[None, :, :] * pi_t), axis=2)) ** 2) / (R * t_k ** 2))

    return baseline + fluct_term  # [J/mol K]

# ----------------------
# Load experimental data
# ----------------------
#
# concentration in mg/ml, molar mass and sequence
pep = {
    "jun22_7": 4.49, "Mr_AK7": 691.8, "seq_AK7": 'AAKAAGY',
    "jun22_17": 2.85, "Mr_AK17": 1516.7, "seq_AK17": 'AAKAAAAKAAAAKAAGY',
    "jun22_22": 1.35, "Mr_AK22": 1929.2, "seq_AK22": 'AAKAAAAKAAAAKAAAAKAAGY',
    "jun22_27": 2.72, "Mr_AK27": 2341.7, "seq_AK27": 'AAKAAAAKAAAAKAAAAKAAAAKAAGY',
    "jun22_32": 3.38, "Mr_AK32": 2754.0, "seq_AK32": 'AAKAAAAKAAAAKAAAAKAAAAKAAAAKAAGY',
}

Ns_all = [7, 17, 22, 27, 32]

smer = "up"
kalib = 1
dataset = "jun22"
D = pd.read_csv(f"./podatki/{smer}_{dataset}.txt", sep='\t').dropna()

clen1 = []
clen2 = []

# GET THE DATA
for n in Ns_all:
    o = -1 if smer == "down" else 1
    temp = D[f't_{n}']

    X, cp_app_buff = k_in_buff(temp, kalib)

    psv = HH_PSV(temp, pep[f"seq_AK{n}"])

    cp_app = o * D[f'cor_dP_{n}'] / (D[f'rate_{n}'] / 60)

    Cp_prot_clen1 = (Cp_h2o_V(temp) + X * (10 ** (-6) * cp_app_buff) / v_cell_T(temp)) * psv
    clen1.append(np.array(Cp_prot_clen1))

    Cp_prot_clen2 = 10 ** (-6) * (X * cp_app) * pep[f"Mr_AK{n}"]
    clen2.append(np.array(Cp_prot_clen2))

clen1 = np.array(clen1)
clen2 = np.array(clen2)
temps_dsc = np.array(temp)

print('\n ####################################\n\n      BAYESIAN INFERENCE - MCMC\n\n ####################################\n')

# ------------------------------------------------------------------
# Prepare tensors and matrices for the model
# ------------------------------------------------------------------
# enthalpy (dH) matrices
M_dH = dh_matrices(v_pow_max, w_pow_max)

# polynomial coefficient matrices -> from partition function polynomials
coef_poly_matrices = at.as_tensor_variable([polynomial_to_matrix(polys[n], v_pow_max, w_pow_max).transpose().flatten() for n in Ns_all])

# mass of peptides in mg (concentration * cell_volume)
mase_nepop_pm = at.as_tensor_variable([np.array(pep[f"{dataset}_{n}"] * v_cell_T(temps_dsc) * 1e-3) for n in Ns_all])

clen1_pm = at.as_tensor_variable(clen1)

# data for model: use experimental Cp (clen2) as a list of arrays
cp_data = [clen2[i] for i in range(len(Ns_all))]

n_peptides = len(cp_data)

# ------------------------------------------------------------------
# Bayesian model
# ------------------------------------------------------------------
with pm.Model() as model:
    data_akx_cp = pm.Data('data_akx_cp', np.concatenate(cp_data))

    # Thermodynamic parameters
    dg_mcmc = pm.Normal('dg', mu=-0.22, sigma=0.03)
    dh_mcmc = pm.Normal('dh', mu=-1.3, sigma=0.3)
    dcp_mcmc = pm.Uniform('dcp', lower=-0.012, upper=0.012)
    v_mcmc = pm.Uniform('v', lower=0.03, upper=0.15)

    # Baseline polynomial parameters -> mu are set to the previosly fitted values
    sigma_poly = pm.HalfNormal('sigma_poly', sigma=0.1)
    A_mcmc = pm.Normal('a', mu=979.7, sigma=sigma_poly * abs(979.7))
    B_mcmc = pm.Normal('b', mu=2.75, sigma=sigma_poly * abs(2.75))
    C_mcmc = pm.Normal('c', mu=-0.00845, sigma=sigma_poly * abs(-0.00845))
    E_mcmc = pm.Normal('e', mu=1342.07, sigma=sigma_poly * abs(1342.07))
    F_mcmc = pm.Normal('f', mu=-2.54, sigma=sigma_poly * abs(-2.54))

    # Global nuisance parameters
    sigma_conc = pm.HalfNormal('sigma_conc', sigma=0.1)
    m_scale = pm.Normal('m_scale', mu=1.0, sigma=sigma_conc, shape=n_peptides)

    sigma_offset = pm.HalfNormal('sigma_offset', sigma=0.2)
    o_offset = pm.Normal('o_offset', mu=0.0, sigma=sigma_offset, shape=n_peptides)

    # Cp model
    thermo_cp = cp_calc(
        dg_mcmc, dh_mcmc, dcp_mcmc, v_mcmc,
        temps_dsc, Ns_all,
        [A_mcmc, B_mcmc, C_mcmc, E_mcmc, F_mcmc],
        coef_poly_matrices, M_dH
    )

    # Apply offsets and concentration errors 
    offset_vec = o_offset
    scale_vec = m_scale

    mod_dsc = (offset_vec[:, None] + (scale_vec[:, None] * mase_nepop_pm) * (thermo_cp - clen1_pm))

    sd_dsc = pm.HalfNormal('sd_dsc', sigma=0.05)

    obs_dsc = pm.Normal('obs_dsc', mu=mod_dsc.ravel(), sigma=sd_dsc, observed=data_akx_cp)

    summary_var_names = ['dg', 'dh', 'dcp', 'v', 'a', 'b', 'c', 'e', 'f', 'sigma_conc', 'sigma_offset', 'sd_dsc', 'm_scale', 'o_offset']

    print("Sampling...")
    trace = pm.sample(draws=2000, tune=2000, target_accept=0.9, cores=4, return_inferencedata=True)

# ------------------------------------------------------------------
# Summaries and plots
# ------------------------------------------------------------------
print(az.summary(trace, var_names=summary_var_names, round_to=12))

# Trace and posterior plots
az.plot_trace(trace, var_names=summary_var_names)
plt.show()

az.plot_posterior(trace, var_names=summary_var_names)
plt.show()

# Corner plot: build a matrix of posterior samples for selected vars
def _az_to_corner_matrix(idata, var_names):
    ds = az.extract(idata, var_names=var_names)
    cols, labels = [], []
    for name, arr in ds.data_vars.items():
        other_dims = [d for d in arr.dims if d != 'sample']
        if other_dims:
            moved = arr.transpose('sample', *other_dims)
            flat = moved.stack(flat_dim=other_dims)
            data = np.asarray(flat.values)
            cols.append(data)
            for idx in range(data.shape[1]):
                labels.append(f"{name}[{idx}]")
        else:
            cols.append(np.asarray(arr.values)[:, None])
            labels.append(name)
    return np.concatenate(cols, axis=1), labels

posterior_matrix, corner_labels = _az_to_corner_matrix(trace, summary_var_names)

max_samples = 5000
if posterior_matrix.shape[0] > max_samples:
    sel_idx = np.random.choice(posterior_matrix.shape[0], max_samples, replace=False)
    posterior_matrix_plot = posterior_matrix[sel_idx]
else:
    posterior_matrix_plot = posterior_matrix

fig = corner.corner(posterior_matrix_plot, labels=corner_labels, color='steelblue', show_titles=True)
plt.show()
