#!/usr/bin/env python
"""Clean-provenance synthetic Physics+AI documents (ingestion matrix, lane "Synthetic PDE & nondimensionalisation traces").

    python scripts/synth_physai.py --out runs/synth --docs 100000 --seed 1 --workers 8

Each document is one worked engineering-physics problem: given data (random but physically sensible parameters and real material
properties), a step-by-step derivation with every intermediate number, and a closing check of the main result. A document is written
only when the two agree within the family's tolerance. The check covers the main result, not every number in the text.

 * "Numerical check" (12 families): an INDEPENDENT numerical solution computed in this script (finite differences, ODE integration,
   quadrature or the full wave equation instead of its approximation).
 * "Cross-check" (Dittus-Boelter pipe convection): the result is an empirical correlation, so there is nothing to solve. It is compared
   with a second correlation (Gnielinski) and dropped when the two differ by more than 30%. That removes most cooled liquids: with
   n = 0.3 Dittus-Boelter gives a much lower Nu there than Gnielinski without a wall-property correction.

Before 20 Dec 2026 the checks of three kinds of document only evaluated the same formula again (Reynolds number, composite wall,
Dittus-Boelter), the pipe-flow check did not test the pressure drop, and skin-depth problems could use carbon steel with mu = mu_0,
which is wrong for a ferromagnetic metal. The same seed therefore gives other documents now.

Families (13): nondimensional Navier-Stokes / Reynolds regime, plane Poiseuille flow, Hagen-Poiseuille pipe flow, Blasius boundary layer,
Stokes settling, composite plane wall (Fourier's law), straight fin, lumped capacitance (Biot number), 1D transient conduction (Fourier
series, Fourier number), forced convection correlations (Nu, Pr, Pe), steady advection-diffusion (Peclet number), electromagnetic skin
depth (Maxwell), Terzaghi/Biot 1D consolidation.

Output: synth_<worker>.txt (documents separated by a line <|endoftext|>) and synth_<worker>.jsonl (id, family, provenance
"clean_synthetic", generator, seed, sha256, chars, check_rel_error). Exact duplicates are skipped inside each worker; run
scripts/tokenize_text.py with --dedup afterwards.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from multiprocessing import Pool

import numpy as np

FLUIDS = [  # name, density kg/m3, dynamic viscosity Pa s, thermal conductivity W/mK, cp J/kgK  (approx. 20-25 C)
    ("water", 998.0, 1.002e-3, 0.598, 4182.0), ("air", 1.204, 1.825e-5, 0.0257, 1006.0),
    ("engine oil", 884.0, 0.486, 0.145, 1909.0), ("ethylene glycol", 1114.0, 1.57e-2, 0.252, 2415.0),
    ("glycerin", 1260.0, 1.412, 0.286, 2427.0), ("mercury", 13534.0, 1.526e-3, 8.54, 139.3),
    ("light crude oil", 850.0, 5.0e-3, 0.14, 1900.0), ("seawater", 1025.0, 1.08e-3, 0.596, 3993.0),
]
SOLIDS = [  # name, k W/mK, density kg/m3, cp J/kgK, electrical conductivity S/m (None if insulator)
    ("copper", 401.0, 8933.0, 385.0, 5.96e7), ("aluminium", 237.0, 2702.0, 903.0, 3.77e7),
    ("carbon steel", 60.5, 7854.0, 434.0, 6.99e6), ("stainless steel 304", 14.9, 7900.0, 477.0, 1.45e6),
    ("brass", 110.0, 8530.0, 380.0, 1.5e7), ("titanium", 21.9, 4500.0, 522.0, 2.38e6),
    ("glass", 1.4, 2500.0, 750.0, None), ("concrete", 1.4, 2300.0, 880.0, None), ("brick", 0.72, 1920.0, 835.0, None),
    ("oak wood", 0.17, 545.0, 2385.0, None), ("fiberglass insulation", 0.04, 32.0, 835.0, None),
]
MU0 = 4e-7 * math.pi


def f(x, s=4):
    """Number formatting with s significant digits (plain or scientific)."""
    if x == 0:
        return "0"
    a = abs(x)
    if 1e-3 <= a < 1e5:
        d = max(0, s - 1 - int(math.floor(math.log10(a))))
        return f"{x:.{d}f}"
    return f"{x:.{s - 1}e}"


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


def pick(r, xs):
    return xs[r.randrange(len(xs))]


def opener(r, topic):
    return pick(r, [f"Problem ({topic}).", f"Worked example: {topic}.", f"{topic.capitalize()} problem.",
                    f"Engineering physics exercise: {topic}.", f"Exercise on {topic}."])


# ------------------------------------------------------------------------------------------------------------------ checks
# Each check starts from the governing equation (or a second correlation), not from the formula used in the solution text.
def check_reynolds(rho, U, L, mu):
    """Re as the measured ratio of the inertial to the viscous term of the x-momentum equation for the flow u = U sin(x / L), with
    derivatives by finite differences in metres. In scaled form that ratio is Re cos(x / L)."""
    x, h = 1.0 * L, 1e-4 * L

    def u(s):
        return U * math.sin(s / L)
    inertia = rho * u(x) * (u(x + h) - u(x - h)) / (2 * h)
    viscous = mu * (u(x + h) - 2 * u(x) + u(x - h)) / h ** 2
    return abs(inertia / viscous) / math.cos(x / L)


def check_pipe(dP, Lp, R, mu, n=200):
    """Flow rate driven by the pressure drop dP: finite-volume solution of (1/r) d/dr(r mu du/dr) = -dP/Lp with u(R) = 0."""
    dr = R / n; rc = (np.arange(n) + 0.5) * dr; face = np.arange(1, n) * dr       # no flux through the axis
    lower = mu * face / dr; wall = mu * R / (dr / 2)
    A = np.diag(lower, 1) + np.diag(lower, -1) - np.diag(np.append(lower, wall) + np.insert(lower, 0, 0.0))
    u = np.linalg.solve(A, -dP / Lp * rc * dr)
    return float(np.sum(2 * math.pi * rc * u * dr))


def check_wall(ks, Ls, area, T1, T2, nper=40):
    """Heat rate and interface temperatures from a finite-volume solution of d/dx(k dT/dx) = 0 for the temperatures of nper cells per layer."""
    dx = np.repeat(np.array(Ls) / nper, nper); k = np.repeat(np.array(ks, float), nper); n = len(dx)
    g = 1 / (dx[:-1] / (2 * k[:-1]) + dx[1:] / (2 * k[1:])); g1 = 2 * k[0] / dx[0]; g2 = 2 * k[-1] / dx[-1]
    A = np.diag(g, 1) + np.diag(g, -1) - np.diag(np.append(g, g2) + np.insert(g, 0, g1))
    b = np.zeros(n); b[0] = -g1 * T1; b[-1] = -g2 * T2
    T = np.linalg.solve(A, b)
    inner = [float(T[i - 1] - g[i - 1] * (T[i - 1] - T[i]) * dx[i - 1] / (2 * k[i - 1])) for i in range(nper, n, nper)]
    return float(g1 * (T1 - T[0]) * area), inner


def gnielinski(Re, Pr):
    """Nusselt number of turbulent pipe flow (Gnielinski with the Petukhov friction factor; 3e3 < Re < 5e6, 0.5 < Pr < 2000)."""
    c = (0.79 * math.log(Re) - 1.64) ** -2 / 8
    return c * (Re - 1000) * Pr / (1 + 12.7 * math.sqrt(c) * (Pr ** (2 / 3) - 1))


# ---------------------------------------------------------------------------------------------------------------- families
def fam_reynolds(r):
    name, rho, mu, _, _ = pick(r, FLUIDS)
    U = 10 ** r.uniform(-3, 1.3); L = 10 ** r.uniform(-3, 0.5)
    Re = rho * U * L / mu
    regime = "creeping (Stokes) flow, viscous forces dominate" if Re < 1 else ("laminar" if Re < 2300 else (
        "transitional" if Re < 4000 else "turbulent"))
    Re2 = check_reynolds(rho, U, L, mu)
    t = [opener(r, "nondimensionalising the Navier-Stokes equations"),
         f"{name.capitalize()} (density {f(rho)} kg/m^3, dynamic viscosity {f(mu)} Pa s) flows with characteristic speed U = {f(U)} m/s "
         f"past a body of characteristic length L = {f(L)} m. Write the momentum equation in dimensionless form, find the Reynolds "
         "number and state which terms dominate.",
         "", "Solution.",
         "1. Incompressible Navier-Stokes: rho (du/dt + u.grad u) = -grad p + mu laplacian(u).",
         "2. Scale x = L x*, u = U u*, t = (L/U) t*, p = rho U^2 p*. Substituting and dividing by rho U^2 / L gives",
         "   du*/dt* + u*.grad* u* = -grad* p* + (1/Re) laplacian*(u*),  with Re = rho U L / mu.",
         f"3. Re = {f(rho)} x {f(U)} x {f(L)} / {f(mu)} = {f(Re)}.",
         f"4. Regime: {regime}." + (" The viscous term (1/Re) laplacian(u) is large; inertia can be neglected (Stokes equations)."
                                     if Re < 1 else " Inertial terms dominate away from walls; viscous effects are confined to thin "
                                     "boundary layers." if Re > 1000 else " Inertial and viscous terms are both important."),
         f"Numerical check: for the test flow u = U sin(x/L), finite differences give rho u du/dx divided by mu d^2u/dx^2 at x = L; "
         f"without its shape factor cos(1) this ratio is {f(Re2)} = Re (relative difference {rel(Re2, Re):.1e})."]
    return "\n".join(t), rel(Re2, Re), 1e-5


def fam_poiseuille(r):
    name, rho, mu, _, _ = pick(r, FLUIDS)
    h = 10 ** r.uniform(-4, -1.5); G = 10 ** r.uniform(0, 4)  # half gap m, -dp/dx Pa/m
    umax = G * h * h / (2 * mu); q = 2 * G * h ** 3 / (3 * mu); tau = G * h; Re = rho * (q / (2 * h)) * 2 * h / mu
    n = 401; y = np.linspace(-h, h, n); dy = y[1] - y[0]
    A = (np.diag(-2 * np.ones(n - 2)) + np.diag(np.ones(n - 3), 1) + np.diag(np.ones(n - 3), -1)) / dy ** 2
    u = np.zeros(n); u[1:-1] = np.linalg.solve(A, -G / mu * np.ones(n - 2))
    qn = float(np.trapezoid(u, y)) if hasattr(np, "trapezoid") else float(np.trapz(u, y))
    t = [opener(r, "plane Poiseuille flow"),
         f"{name.capitalize()} (mu = {f(mu)} Pa s, rho = {f(rho)} kg/m^3) flows steadily between two fixed parallel plates a distance "
         f"2h = {f(2 * h)} m apart, driven by a pressure gradient -dp/dx = {f(G)} Pa/m. Find the velocity profile, the maximum velocity, "
         "the flow rate per unit width, the wall shear stress and the Reynolds number.",
         "", "Solution.",
         "1. Fully developed flow, u = u(y): the x-momentum equation reduces to mu d^2u/dy^2 = dp/dx.",
         "2. Integrate twice with no slip u(+-h) = 0:  u(y) = (G / 2 mu) (h^2 - y^2),  G = -dp/dx.",
         f"3. u_max = G h^2 / (2 mu) = {f(G)} x {f(h)}^2 / (2 x {f(mu)}) = {f(umax)} m/s.",
         f"4. q = integral of u dy from -h to h = 2 G h^3 / (3 mu) = {f(q)} m^2/s; mean velocity = q / 2h = {f(q / (2 * h))} m/s "
         f"(= 2/3 u_max).",
         f"5. Wall shear stress tau_w = mu |du/dy| at y = h = G h = {f(tau)} Pa.",
         f"6. Re based on mean velocity and gap 2h: Re = rho u_mean 2h / mu = {f(Re)} -> "
         + ("laminar, so the parabolic solution is valid." if Re < 1400 else "above ~1400; the laminar solution may not be realised."),
         f"Numerical check: solving mu u'' = -G by second-order finite differences on {n} nodes gives q = {f(qn)} m^2/s "
         f"(relative difference {rel(qn, q):.1e})."]
    return "\n".join(t), rel(qn, q), 1e-3


def fam_pipe(r):
    name, rho, mu, _, _ = pick(r, FLUIDS)
    D = 10 ** r.uniform(-3.3, -1.3); Lp = 10 ** r.uniform(-0.5, 2); V = 10 ** r.uniform(-3, 0.3)
    Re = rho * V * D / mu
    if Re > 2000:
        V = V * 1500 / Re; Re = rho * V * D / mu
    R = D / 2; Q = V * math.pi * R * R; dP = 8 * mu * Lp * Q / (math.pi * R ** 4); fD = 64 / Re; dP2 = fD * Lp / D * rho * V * V / 2
    tau = dP * R / (2 * Lp)
    Qn = check_pipe(dP, Lp, R, mu)
    t = [opener(r, "Hagen-Poiseuille pipe flow"),
         f"{name.capitalize()} (rho = {f(rho)} kg/m^3, mu = {f(mu)} Pa s) flows at mean velocity {f(V)} m/s through a horizontal pipe of "
         f"diameter {f(D)} m and length {f(Lp)} m. Check that the flow is laminar and find the pressure drop, the Darcy friction factor "
         "and the wall shear stress.",
         "", "Solution.",
         f"1. Re = rho V D / mu = {f(Re)} < 2300, so the flow is laminar and fully developed Hagen-Poiseuille flow applies.",
         f"2. Volume flow Q = V pi D^2/4 = {f(Q)} m^3/s.",
         f"3. Hagen-Poiseuille: dP = 8 mu L Q / (pi R^4) = {f(dP)} Pa.",
         f"4. Darcy friction factor f = 64/Re = {f(fD)}; Darcy-Weisbach dP = f (L/D) rho V^2/2 = {f(dP2)} Pa (same result).",
         f"5. Wall shear stress tau_w = dP R / (2L) = {f(tau)} Pa.",
         f"Numerical check: solving (1/r) d/dr(r mu du/dr) = -dP/L with this pressure drop by finite volumes (200 cells) gives "
         f"Q = {f(Qn)} m^3/s (relative difference {rel(Qn, Q):.1e})."]
    return "\n".join(t), max(rel(Qn, Q), rel(dP2, dP)), 1e-4


def _blasius_fpp0():
    from scipy.integrate import solve_ivp
    from scipy.optimize import brentq

    def end(s):
        sol = solve_ivp(lambda e, y: [y[1], y[2], -0.5 * y[0] * y[2]], [0, 12], [0, 0, s], rtol=1e-10, atol=1e-12)
        return sol.y[1, -1] - 1
    return brentq(end, 0.2, 0.5)


_FPP0 = None


def fam_blasius(r):
    global _FPP0
    if _FPP0 is None:
        _FPP0 = _blasius_fpp0()
    name, rho, mu, _, _ = pick(r, FLUIDS[:2] + FLUIDS[3:4] + FLUIDS[7:8])
    U = 10 ** r.uniform(-1, 1.3); x = 10 ** r.uniform(-1.5, 0)
    Re = rho * U * x / mu
    if Re > 4e5 or Re < 1e3:
        x = x * 5e4 / Re; Re = rho * U * x / mu
    d99 = 4.91 * x / math.sqrt(Re); cf = 0.664 / math.sqrt(Re); tau = cf * 0.5 * rho * U * U; cfn = 2 * _FPP0 / math.sqrt(Re)
    t = [opener(r, "laminar boundary layer on a flat plate (Blasius)"),
         f"{name.capitalize()} (rho = {f(rho)} kg/m^3, mu = {f(mu)} Pa s) flows at U = {f(U)} m/s parallel to a flat plate. At x = {f(x)} m "
         "from the leading edge find the local Reynolds number, the boundary-layer thickness and the wall shear stress.",
         "", "Solution.",
         f"1. Re_x = rho U x / mu = {f(Re)} < 5e5: laminar boundary layer.",
         "2. Boundary-layer equations with similarity variable eta = y sqrt(U/(nu x)) and stream function psi = sqrt(nu U x) F(eta) give the "
         "Blasius equation F''' + (1/2) F F'' = 0, F(0) = F'(0) = 0, F'(inf) = 1.",
         f"3. Thickness: delta_99 = 4.91 x / sqrt(Re_x) = {f(d99)} m.",
         f"4. Skin friction: c_f = 0.664 / sqrt(Re_x) = {f(cf)}; tau_w = c_f rho U^2 / 2 = {f(tau)} Pa.",
         f"Numerical check: shooting on the Blasius ODE gives F''(0) = {_FPP0:.5f}, so c_f = 2F''(0)/sqrt(Re_x) = {f(cfn)} "
         f"(relative difference {rel(cfn, cf):.1e})."]
    return "\n".join(t), rel(cfn, cf), 2e-3


def fam_stokes(r):
    name, rho, mu, _, _ = pick(r, FLUIDS)
    rp = 10 ** r.uniform(-6, -4); rhop = rho + 10 ** r.uniform(1, 4); g = 9.81
    vt = 2 * (rhop - rho) * g * rp * rp / (9 * mu); Re = rho * vt * 2 * rp / mu
    if Re > 0.5:
        rp = rp * (0.2 / Re) ** (1 / 3); vt = 2 * (rhop - rho) * g * rp * rp / (9 * mu); Re = rho * vt * 2 * rp / mu
    m = rhop * 4 / 3 * math.pi * rp ** 3; tauv = m / (6 * math.pi * mu * rp)
    from scipy.integrate import solve_ivp
    Fb = (rhop - rho) * 4 / 3 * math.pi * rp ** 3 * g
    sol = solve_ivp(lambda t_, v: [(Fb - 6 * math.pi * mu * rp * v[0]) / m], [0, 12 * tauv], [0.0], rtol=1e-10, atol=1e-30)
    vn = sol.y[0, -1]
    t = [opener(r, "Stokes settling of a small sphere"),
         f"A sphere of radius {f(rp)} m and density {f(rhop)} kg/m^3 settles in still {name} (rho = {f(rho)} kg/m^3, mu = {f(mu)} Pa s). "
         "Find the terminal velocity, check the Stokes assumption and estimate the time to reach terminal velocity.",
         "", "Solution.",
         "1. At low Reynolds number the drag is Stokes drag F_d = 6 pi mu r v.",
         "2. Terminal velocity: weight - buoyancy = drag -> v_t = 2 (rho_p - rho) g r^2 / (9 mu).",
         f"3. v_t = 2 x ({f(rhop)} - {f(rho)}) x 9.81 x {f(rp)}^2 / (9 x {f(mu)}) = {f(vt)} m/s.",
         f"4. Particle Reynolds number Re = rho v_t 2r / mu = {f(Re)} < 1, so Stokes drag is justified.",
         f"5. Momentum relaxation time tau = m / (6 pi mu r) = {f(tauv)} s; v(t) = v_t (1 - e^(-t/tau)), 99% of v_t after 4.6 tau = "
         f"{f(4.6 * tauv)} s.",
         f"Numerical check: integrating m dv/dt = F_net - 6 pi mu r v for 12 tau gives v = {f(vn)} m/s (relative difference "
         f"{rel(vn, vt):.1e})."]
    return "\n".join(t), rel(vn, vt), 1e-4


def fam_wall(r):
    k = r.randint(2, 3); layers = [pick(r, SOLIDS) for _ in range(k)]; Ls = [10 ** r.uniform(-2.5, -0.7) for _ in range(k)]
    T1 = r.uniform(30, 400); T2 = T1 - r.uniform(10, 300); A = r.uniform(0.5, 20)
    Rs = [L / (m[1] * A) for L, m in zip(Ls, layers)]; Rt = sum(Rs); Q = (T1 - T2) / Rt
    Ts = [T1]
    for R_ in Rs:
        Ts.append(Ts[-1] - Q * R_)
    nper = 40; Qn, Tn = check_wall([m[1] for m in layers], Ls, A, T1, T2, nper)
    err = max([rel(Qn, Q)] + [abs(a - b) / (T1 - T2) for a, b in zip(Tn, Ts[1:-1])])
    t = [opener(r, "steady conduction through a composite wall (Fourier's law)"),
         f"A plane wall of area {f(A)} m^2 consists of {k} layers: " + "; ".join(
             f"{m[0]} ({f(L)} m thick, k = {f(m[1])} W/mK)" for m, L in zip(layers, Ls))
         + f". The outer surfaces are held at {f(T1)} C and {f(T2)} C. Find the heat rate and the interface temperatures.",
         "", "Solution.",
         "1. Fourier's law q = -k dT/dx; in steady 1D conduction without generation T is linear in each layer and the layers act as thermal "
         "resistances in series, R_i = L_i / (k_i A).",
         ] + [f"   R_{i + 1} = {f(L)} / ({f(m[1])} x {f(A)}) = {f(R_)} K/W" for i, (m, L, R_) in enumerate(zip(layers, Ls, Rs))] + [
         f"2. R_total = {f(Rt)} K/W; Q = (T1 - T2) / R_total = {f(T1 - T2)} / {f(Rt)} = {f(Q)} W.",
         "3. Interface temperatures T_(i+1) = T_i - Q R_i: " + ", ".join(f"{f(x)} C" for x in Ts[1:-1]) + ".",
         f"4. The largest temperature drop occurs across the layer with the largest resistance ({layers[int(np.argmax(Rs))][0]}).",
         f"Numerical check: solving d/dx(k dT/dx) = 0 for the temperatures of {nper * k} finite-volume cells gives Q = {f(Qn)} W and "
         f"interface temperatures " + ", ".join(f"{f(x)} C" for x in Tn) + f" (largest relative difference {err:.1e})."]
    return "\n".join(t), err, 1e-6


def fam_fin(r):
    m_ = pick(r, SOLIDS[:6]); D = 10 ** r.uniform(-3, -1.7); L = 10 ** r.uniform(-2.3, -0.8); h = 10 ** r.uniform(0.7, 2.5)
    Tb = r.uniform(60, 250); Ti = r.uniform(10, 35); P = math.pi * D; Ac = math.pi * D * D / 4; k = m_[1]
    mm = math.sqrt(h * P / (k * Ac)); Q = math.sqrt(h * P * k * Ac) * (Tb - Ti) * math.tanh(mm * L); eta = math.tanh(mm * L) / (mm * L)
    n = 2001; x = np.linspace(0, L, n); dx = x[1] - x[0]
    Am = np.zeros((n, n)); b = np.zeros(n)
    Am[0, 0] = 1; b[0] = Tb - Ti
    for i in range(1, n - 1):
        Am[i, i - 1] = 1; Am[i, i] = -2 - (mm * dx) ** 2; Am[i, i + 1] = 1
    Am[-1, -1] = 1; Am[-1, -2] = -1  # adiabatic tip
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import spsolve
    th = spsolve(csr_matrix(Am), b); Qn = k * Ac * (-(-3 * th[0] + 4 * th[1] - th[2]) / (2 * dx))
    t = [opener(r, "heat transfer from a straight pin fin"),
         f"A {m_[0]} pin fin (k = {f(k)} W/mK) of diameter {f(D)} m and length {f(L)} m is attached to a wall at {f(Tb)} C. The "
         f"surrounding fluid is at {f(Ti)} C with h = {f(h)} W/m^2K. Assuming an adiabatic tip, find the fin heat rate and efficiency.",
         "", "Solution.",
         "1. Fin equation: d^2 theta/dx^2 - m^2 theta = 0, theta = T - T_inf, m^2 = h P / (k A_c).",
         f"2. P = pi D = {f(P)} m, A_c = pi D^2/4 = {f(Ac)} m^2, m = {f(mm)} 1/m, mL = {f(mm * L)}.",
         "3. Adiabatic tip: theta(x)/theta_b = cosh(m(L - x)) / cosh(mL), Q = sqrt(h P k A_c) theta_b tanh(mL).",
         f"4. Q = {f(Q)} W.",
         f"5. Efficiency eta = tanh(mL)/(mL) = {f(eta)}" + ("; the fin is long, adding length gives little extra heat transfer."
                                                              if mm * L > 2.5 else "."),
         f"Numerical check: a finite-difference solution with {n} nodes gives Q = {f(Qn)} W (relative difference {rel(Qn, Q):.1e})."]
    return "\n".join(t), rel(Qn, Q), 2e-3


def fam_lumped(r):
    m_ = pick(r, SOLIDS[:6]); fl = pick(r, ["air", "water", "oil", "a gas stream"]); h = 10 ** r.uniform(0.8, 3)
    D = 10 ** r.uniform(-3, -1.5); Ti = r.uniform(200, 900); Tinf = r.uniform(15, 60); Tt = Tinf + (Ti - Tinf) * r.uniform(0.05, 0.6)
    k, rho, cp = m_[1], m_[2], m_[3]; Lc = D / 6; Bi = h * Lc / k
    if Bi >= 0.1:
        h = 0.05 * k / Lc; Bi = h * Lc / k
    tau = rho * cp * Lc / h; tt = -tau * math.log((Tt - Tinf) / (Ti - Tinf))
    from scipy.integrate import solve_ivp
    sol = solve_ivp(lambda t_, T: [-(T[0] - Tinf) / tau], [0, tt], [Ti], rtol=1e-11, atol=1e-11); Tn = sol.y[0, -1]
    t = [opener(r, "transient cooling with the lumped-capacitance method"),
         f"A {m_[0]} sphere (k = {f(k)} W/mK, rho = {f(rho)} kg/m^3, cp = {f(cp)} J/kgK) of diameter {f(D)} m at {f(Ti)} C is cooled in "
         f"{fl} at {f(Tinf)} C with h = {f(h)} W/m^2K. How long until its temperature is {f(Tt)} C?",
         "", "Solution.",
         f"1. Characteristic length L_c = V/A = D/6 = {f(Lc)} m. Biot number Bi = h L_c / k = {f(Bi)} < 0.1, so the temperature inside is "
         "nearly uniform and the lumped model applies.",
         "2. Energy balance rho c V dT/dt = -h A (T - T_inf) -> (T - T_inf)/(T_i - T_inf) = exp(-t/tau), tau = rho c L_c / h.",
         f"3. tau = {f(rho)} x {f(cp)} x {f(Lc)} / {f(h)} = {f(tau)} s.",
         f"4. t = -tau ln[(T - T_inf)/(T_i - T_inf)] = {f(tt)} s ({f(tt / 60)} min).",
         f"5. Equivalent Fourier number Fo = alpha t / L_c^2 = {f(k / (rho * cp) * tt / Lc ** 2)}; Bi Fo = t/tau = {f(tt / tau)}.",
         f"Numerical check: integrating the energy-balance ODE to t = {f(tt)} s gives T = {f(Tn)} C (target {f(Tt)} C, relative "
         f"difference {rel(Tn, Tt):.1e})."]
    return "\n".join(t), rel(Tn, Tt), 1e-6


def fam_transient(r):
    m_ = pick(r, SOLIDS); L = 10 ** r.uniform(-2.5, -0.7); alpha = m_[1] / (m_[2] * m_[3]); T0 = r.uniform(80, 400); Tw = r.uniform(0, 40)
    Fo = r.uniform(0.05, 0.6); t_ = Fo * L * L / alpha
    # slab 0..L, both faces at Tw, initially T0; centre temperature by Fourier series
    s = 0.0
    for n in range(0, 200):
        kk = 2 * n + 1
        s += 4 / (kk * math.pi) * math.sin(kk * math.pi / 2) * math.exp(-(kk * math.pi) ** 2 * Fo)
    Tc = Tw + (T0 - Tw) * s
    N = 201; x = np.linspace(0, 1, N); dx = x[1] - x[0]; dt = 0.4 * dx * dx; steps = int(math.ceil(Fo / dt)); dt = Fo / steps
    th = np.ones(N); th[0] = th[-1] = 0
    for _ in range(steps):
        th[1:-1] = th[1:-1] + dt / dx ** 2 * (th[2:] - 2 * th[1:-1] + th[:-2])
    Tcn = Tw + (T0 - Tw) * th[N // 2]
    t = [opener(r, "transient conduction in a plane slab (Fourier series)"),
         f"A {m_[0]} slab (alpha = {f(alpha)} m^2/s) of thickness {f(L)} m is initially at {f(T0)} C. At t = 0 both faces are brought "
         f"to {f(Tw)} C. Find the mid-plane temperature after {f(t_)} s.",
         "", "Solution.",
         "1. Heat equation dT/dt = alpha d^2T/dx^2. With theta = (T - T_w)/(T_0 - T_w), x* = x/L, Fo = alpha t / L^2 it becomes "
         "dtheta/dFo = d^2theta/dx*^2, theta(0) = theta(1) = 0, theta(x*, 0) = 1.",
         "2. Separation of variables: theta = sum over odd k of (4/(k pi)) sin(k pi x*) exp(-(k pi)^2 Fo).",
         f"3. Fourier number Fo = alpha t / L^2 = {f(Fo)}.",
         f"4. At the mid-plane x* = 1/2: theta = {f(s)} (series converged; the first term alone gives "
         f"{f(4 / math.pi * math.exp(-math.pi ** 2 * Fo))}" + (", already accurate because Fo > 0.2)." if Fo > 0.2 else ")."),
         f"5. T_mid = T_w + theta (T_0 - T_w) = {f(Tc)} C.",
         f"Numerical check: an explicit finite-difference solution ({N} nodes, {steps} time steps) gives T_mid = {f(Tcn)} C "
         f"(relative difference {rel(Tcn, Tc):.1e})."]
    return "\n".join(t), rel(Tcn - Tw, Tc - Tw), 5e-3


def fam_convection(r):
    name, rho, mu, k, cp = pick(r, FLUIDS); kind = r.random() < 0.5
    Pr = mu * cp / k
    if kind:  # turbulent pipe, Dittus-Boelter
        D = 10 ** r.uniform(-2.3, -0.7); Re = 10 ** r.uniform(4.05, 5.5); V = Re * mu / (rho * D); heating = r.random() < 0.5
        nexp = 0.4 if heating else 0.3
        if not (0.6 <= Pr <= 160):
            return fam_convection(r)
        Nu = 0.023 * Re ** 0.8 * Pr ** nexp; hh = Nu * k / D; Pe = Re * Pr; Nu2 = gnielinski(Re, Pr)
        t = [opener(r, "forced convection in a pipe (Dittus-Boelter)"),
             f"{name.capitalize()} (rho = {f(rho)} kg/m^3, mu = {f(mu)} Pa s, k = {f(k)} W/mK, cp = {f(cp)} J/kgK) flows at {f(V)} m/s in a "
             f"pipe of diameter {f(D)} m and is being {'heated' if heating else 'cooled'}. Find Re, Pr, Pe, Nu and h.",
             "", "Solution.",
             f"1. Re = rho V D / mu = {f(Re)} > 1e4: fully turbulent.", f"2. Pr = mu cp / k = {f(Pr)}.",
             f"3. Peclet number Pe = Re Pr = {f(Pe)}: advection of heat dominates axial conduction.",
             f"4. Dittus-Boelter: Nu = 0.023 Re^0.8 Pr^n with n = {nexp} ({'heating' if heating else 'cooling'}) -> Nu = {f(Nu)}.",
             f"5. h = Nu k / D = {f(hh)} W/m^2K.",
             f"Cross-check: the Gnielinski correlation gives Nu = {f(Nu2)}, a difference of {100 * rel(Nu2, Nu):.0f}%. Both are fits to "
             "experiments, and deviations of up to about 25% are normal."]
        return "\n".join(t), rel(Nu2, Nu), 0.30
    U = 10 ** r.uniform(-1, 1.2); L = 10 ** r.uniform(-1.5, 0); Re = rho * U * L / mu
    if Re > 5e5 or Re < 1e3:
        L = L * 1e5 / Re; Re = rho * U * L / mu
    NuL = 0.664 * math.sqrt(Re) * Pr ** (1 / 3); hh = NuL * k / L
    xs = np.linspace(1e-9, L, 200001); hx = 0.332 * np.sqrt(rho * U * xs / mu) * Pr ** (1 / 3) * k / xs
    hm = float(np.trapezoid(hx[1:], xs[1:]) / L) if hasattr(np, "trapezoid") else float(np.trapz(hx[1:], xs[1:]) / L)
    t = [opener(r, "laminar forced convection over a flat plate"),
         f"{name.capitalize()} (rho = {f(rho)} kg/m^3, mu = {f(mu)} Pa s, k = {f(k)} W/mK, Pr = {f(Pr)}) flows at {f(U)} m/s along a "
         f"flat plate of length {f(L)} m. Find the average Nusselt number and heat-transfer coefficient.",
         "", "Solution.",
         f"1. Re_L = rho U L / mu = {f(Re)} < 5e5: laminar over the whole plate.",
         "2. Local: Nu_x = 0.332 Re_x^(1/2) Pr^(1/3); averaging h_x over the length doubles the coefficient: Nu_L = 0.664 Re_L^(1/2) Pr^(1/3).",
         f"3. Nu_L = 0.664 x {f(Re)}^0.5 x {f(Pr)}^(1/3) = {f(NuL)}.",
         f"4. h = Nu_L k / L = {f(hh)} W/m^2K; Peclet number Pe_L = Re_L Pr = {f(Re * Pr)}.",
         f"Numerical check: averaging the local h_x numerically over the plate gives h = {f(hm)} W/m^2K (relative difference "
         f"{rel(hm, hh):.1e})."]
    return "\n".join(t), rel(hm, hh), 5e-3


def fam_advdiff(r):
    Pe = 10 ** r.uniform(-1, 1.6); L = 10 ** r.uniform(-2, 1); C0 = r.uniform(1, 100); C1 = r.uniform(0, C0 * 0.5)
    D = 10 ** r.uniform(-9, -4); U = Pe * D / L; xs = 0.5
    c = C0 + (C1 - C0) * (math.exp(Pe * xs) - 1) / (math.exp(Pe) - 1)
    N = 4001; x = np.linspace(0, 1, N); h = x[1] - x[0]
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve
    # central differences: (c_{i+1}-2c_i+c_{i-1})/h^2 - Pe (c_{i+1}-c_{i-1})/(2h) = 0
    lo = 1 / h ** 2 + Pe / (2 * h); di = -2 / h ** 2; up = 1 / h ** 2 - Pe / (2 * h)
    A = diags([lo * np.ones(N - 3), di * np.ones(N - 2), up * np.ones(N - 3)], [-1, 0, 1], format="csr")
    b = np.zeros(N - 2); b[0] -= lo * C0; b[-1] -= up * C1
    cn = spsolve(A, b)[N // 2 - 1]
    t = [opener(r, "steady one-dimensional advection-diffusion"),
         f"A solute is carried at speed U = {f(U)} m/s through a channel of length L = {f(L)} m and diffuses with D = {f(D)} m^2/s. The "
         f"concentration is {f(C0)} mol/m^3 at the inlet and {f(C1)} mol/m^3 at the outlet. Find the Peclet number and the concentration "
         "at mid-length.",
         "", "Solution.",
         "1. Steady 1D advection-diffusion: U dC/dx = D d^2C/dx^2. With x* = x/L: d^2C/dx*^2 - Pe dC/dx* = 0, Pe = U L / D.",
         f"2. Pe = {f(U)} x {f(L)} / {f(D)} = {f(Pe)}" + (" (advection-dominated: a thin diffusive layer forms near the outlet)." if Pe > 10
                                                         else " (diffusion and advection both matter)." if Pe > 1 else " (diffusion-dominated)."),
         "3. Solution: C(x*) = C_0 + (C_1 - C_0) (e^(Pe x*) - 1)/(e^Pe - 1).",
         f"4. At x* = 0.5: C = {f(c)} mol/m^3.",
         f"Numerical check: central finite differences on {N} nodes give C(0.5) = {f(cn)} mol/m^3 (relative difference {rel(cn, c):.1e})."]
    return "\n".join(t), rel(cn, c), 2e-3


def fam_skin(r):
    m_ = pick(r, [s for s in SOLIDS if s[4] and s[0] != "carbon steel"])      # ferromagnetic: mu = mu_0 would be wrong
    sigma = m_[4]; fr = 10 ** r.uniform(1.5, 9); w = 2 * math.pi * fr
    delta = math.sqrt(2 / (w * MU0 * sigma)); eps0 = 8.854e-12
    kc = np.sqrt(-1j * w * MU0 * sigma + w * w * MU0 * eps0 + 0j); dn = 1 / abs(kc.imag)
    Rs = 1 / (sigma * delta)
    t = [opener(r, "electromagnetic skin depth from Maxwell's equations"),
         f"A plane electromagnetic wave of frequency {f(fr)} Hz is incident on a thick {m_[0]} conductor (sigma = {f(sigma)} S/m, mu = mu_0). "
         "Find the skin depth, the attenuation over 3 skin depths and the surface resistance.",
         "", "Solution.",
         "1. Maxwell's equations with Ohm's law J = sigma E give the wave equation laplacian(E) = mu sigma dE/dt + mu eps d^2E/dt^2.",
         f"2. For a good conductor sigma >> omega eps (here sigma/(omega eps_0) = {f(sigma / (w * eps0))}), "
         "k = (1 - i)/delta with delta = sqrt(2/(omega mu sigma)).",
         f"3. omega = 2 pi f = {f(w)} rad/s; delta = sqrt(2 / ({f(w)} x {f(MU0)} x {f(sigma)})) = {f(delta)} m.",
         f"4. The field amplitude decays as e^(-z/delta): after 3 delta it is e^-3 = {f(math.exp(-3))} of its surface value; power falls to "
         f"e^-6 = {f(math.exp(-6))}.",
         f"5. Surface resistance R_s = 1/(sigma delta) = {f(Rs)} ohm per square.",
         f"Numerical check: from the full complex wavenumber k = sqrt(omega^2 mu eps_0 - i omega mu sigma) the decay length 1/|Im k| = "
         f"{f(dn)} m (relative difference {rel(dn, delta):.1e})."]
    return "\n".join(t), rel(dn, delta), 1e-3


def fam_consolidation(r):
    H = r.uniform(1, 15); cv = 10 ** r.uniform(-8.5, -6.5); drain = r.random() < 0.5; Hd = H / 2 if drain else H
    Tv = r.uniform(0.02, 0.9); t_ = Tv * Hd * Hd / cv; dq = r.uniform(20, 300); mv = 10 ** r.uniform(-4.5, -3)
    U = 1 - sum(2 / ((math.pi * (2 * m + 1) / 2) ** 2) * math.exp(-((math.pi * (2 * m + 1) / 2) ** 2) * Tv) for m in range(300))
    sfin = mv * dq * H; s = U * sfin
    N = 201; z = np.linspace(0, 1, N); dz = z[1] - z[0]; dt = 0.4 * dz * dz; steps = int(math.ceil(Tv / dt)); dt = Tv / steps
    u = np.ones(N); u[0] = 0  # z=0 drained, z=1 impermeable (half-layer of a doubly drained layer)
    for _ in range(steps):
        un = u.copy(); un[1:-1] = u[1:-1] + dt / dz ** 2 * (u[2:] - 2 * u[1:-1] + u[:-2]); un[-1] = u[-1] + dt / dz ** 2 * 2 * (u[-2] - u[-1])
        un[0] = 0; u = un
    Un = 1 - (np.trapezoid(u, z) if hasattr(np, "trapezoid") else np.trapz(u, z))
    t = [opener(r, "one-dimensional consolidation (Terzaghi, the 1D limit of Biot poroelasticity)"),
         f"A saturated clay layer {f(H)} m thick, {'drained at top and bottom' if drain else 'drained at the top only'}, has c_v = {f(cv)} m^2/s "
         f"and m_v = {f(mv)} 1/kPa. A load increment of {f(dq)} kPa is applied. Find the settlement after {f(t_ / 86400)} days.",
         "", "Solution.",
         "1. In 1D, Biot's poroelastic equations reduce to Terzaghi's consolidation equation du/dt = c_v d^2u/dz^2 for the excess pore pressure.",
         f"2. Drainage path H_dr = {f(Hd)} m; time factor T_v = c_v t / H_dr^2 = {f(Tv)}.",
         "3. Average degree of consolidation U = 1 - sum over m of (2/M^2) exp(-M^2 T_v), M = pi(2m+1)/2.",
         f"4. U = {f(U)}" + (f" (check: for U < 0.6, U ~ sqrt(4 T_v/pi) = {f(math.sqrt(4 * Tv / math.pi))})." if U < 0.6 else "."),
         f"5. Final settlement s_final = m_v dq H = {f(sfin)} m; settlement at this time s = U s_final = {f(s)} m.",
         f"Numerical check: an explicit finite-difference solution of the consolidation equation gives U = {f(Un)} (relative difference "
         f"{rel(Un, U):.1e})."]
    return "\n".join(t), rel(Un, U), 1e-2


FAMILIES = [fam_reynolds, fam_poiseuille, fam_pipe, fam_blasius, fam_stokes, fam_wall, fam_fin, fam_lumped, fam_transient,
            fam_convection, fam_advdiff, fam_skin, fam_consolidation]


def worker(args):
    wid, ndocs, seed, out = args
    r = random.Random(seed * 1000003 + wid)
    seen = set(); kept = rej = 0
    with open(os.path.join(out, f"synth_{wid}.txt"), "w", encoding="utf-8", newline="\n") as ft, \
            open(os.path.join(out, f"synth_{wid}.jsonl"), "w", encoding="utf-8") as fm:
        while kept < ndocs:
            fam = FAMILIES[r.randrange(len(FAMILIES))]
            try:
                text, err, tol = fam(r)
            except Exception:
                rej += 1; continue
            if not (err <= tol) or not math.isfinite(err):
                rej += 1; continue
            h = hashlib.sha256(text.encode()).hexdigest()
            if h in seen:
                continue
            seen.add(h); kept += 1
            ft.write(text + "\n<|endoftext|>\n")
            fm.write(json.dumps({"id": f"synth_physai_{seed}_{wid}_{kept}", "family": fam.__name__[4:], "provenance": "clean_synthetic",
                                 "generator": "scripts/synth_physai.py", "seed": seed, "sha256": h, "chars": len(text),
                                 "check_rel_error": float(err)}) + "\n")
    return wid, kept, rej


def split_docs(docs: int, workers: int) -> list:
    """Documents per worker, adding up to exactly ``docs``."""
    return [docs // workers + (w < docs % workers) for w in range(workers)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--docs", type=int, required=True, help="documents in total")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    try:
        import scipy  # noqa: F401
    except ImportError:         # the workers count any exception as a rejected draft, so five families would silently be missing
        ap.error("this script needs scipy: pip install scipy")
    os.makedirs(a.out, exist_ok=True)
    per = split_docs(a.docs, a.workers)
    with Pool(a.workers) as p:
        for wid, kept, rej in p.imap_unordered(worker, [(w, per[w], a.seed, a.out) for w in range(a.workers)]):
            print(f"worker {wid}: kept {kept}, rejected {rej}", flush=True)


if __name__ == "__main__":
    main()
