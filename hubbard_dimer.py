#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Exact diagonalization of the two-site Hubbard dimer.

Hamiltonian:
    H = sum_{i=1,2,σ} (ε_i - μ) n_{iσ}
        - t sum_{σ} ( c†_{1σ} c_{2σ} + c†_{2σ} c_{1σ} )
        + sum_{i=1,2} U_i n_{i↑} n_{i↓}

Retarded Green's function via finite-T Lehmann:
    G^R_{ab}(ω) = (1/Z) Σ_{mn} (e^{-βE_m}+e^{-βE_n}) ⟨m|c_a|n⟩⟨n|c†_b|m⟩ / (ω + E_m - E_n + iη)
Spectral function:
    A_{ab}(ω) = -(1/π) Im G^R_{ab}(ω)

We plot local spectra A_{11}^{loc}(ω)=Σ_σ A_{1σ,1σ}(ω) and A_{22}^{loc}(ω).

Usage examples:
    python hubbard_dimer_ed.py --beta 40 --mu 1.0 --eps1 0.0 --eps2 0.0 --U1 4.0 --U2 4.0 --t 1.0 --eta 0.05 --wmin -8 --wmax 8 --n-omega 4001 --save fig.png
    python hubbard_dimer_ed.py --beta 20 --mu 0.0 --eps 0.0 --U 6.0 --t 1.5

Note: You can either pass site-resolved (eps1,eps2,U1,U2) or uniform (eps,U) parameters.
"""

import argparse
import numpy as np
import numpy.linalg as LA
import matplotlib.pyplot as plt

# --- utilities: Fermi-Dirac ---
def fermi(w, beta):
    return 1.0 / (np.exp(beta * w) + 1.0)

# --- second-quantization helpers for 4 spin-orbitals: (1↑, 1↓, 2↑, 2↓) ---
def jw_sign(state, orb_index):
    """
    Jordan–Wigner sign = (-1)^(number of occupied orbitals with index < orb_index).
    """
    mask = (1 << orb_index) - 1
    return -1.0 if (bin(state & mask).count("1") % 2 == 1) else 1.0

def create_matrix(orb_index, dim=16):
    """Matrix of c†_orb in occupation basis of size 2^4=16."""

    M = np.zeros((dim, dim), dtype=complex)
    for n in range(dim):
        occ = (n >> orb_index) & 1
        if occ == 1:
            continue
        sign = jw_sign(n, orb_index)
        new_n = n | (1 << orb_index)
        M[new_n, n] = sign
    return M

def annihilate_matrix(orb_index, dim=16):
    """
    Matrix of c_orb in occupation basis.
    """
    M = np.zeros((dim, dim), dtype=complex)
    for n in range(dim):
        occ = (n >> orb_index) & 1
        if occ == 0:
            continue
        sign = jw_sign(n, orb_index)
        new_n = n & ~(1 << orb_index)
        M[new_n, n] = sign
    return M

def number_matrix(orb_index, dim=16):
    """
    n_orb = c† c.
    """
    cdag = create_matrix(orb_index, dim)
    c = annihilate_matrix(orb_index, dim)
    return cdag @ c

# --- build Hubbard dimer Hamiltonian in occupation basis ---
def hamiltonian_dimer(eps1, eps2, U1, U2, mu, t):
    # orbital indices: 0:1↑, 1:1↓, 2:2↑, 3:2↓
    dim = 16
    n0 = number_matrix(0, dim); n1 = number_matrix(1, dim)
    n2 = number_matrix(2, dim); n3 = number_matrix(3, dim)

    # local terms (ε - μ) n
    H = (eps1 - mu) * (n0 + n1) + (eps2 - mu) * (n2 + n3)
    # Hubbard U on each site
    H += U1 * (n0 @ n1) + U2 * (n2 @ n3)

    # hopping -t Σσ ( c†_{1σ} c_{2σ} + h.c. )
    c1u = annihilate_matrix(0, dim); c1d = annihilate_matrix(1, dim)
    c2u = annihilate_matrix(2, dim); c2d = annihilate_matrix(3, dim)
    c1u_dag = create_matrix(0, dim); c1d_dag = create_matrix(1, dim)
    c2u_dag = create_matrix(2, dim); c2d_dag = create_matrix(3, dim)

    H += -t * (c1u_dag @ c2u + c2u_dag @ c1u + c1d_dag @ c2d + c2d_dag @ c1d)
    return H

# --- Lehmann Green's function for a single-particle operator index pair (a,b) ---
def green_ret_from_ops(E, Ueig, c_a, c_b_dag, w, beta, eta):
    """
    E: eigenvalues (length D), Ueig: columns are eigenvectors (basis->eig) from eigh
    c_a, c_b_dag: annihilation and creation matrices in the occupation basis
    Returns G^R_ab(ω) on the given grid.
    """
    D = len(E)
    Z = np.sum(np.exp(-beta * E))
    # transform operators into eigenbasis: O_eig = U† O U
    Udag = Ueig.conj().T
    C_a = Udag @ c_a @ Ueig
    C_bdag = Udag @ c_b_dag @ Ueig

    G = np.zeros_like(w, dtype=complex)
    ieta = 1j * eta
    boltz = np.exp(-beta * E)

    # general b≠a expression
    for m in range(D):
        for n in range(D):
            elem = C_a[m, n] * C_bdag[n, m]
            if elem == 0:
                continue
            weight = (boltz[m] + boltz[n]) / Z
            G += weight * elem / (w + (E[m] - E[n]) + ieta)
    return G

def spectra_dimer(beta, mu, eps1, eps2, U1, U2, t, eta, wmin, wmax, n_omega):
    dim = 16
    # operators in occupation basis
    c1u = annihilate_matrix(0, dim); c1d = annihilate_matrix(1, dim)
    c2u = annihilate_matrix(2, dim); c2d = annihilate_matrix(3, dim)
    c1u_dag = create_matrix(0, dim); c1d_dag = create_matrix(1, dim)
    c2u_dag = create_matrix(2, dim); c2d_dag = create_matrix(3, dim)

    # Hamiltonian and ED
    H = hamiltonian_dimer(eps1, eps2, U1, U2, mu, t)
    E, Ueig = LA.eigh(H)

    w = np.linspace(wmin, wmax, int(n_omega))

    # local Green's per spin
    GR_1u = green_ret_from_ops(E, Ueig, c1u, c1u_dag, w, beta, eta)
    GR_1d = green_ret_from_ops(E, Ueig, c1d, c1d_dag, w, beta, eta)
    GR_2u = green_ret_from_ops(E, Ueig, c2u, c2u_dag, w, beta, eta)
    GR_2d = green_ret_from_ops(E, Ueig, c2d, c2d_dag, w, beta, eta)

    # spectral functions
    A_1u = -(1/np.pi) * np.imag(GR_1u); A_1d = -(1/np.pi) * np.imag(GR_1d)
    A_2u = -(1/np.pi) * np.imag(GR_2u); A_2d = -(1/np.pi) * np.imag(GR_2d)
    A1_loc = A_1u + A_1d
    A2_loc = A_2u + A_2d
    A_tot = A1_loc + A2_loc

    # sum rules per spin and per site
    dw = (wmax - wmin) / (len(w) - 1)
    sumrules = {
        "A_1u": float(np.trapz(A_1u, dx=dw)),
        "A_1d": float(np.trapz(A_1d, dx=dw)),
        "A_2u": float(np.trapz(A_2u, dx=dw)),
        "A_2d": float(np.trapz(A_2d, dx=dw)),
    }

    # occupations from partition function
    boltz = np.exp(-beta * E); Z = float(np.sum(boltz))
    # number operators in occupation basis
    n0 = number_matrix(0, dim); n1 = number_matrix(1, dim); n2 = number_matrix(2, dim); n3 = number_matrix(3, dim)
    # transform to eigenbasis
    Udag = Ueig.conj().T
    n0_e = Udag @ n0 @ Ueig; n1_e = Udag @ n1 @ Ueig; n2_e = Udag @ n2 @ Ueig; n3_e = Udag @ n3 @ Ueig
    # diagonal expectations ⟨m|n|m⟩
    n1u_exp = np.real(np.diag(n0_e)); n1d_exp = np.real(np.diag(n1_e))
    n2u_exp = np.real(np.diag(n2_e)); n2d_exp = np.real(np.diag(n3_e))
    n1u = float(np.dot(boltz, n1u_exp) / Z)
    n1d = float(np.dot(boltz, n1d_exp) / Z)
    n2u = float(np.dot(boltz, n2u_exp) / Z)
    n2d = float(np.dot(boltz, n2d_exp) / Z)
    n_tot = n1u + n1d + n2u + n2d

    # occupations from A(ω)·f(ω)
    f = fermi(w, beta)
    n1_fromA = float(np.trapz(A1_loc * f, dx=dw))
    n2_fromA = float(np.trapz(A2_loc * f, dx=dw))
    n_fromA_tot = n1_fromA + n2_fromA

    return {
        "w": w,
        "A1_loc": A1_loc, "A2_loc": A2_loc, "A_tot": A_tot,
        "A_1u": A_1u, "A_1d": A_1d, "A_2u": A_2u, "A_2d": A_2d,
        "sumrules": sumrules,
        "E": E, "Z": Z,
        "n_therm": {"n1u": n1u, "n1d": n1d, "n2u": n2u, "n2d": n2d, "n_tot": n_tot},
        "n_fromA": {"n1": n1_fromA, "n2": n2_fromA, "n_tot": n_fromA_tot},
    }

def main():
    ap = argparse.ArgumentParser(description="Hubbard dimer ED + Lehmann spectral function")
    # uniform or site-resolved params
    ap.add_argument("--eps", type=float, default=None, help="Uniform on-site energy ε for both sites")
    ap.add_argument("--U", type=float, default=None, help="Uniform on-site Hubbard U for both sites")
    ap.add_argument("--eps1", type=float, default=None, help="Site-1 on-site energy ε1")
    ap.add_argument("--eps2", type=float, default=None, help="Site-2 on-site energy ε2")
    ap.add_argument("--U1", type=float, default=None, help="Site-1 U1")
    ap.add_argument("--U2", type=float, default=None, help="Site-2 U2")
    ap.add_argument("--t", type=float, required=True, help="Hopping t between sites")
    ap.add_argument("--mu", type=float, required=True, help="Chemical potential μ")
    ap.add_argument("--beta", type=float, required=True, help="Inverse temperature β")
    ap.add_argument("--eta", type=float, default=0.05, help="Broadening η")
    ap.add_argument("--wmin", type=float, default=-8.0, help="Min ω")
    ap.add_argument("--wmax", type=float, default=8.0, help="Max ω")
    ap.add_argument("--n-omega", type=int, default=3001, dest="n_omega", help="Number of ω points")
    ap.add_argument("--no-plot", action="store_true", help="Skip plotting")
    ap.add_argument("--save", type=str, default=None, help="Path to save figure")
    args = ap.parse_args()

    # resolve parameters
    eps1 = args.eps1 if args.eps1 is not None else (args.eps if args.eps is not None else 0.0)
    eps2 = args.eps2 if args.eps2 is not None else (args.eps if args.eps is not None else 0.0)
    U1 = args.U1 if args.U1 is not None else (args.U if args.U is not None else 0.0)
    U2 = args.U2 if args.U2 is not None else (args.U if args.U is not None else 0.0)

    data = spectra_dimer(args.beta, args.mu, eps1, eps2, U1, U2, args.t,
                         args.eta, args.wmin, args.wmax, args.n_omega)

    print("Params: beta=%.6g, mu=%.6g, eps1=%.6g, eps2=%.6g, U1=%.6g, U2=%.6g, t=%.6g, eta=%.6g"
          % (args.beta, args.mu, eps1, eps2, U1, U2, args.t, args.eta))
    print("Partition function Z=%.6f" % data["Z"])
    print("Sum rules per spin: A_1u=%.6f A_1d=%.6f A_2u=%.6f A_2d=%.6f"
          % (data["sumrules"]["A_1u"], data["sumrules"]["A_1d"], data["sumrules"]["A_2u"], data["sumrules"]["A_2d"]))
    print("Occupations (thermal): n1↑=%.6f n1↓=%.6f n2↑=%.6f n2↓=%.6f  n_tot=%.6f"
          % (data["n_therm"]["n1u"], data["n_therm"]["n1d"], data["n_therm"]["n2u"], data["n_therm"]["n2d"], data["n_therm"]["n_tot"]))
    print("Occupations from A·f:   n1=%.6f n2=%.6f n_tot=%.6f"
          % (data["n_fromA"]["n1"], data["n_fromA"]["n2"], data["n_fromA"]["n_tot"]))

    if not args.no_plot:
        w = data["w"]
        plt.figure(figsize=(7.8, 4.4))
        plt.plot(w, data["A1_loc"], label=r"$A_{11}^{\mathrm{loc}}(\omega)$")
        plt.plot(w, data["A2_loc"], linestyle="--", label=r"$A_{22}^{\mathrm{loc}}(\omega)$")
        plt.plot(w, data["A_tot"], linewidth=1.5, alpha=0.85, label=r"$A_{\mathrm{tot}}(\omega)$")
        plt.xlabel(r"$\omega$"); plt.ylabel(r"$A(\omega)$")
        plt.title("Hubbard dimer spectral functions")
        plt.legend(); plt.tight_layout()
        if args.save:
            plt.savefig(args.save, dpi=220, bbox_inches="tight")
        plt.show()

if __name__ == "__main__":
    main()
