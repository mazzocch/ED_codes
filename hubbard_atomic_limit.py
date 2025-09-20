#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Exact diagonalization of the single-site Hubbard model (atomic limit).

Builds the retarded Green's function via the finite-T Lehmann representation:
    G^R_sigma(ω) = (1/Z) Σ_{mn} (e^{-βE_m}+e^{-βE_n}) |<m|c_sigma|n>|^2 / (ω + E_m - E_n + iη)
and the spectral function:
    A_sigma(ω) = -(1/π) Im G^R_sigma(ω)

Hamiltonian:
    H = (ε - μ)(n_↑ + n_↓) + U n_↑ n_↓

Usage:
    python hubbard_atomic_limit.py --beta 40 --mu 2.0 --eps 0.0 --U 4.0 --eta 0.05 --wmin -8 --wmax 8 --n-omega 4001 --save fig.png

If --no-plot is given, only text diagnostics are printed.
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt

def fermi(w, beta): 
    return 1.0 / (np.exp(beta * w) + 1.0)

def hubbard_atomic_spectrum(beta: float, mu: float, eps: float, U: float,
                            eta: float = 0.02, wmin: float = -6.0, wmax: float = 6.0, n_omega: int = 2001):
    # Basis: |0>, |↑>, |↓>, |↑↓>
    E0 = 0.0
    E_up = eps - mu
    E_dn = eps - mu
    E_d = 2*(eps - mu) + U
    E = np.array([E0, E_up, E_dn, E_d], dtype=float)

    # Fermionic annihilation operators in ordered basis (|0>, |↑>, |↓>, |↑↓>)
    c_up = np.array([
        [0, 1, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 1],
        [0, 0, 0, 0]
    ], dtype=complex)
    # c_↓ with sign from fermionic ordering: |↑↓> = c_↑^† c_↓^† |0>
    c_dn = np.array([
        [0, 0, 1, 0],
        [0, 0, 0, -1],
        [0, 0, 0, 0],
        [0, 0, 0, 0]
    ], dtype=complex)

    boltz = np.exp(-beta * E)
    Z = np.sum(boltz)

    n_vals = np.array([0, 1, 1, 2], dtype=float)
    n_avg = np.dot(n_vals, boltz) / Z


    w = np.linspace(wmin, wmax, int(n_omega))
    ieta = 1j * float(eta)

    def GR_from_op(c_op):
        # Lehmann sum
        G = np.zeros_like(w, dtype=complex)
        M = np.abs(c_op)**2  # |<m|c|n>|^2
        for m in range(4):
            for n in range(4):
                if M[m, n] == 0:
                    continue
                weight = (boltz[m] + boltz[n]) / Z * M[m, n]
                G += weight / (w + (E[m] - E[n]) + ieta)
        return G

    GR_up = GR_from_op(c_up)
    GR_dn = GR_from_op(c_dn)

    A_up = -(1/np.pi) * np.imag(GR_up)
    A_dn = -(1/np.pi) * np.imag(GR_dn)

    dw = (wmax - wmin) / (len(w) - 1)
    sumrule_up = float(np.trapz(A_up, dx=dw))
    sumrule_dn = float(np.trapz(A_dn, dx=dw))

    f_FD = fermi(w, beta)
    n_up = np.trapz(A_up * f_FD, dx=dw)
    n_dn = np.trapz(A_dn * f_FD, dx=dw)
    n_avg_from_G = n_up + n_dn

    poles = np.array([eps - mu, eps - mu + U], dtype=float)
    # Finite-T residues per spin for the two poles
    r1 = (np.exp(-beta*E0) + np.exp(-beta*E_up)) / Z
    r2 = (np.exp(-beta*E_dn) + np.exp(-beta*E_d)) / Z
    residues = np.array([float(r1), float(r2)], dtype=float)

    return {
        "w": w,
        "GR_up": GR_up, "GR_dn": GR_dn,
        "A_up": A_up, "A_dn": A_dn,
        "sumrule_up": sumrule_up, "sumrule_dn": sumrule_dn,
        "poles": poles, "residues": residues,
        "E": E, "Z": float(Z), "n_avg": float(n_avg), "n_avg_from_G": float(n_avg_from_G)
    }

def main():
    p = argparse.ArgumentParser(description="Single-site Hubbard: ED + Lehmann spectral function")
    p.add_argument("--beta", type=float, required=True, help="Inverse temperature β")
    p.add_argument("--mu", type=float, required=True, help="Chemical potential μ")
    p.add_argument("--eps", type=float, required=True, help="On-site energy ε")
    p.add_argument("--U", type=float, required=True, help="On-site Hubbard U")
    p.add_argument("--eta", type=float, default=0.05, help="Broadening η")
    p.add_argument("--wmin", type=float, default=-8.0, help="Min ω")
    p.add_argument("--wmax", type=float, default=8.0, help="Max ω")
    p.add_argument("--n-omega", type=int, default=3001, dest="n_omega", help="Number of ω points")
    p.add_argument("--no-plot", action="store_true", help="Skip plotting")
    p.add_argument("--save", type=str, default=None, help="Path to save figure (e.g. fig.png)")
    args = p.parse_args()

    data = hubbard_atomic_spectrum(args.beta, args.mu, args.eps, args.U,
                                   args.eta, args.wmin, args.wmax, args.n_omega)

    print("Parameters: beta=%.6g, mu=%.6g, eps=%.6g, U=%.6g, eta=%.6g" % (args.beta, args.mu, args.eps, args.U, args.eta))
    print("Partition function Z=%.6f" % data["Z"])
    print("Sum rules per spin: ∫A_up dω=%.6f, ∫A_dn dω=%.6f" % (data["sumrule_up"], data["sumrule_dn"]))
    print("Poles at ω = eps - mu = %.6f and ω = eps - mu + U = %.6f" % tuple(data["poles"]))
    print("Finite-T residues per spin: r1=%.6f, r2=%.6f" % tuple(data["residues"]))
    print("Particle number: n=%.6f" % data["n_avg"])
    print("Particle number from G: n=%.6f" % data["n_avg_from_G"])

    if not args.no_plot:
        w = data["w"]
        A_up = data["A_up"]
        A_dn = data["A_dn"]
        A_tot = A_up + A_dn

        plt.figure(figsize=(7.2, 4.2))
        plt.plot(w, A_up, label=r"$A_\uparrow(\omega)$")
        plt.plot(w, A_dn, linestyle="--", label=r"$A_\downarrow(\omega)$")
        plt.plot(w, A_tot, linewidth=1.5, alpha=0.8, label=r"$A_{\mathrm{tot}}(\omega)$")
        for pole in data["poles"]:
            plt.axvline(pole, linewidth=1, alpha=0.5)
        plt.xlabel(r"$\omega$")
        plt.ylabel(r"$A(\omega)$")
        plt.title("Single-site Hubbard spectral function (atomic limit)")
        plt.legend()
        plt.tight_layout()
        if args.save is not None:
            plt.savefig(args.save, dpi=200, bbox_inches="tight")
        plt.show()

if __name__ == "__main__":
    main()
