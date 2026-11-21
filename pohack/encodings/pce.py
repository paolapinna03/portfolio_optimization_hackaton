"""Pauli Correlation Encoding (PCE) for the portfolio problem.

Idea (Sciorilli et al., Nat. Commun. 2025; Soloviev & Krompiec for portfolios): asset i is not
a qubit but a k-body Pauli correlator Pi_i on a few qubits, e.g. X0 X3 X7. The circuit is
trained so that the relaxed portfolio

    t_i  = tanh(alpha * <Pi_i>)  in (-1, 1),     x~_i = (1 + t_i) / 2  in (0, 1)

minimises a classical loss; the final portfolio is read from the signs / ranking of <Pi_i>.
With k = 3 and the strings {X X X, Y Y Y, Z Z Z} on every triple of qubits,
3 * C(nq, 3) >= n assets fit on nq qubits: 6 qubits for n=50, 14 for n=1000, 20 for 3420.

Loss (all classical, from the measured correlators; never builds Sigma):
    f(x~)                         official objective with the factor form, O(n*m)
  + lam_card * (sum x~ - K)^2
  + lam_budget * relu((price.x~ - budget)/p_med)^2      hinge: only violations cost
  + lam_sector * sum_s relu(count_s(x~) - cap)^2
  + regulariser  beta * nu * [mean(t_i^2)]^2            (Sciorilli et al.: keeps the
                                                         correlators away from saturation)
Everything is divided by the instance's swap scale so the loss is O(1) for every n.

Simulator: exact numpy statevector (noise free), little-endian (bit q of the index = qubit q),
analytic gradients with the adjoint method, so one gradient costs ~3 circuit evaluations.
Ansatz: brickwork of RY, RZ layers and CZ entanglers.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from ..core import Q as Q_RISK, coeffs


# ------------------------------------------------------------------ encoding
def n_qubits_for(n: int, k: int = 3) -> int:
    nq = k
    while 3 * math.comb(nq, k) < n:
        nq += 1
    return nq


def pauli_strings(n: int, nq: int, k: int = 3):
    """First n strings of the family {P^{(x)k} on qubit subset S : |S| = k, P in X, Y, Z}.
    Returns list of (label, qubits) e.g. ('XXX', (0, 1, 2)). Ordered so that consecutive
    assets use different Pauli types (X, Y, Z alternate)."""
    out = []
    for S in itertools.combinations(range(nq), k):
        for P in "XYZ":
            out.append((P * k, S))
    if len(out) < n:
        raise ValueError(f"{nq} qubits encode at most {len(out)} assets")
    return out[:n]


def string_label(label, qubits, nq):
    """Qiskit-style little-endian label, e.g. ('XXX', (0,1,3)) on 5 qubits -> 'IXIXX'."""
    s = ["I"] * nq
    for p, q in zip(label, qubits):
        s[nq - 1 - q] = p
    return "".join(s)


class PauliTable:
    """Precomputed masks so that <psi|P|psi> and P|psi> are vectorised numpy ops."""

    def __init__(self, strings, nq):
        self.nq = nq
        dim = 2 ** nq
        idx = np.arange(dim)
        self.mx = np.zeros(len(strings), dtype=np.int64)
        self.phase = np.zeros(len(strings), dtype=complex)
        signs = np.empty((len(strings), dim), dtype=np.int8)
        for a, (label, qubits) in enumerate(strings):
            mx = mz = ny = 0
            for p, q in zip(label, qubits):
                if p in "XY":
                    mx |= 1 << q
                if p in "ZY":
                    mz |= 1 << q
                ny += p == "Y"
            self.mx[a] = mx
            self.phase[a] = 1j ** ny            # P = i^nY X^mx Z^mz
            pc = np.zeros(dim, dtype=np.int64)
            m = idx & mz
            while m.any():                      # popcount parity
                pc ^= m & 1
                m >>= 1
            signs[a] = 1 - 2 * pc
        self.signs = signs
        self.idx = idx

    def expvals(self, psi):
        """<psi|P_a|psi> for all strings (real)."""
        out = np.empty(len(self.mx))
        for a in range(len(self.mx)):
            # P|j> = phase * sign(j) |j ^ mx>  ->  <psi|P|psi> = phase * sum_j conj(psi[j^mx]) sign(j) psi[j]
            s = np.vdot(psi[self.idx ^ self.mx[a]], self.signs[a] * psi)
            out[a] = (self.phase[a] * s).real
        return out

    def apply_sum(self, g, psi):
        """(sum_a g_a P_a) |psi>."""
        out = np.zeros_like(psi)
        for a in range(len(self.mx)):
            if g[a] != 0.0:
                # (P psi)[j ^ mx] = phase * sign(j) * psi[j]
                out[self.idx ^ self.mx[a]] += g[a] * self.phase[a] * self.signs[a] * psi
        return out


# ------------------------------------------------------------------ circuit
class Ansatz:
    """|0..0> -> [RY(all) RZ(all) CZ-brickwork] x layers -> RY(all)."""

    def __init__(self, nq, layers):
        self.nq, self.layers = nq, layers
        ops = []  # ('ry'|'rz', qubit, param index) or ('cz', mask)
        p = 0
        dim = 2 ** nq
        idx = np.arange(dim)
        for layer in range(layers):
            for q in range(nq):
                ops.append(("ry", q, p)); p += 1
            for q in range(nq):
                ops.append(("rz", q, p)); p += 1
            start = layer % 2
            for q in range(start, nq - 1, 2):
                both = ((idx >> q) & 1) & ((idx >> (q + 1)) & 1)
                ops.append(("cz", 1 - 2 * both.astype(np.int8)))
            if nq > 2 and start == 1:          # close the ring every other layer
                both = ((idx >> (nq - 1)) & 1) & (idx & 1)
                ops.append(("cz", 1 - 2 * both.astype(np.int8)))
        for q in range(nq):
            ops.append(("ry", q, p)); p += 1
        self.ops, self.n_params = ops, p

    @staticmethod
    def _rot(psi, nq, q, kind, theta):
        v = psi.reshape(2 ** (nq - q - 1), 2, 2 ** q)
        c, s = math.cos(theta / 2), math.sin(theta / 2)
        a0, a1 = v[:, 0, :].copy(), v[:, 1, :].copy()
        if kind == "ry":
            v[:, 0, :] = c * a0 - s * a1
            v[:, 1, :] = s * a0 + c * a1
        else:  # rz = diag(e^{-i t/2}, e^{i t/2})
            v[:, 0, :] = (c - 1j * s) * a0
            v[:, 1, :] = (c + 1j * s) * a1
        return psi

    @staticmethod
    def _pauli(psi, nq, q, kind):
        """Return P|psi> for P = Y (ry generator) or Z (rz generator) on qubit q (copy)."""
        out = psi.copy()
        v = out.reshape(2 ** (nq - q - 1), 2, 2 ** q)
        if kind == "ry":
            a0, a1 = v[:, 0, :].copy(), v[:, 1, :].copy()
            v[:, 0, :] = -1j * a1
            v[:, 1, :] = 1j * a0
        else:
            v[:, 1, :] *= -1
        return out

    def state(self, theta):
        psi = np.zeros(2 ** self.nq, dtype=complex)
        psi[0] = 1.0
        for op in self.ops:
            if op[0] == "cz":
                psi *= op[1]
            else:
                self._rot(psi, self.nq, op[1], op[0], theta[op[2]])
        return psi

    def grad(self, theta, psi, lam):
        """Adjoint gradient of <psi|O|psi> given psi = U|0> and lam = O|psi>."""
        g = np.zeros(self.n_params)
        psi, lam = psi.copy(), lam.copy()
        for op in reversed(self.ops):
            if op[0] == "cz":
                psi *= op[1]; lam *= op[1]
                continue
            kind, q, p = op
            # dE/dtheta = Im <lam| P |psi>  for gate exp(-i theta P / 2)
            g[p] = 2 * 0.5 * np.vdot(lam, self._pauli(psi, self.nq, q, kind)).imag
            self._rot(psi, self.nq, q, kind, -theta[p])
            self._rot(lam, self.nq, q, kind, -theta[p])
        return g


# ------------------------------------------------------------------ loss
class PCELoss:
    def __init__(self, inst, nq=None, k=3, layers=None, q=Q_RISK, lam_card=3.0, lam_budget=3.0,
                 lam_sector=3.0, beta=0.5, alpha=None, scale=None):
        from .ising import swap_scale
        self.inst, self.k = inst, k
        self.nq = nq or n_qubits_for(inst.n, k)
        self.strings = pauli_strings(inst.n, self.nq, k)
        self.table = PauliTable(self.strings, self.nq)
        self.ansatz = Ansatz(self.nq, layers or max(2, self.nq))
        self.a, self.b = coeffs(inst, q)
        self.scale = scale or swap_scale(inst, q)
        self.lam_card, self.lam_budget, self.lam_sector = lam_card, lam_budget, lam_sector
        # Sciorilli et al.: alpha ~ 1.5 * nq^(k/2) makes tanh(alpha <Pi>) close to +-1 for
        # typical correlator magnitudes ~ nq^(-k/2); nu normalises the regulariser.
        self.alpha = alpha or 1.5 * self.nq ** (k / 2)
        self.beta = beta
        self.p_med = float(np.median(inst.price))
        self.sec_onehot = np.eye(inst.n_sectors)[inst.sector]           # (n, S)

    # f and its gradient w.r.t. x~ (vector of length n)
    def classical(self, xt):
        inst, a, b = self.inst, self.a, self.b
        y = inst.B.T @ xt
        f = a * (y @ y + inst.d @ xt) - b * inst.mu @ xt
        gf = a * (2 * inst.B @ y + inst.d) - b * inst.mu
        L, gL = f / self.scale, gf / self.scale
        # cardinality
        r = xt.sum() - inst.K
        L += self.lam_card * r * r
        gL += self.lam_card * 2 * r
        # budget hinge
        v = (inst.price @ xt - inst.budget) / self.p_med
        if v > 0:
            L += self.lam_budget * v * v
            gL += self.lam_budget * 2 * v * inst.price / self.p_med
        # sector hinge
        if inst.sector_cap < inst.K:
            cnt = self.sec_onehot.T @ xt
            over = np.maximum(cnt - inst.sector_cap, 0.0)
            L += self.lam_sector * (over @ over)
            gL += self.lam_sector * 2 * self.sec_onehot @ over
        return L, gL

    def loss_t(self, t):
        """Loss as a function of t = tanh(alpha <Pi>) in (-1, 1)^n, and dL/dt.
        Shared by the circuit and by the no-circuit ablation (pce_free)."""
        xt = (1 + t) / 2
        L, gx = self.classical(xt)
        # regulariser beta * nu * mean(t^2)^2, nu = 1 (loss already O(1) after scaling)
        m2 = (t * t).mean()
        L += self.beta * m2 * m2
        dt = gx / 2 + self.beta * 2 * m2 * 2 * t / len(t)
        return L, dt

    def __call__(self, theta, need_grad=True):
        psi = self.ansatz.state(theta)
        ev = self.table.expvals(psi)
        t = np.tanh(self.alpha * ev)
        L, dt = self.loss_t(t)
        if not need_grad:
            return L
        dev = dt * self.alpha * (1 - t * t)                 # dL/d<Pi_a>
        lam = self.table.apply_sum(dev, psi)                # O|psi> with O = sum_a dev_a Pi_a
        return L, self.ansatz.grad(theta, psi, lam)

    def correlators(self, theta):
        return self.table.expvals(self.ansatz.state(theta))


# ------------------------------------------------------------------ decoding
def decode_topk(ev, K):
    """Exactly K assets: the K largest correlators (cardinality exact by construction)."""
    x = np.zeros(len(ev), dtype=int)
    x[np.argsort(-ev)[:K]] = 1
    return x


def decode_feasible(ev, inst):
    """Constraint-aware readout: walk the assets from the strongest correlator down and keep
    one only if the portfolio can still be completed within budget and sector caps.
    Uses only the circuit's ranking and the constraint data (never the objective), so it is
    a readout rule, not an optimiser. Falls back to plain top-K if it gets stuck."""
    K, cap = inst.K, inst.sector_cap
    x = np.zeros(inst.n, dtype=int)
    counts = np.zeros(inst.n_sectors, dtype=int)
    spent = 0.0
    order = np.argsort(-np.asarray(ev))
    price_sorted = np.sort(inst.price)
    for i in order:
        if x.sum() == K:
            break
        if counts[inst.sector[i]] >= cap:
            continue
        need_after = K - x.sum() - 1
        # cheapest possible completion (lower bound, ignores which assets are already taken)
        if spent + inst.price[i] + price_sorted[:need_after].sum() > inst.budget + 1e-9:
            continue
        x[i] = 1
        counts[inst.sector[i]] += 1
        spent += inst.price[i]
    if x.sum() != K:
        return decode_topk(ev, K)
    return x


def decode_sign(ev):
    """Plain PCE rule x_i = 1 if <Pi_i> > 0 (cardinality not guaranteed)."""
    return (np.asarray(ev) > 0).astype(int)
