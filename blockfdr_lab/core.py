"""Exact rational simulation of BLOCK: online k-boundary FDR control.

Implements, with fractions.Fraction arithmetic wherever the model is
discrete, the procedures of Zhang, Zhang, Zou & Ren, "Online generalized
boundary false discovery rate control under arbitrary dependence"
(arXiv:2612.28908):

* k-local tests from alpha allocations (eq. 3-4) under the common
  spending allocation (eq. 19): alpha_{i}^{k,J} = c_{rank(i;J)} with
  c_m = k*alpha*gamma_m, gamma a spending sequence;
* the boundary-closure certificate C_t(M) (eq. 6) by brute force over
  all intersection hypotheses;
* exact BLOCK (eq. 8) with the boundary-admission level beta_t (eq. 7)
  computed two independent ways: brute-force enumeration of historical
  intersections, and the O(k 2^k) rank DP of Theorem 2 / Algorithm 1
  (eq. 21-22, 34-35);
* the protected-set sufficient implementation (eq. 14-15, 18, 20),
  including the memory-decay variant (eq. 27-30, Proposition 5,
  Corollary 3) and exact feedback-enhanced admission (eq. 31-32,
  Proposition 6) by brute force;
* baselines: online closure without the boundary branch (OCP-style),
  plain alpha-spending (k-FWER), a constant level, and a stylised
  alpha-reward (alpha-investing-like) rule;
* exact probability propagation over discrete p-value models by
  state merging (independent streams, and streams conditional on a
  latent dependence scenario: comonotonic, antithetic, block-copy,
  cyclic-shift couplings of the null p-values);
* analytic pieces: Proposition 3 power lower bound, Proposition 4
  exact limiting-boundary law for k=1 uniform-prefix spending, and
  the tightness example for the Markov bound behind eq. (4).

Only the standard library is used.  Levels and discrete probabilities
are Fractions; continuous Monte Carlo (in the benchmark) uses floats
for p-values only.
"""
from __future__ import annotations

import copy
import itertools
import math
from fractions import Fraction
from typing import Callable, Iterable, Optional, Sequence

F = Fraction
NEG_INF = None  # sentinel for beta = -infinity (disabled branch)


# ----------------------------------------------------------------------
# Spending sequences: c_m = min(1, k*alpha*gamma_m), sum gamma <= 1.
# ----------------------------------------------------------------------
class Spending:
    """Common spending allocation (19): level of rank m is c_m."""

    def __init__(self, k: int, alpha: Fraction, gamma: Callable[[int], Fraction],
                 name: str):
        self.k = k
        self.alpha = alpha
        self._gamma = gamma
        self.name = name
        self._cache: dict[int, Fraction] = {}

    def gamma(self, m: int) -> Fraction:
        return self._gamma(m)

    def c(self, m: int) -> Fraction:
        """Testing level assigned to temporal rank m (m >= 1)."""
        if m < 1:
            raise ValueError("rank must be >= 1")
        if m not in self._cache:
            self._cache[m] = min(F(1), self.k * self.alpha * self._gamma(m))
        return self._cache[m]


def spending_telescoping(k: int, alpha: Fraction) -> Spending:
    """gamma_m = 1/(m(m+1)); sum gamma = 1 exactly."""
    return Spending(k, alpha, lambda m: F(1, m * (m + 1)), "telescoping")


def spending_geometric(k: int, alpha: Fraction) -> Spending:
    """gamma_m = 2^{-m}; sum gamma = 1."""
    return Spending(k, alpha, lambda m: F(1, 2 ** m), "geometric")


def spending_uniform_prefix(k: int, alpha: Fraction, m0: int) -> Spending:
    """gamma_m = 1/m0 for m <= m0, else 0 (paper's gamma^{[m0]})."""
    return Spending(k, alpha,
                    lambda m: F(1, m0) if m <= m0 else F(0),
                    f"uniform[{m0}]")


def spending_poly2_truncated(k: int, alpha: Fraction, m_max: int = 200) -> Spending:
    """gamma_m proportional to 1/m^2 on m<=m_max, normalised exactly.

    Rational surrogate of the paper's gamma_m^{(2)} = m^{-2}/zeta(2);
    the truncation is recorded in the name.
    """
    z = sum(F(1, m * m) for m in range(1, m_max + 1))
    return Spending(k, alpha,
                    lambda m: F(1, m * m) / z if m <= m_max else F(0),
                    f"poly2[{m_max}]")


def spending_explicit(k: int, alpha: Fraction, cs: Sequence[Fraction]) -> Spending:
    """Explicit c_1..c_n (then 0); used for the Appendix C.3 example."""
    table = list(cs)
    sp = Spending(k, alpha, lambda m: F(0), "explicit")
    sp.c = lambda m: table[m - 1] if 1 <= m <= len(table) else F(0)  # type: ignore
    return sp


# ----------------------------------------------------------------------
# Local tests, certificates, exact admission level (brute force).
# Indices are 0-based; p is the full history list p[0..t-1].
# ----------------------------------------------------------------------
def local_hits(p: Sequence, J: Sequence[int], sp: Spending) -> int:
    """Q(J) = #{j in J: p_j <= c_{rank(j;J)}} (rank by arrival order)."""
    return sum(1 for rank, j in enumerate(sorted(J), start=1)
               if p[j] <= sp.c(rank))


def local_test(p: Sequence, J: Sequence[int], sp: Spending) -> int:
    """phi_J^k in {0,1} from eq. (4)."""
    if len(J) < sp.k:
        return 0
    return 1 if local_hits(p, J, sp) >= sp.k else 0


def certificate(p: Sequence, M: Iterable[int], sp: Spending,
                verified_alt: frozenset = frozenset()) -> int:
    """C_t(M) (eq. 6), or feedback certificate C_t^F(M) (eq. 31).

    min over J with M subseteq J subseteq [t] (and J disjoint from the
    verified alternatives) of phi_J^k.  Brute force: 2^{t-|M|} sets.
    """
    M = frozenset(M)
    t = len(p)
    rest = [j for j in range(t) if j not in M]
    worst = 1
    for r in range(len(rest) + 1):
        for extra in itertools.combinations(rest, r):
            J = M | frozenset(extra)
            if J & verified_alt:
                continue
            if local_test(p, sorted(J), sp) == 0:
                return 0
    return worst


def exact_beta_bruteforce(p_hist: Sequence, m_minus: Sequence[int],
                          sp: Spending,
                          verified_alt: frozenset = frozenset()):
    """beta_t(M^- u {t}) by enumerating historical intersections.

    Lemma 3 characterisation: for I with M^- subseteq I subseteq [t-1]
    (I avoiding verified alternatives), Q(I) <= k-2 makes admission
    infeasible; Q(I) = k-1 constrains p_t <= c_{|I|+1}; Q(I) >= k is
    unconstrained.  Returns a Fraction level or NEG_INF (None).
    If M^- already contains a verified alternative, beta = 1.
    """
    k = sp.k
    m_minus = frozenset(m_minus)
    if m_minus & verified_alt:
        return F(1)
    t = len(p_hist)  # current index (0-based) is t, time is t+1
    rest = [j for j in range(t) if j not in m_minus]
    beta: Optional[Fraction] = None
    for r in range(len(rest) + 1):
        for extra in itertools.combinations(rest, r):
            I = m_minus | frozenset(extra)
            if I & verified_alt:
                continue
            q = local_hits(p_hist, sorted(I), sp)
            if q <= k - 2:
                return NEG_INF
            if q == k - 1:
                cand = sp.c(len(I) + 1)
                beta = cand if beta is None else min(beta, cand)
    # I = M^- itself has Q <= k-1, so beta is set unless feedback
    # removed every constraint (then admission is unconstrained).
    return F(1) if beta is None else beta


# ----------------------------------------------------------------------
# Boundary bookkeeping.
# A rejection record is (index, p, theta).  Weakness score for the
# memory-decay boundary is q_{j,t} = eta^{t-j} p_j; ordering by
# v_j = eta^{-j} p_j is time-invariant, and eta*B_{t-1}^eta equals
# eta^t * min_{boundary} v_j.  eta = 1 recovers the plain boundary.
# ----------------------------------------------------------------------
class BoundaryTracker:
    def __init__(self, k: int, eta: Fraction = F(1)):
        self.k = k
        self.eta = eta
        self.rejections: list[tuple[int, object, int]] = []
        self.topk: list[tuple[int, object, int]] = []  # k weakest so far
        self.changes = 0

    def _v(self, rec):
        j, p, _ = rec
        return p / (self.eta ** j) if self.eta != 1 else p

    def formed(self) -> bool:
        return len(self.rejections) >= self.k

    def boundary(self) -> list[tuple[int, object, int]]:
        """k least significant discoveries, weakest first.

        Ties broken in favour of the smaller index being *less*
        significant (paper Sec. 2.1): sort by (score desc, index asc).
        """
        return sorted(self.topk, key=lambda r: (self._v(r), -r[0]),
                      reverse=True)

    def floor_level(self, t: int):
        """Comparison level at time t (1-based): eta * B_{t-1}^eta.

        Equals eta^t * min v over the boundary; for eta=1 it is B_{t-1},
        the k-th largest rejected p-value.  None before formation.
        """
        if not self.formed():
            return None
        vmin = min(self._v(r) for r in self.topk)
        return (self.eta ** t) * vmin if self.eta != 1 else vmin

    def candidate_minus(self):
        """M^+ minus {t}: boundary without its most significant member
        (the k-th least significant; ties: largest index leaves)."""
        b = self.boundary()
        leave = b[-1]
        return [r for r in b if r is not leave], leave

    def add(self, rec) -> bool:
        """Register a rejection; return True if the boundary changed."""
        self.rejections.append(rec)
        if len(self.topk) < self.k:
            self.topk.append(rec)
            return len(self.topk) == self.k
        # weakest-k update: rec enters iff weaker than the current
        # most significant boundary member (score, then smaller index
        # counts as weaker).
        leave = self.boundary()[-1]
        enters = (self._v(rec) > self._v(leave)
                  or (self._v(rec) == self._v(leave) and rec[0] < leave[0]))
        if enters:
            self.topk.remove(leave)
            self.topk.append(rec)
            self.changes += 1
            return True
        return False


# ----------------------------------------------------------------------
# Procedures.  Common interface: level(t) -> level or NEG_INF before
# observing p_t (t 1-based); observe(t, p, theta) registers outcome.
# theta is only used for feedback / evaluation, never for decisions
# (except through the verified-alternative set under feedback).
# ----------------------------------------------------------------------
class _Base:
    name = "base"

    def __init__(self, k: int, alpha: Fraction, sp: Spending,
                 eta: Fraction = F(1)):
        self.k, self.alpha, self.sp, self.eta = k, alpha, sp, eta
        self.bt = BoundaryTracker(k, eta)
        self.history_p: list = []
        self.history_theta: list[int] = []
        self.levels: list = []
        self.formation_time: Optional[int] = None

    def clone(self):
        q = copy.copy(self)
        q.bt = copy.copy(self.bt)
        q.bt.rejections = list(self.bt.rejections)
        q.bt.topk = list(self.bt.topk)
        q.history_p = list(self.history_p)
        q.history_theta = list(self.history_theta)
        q.levels = list(self.levels)
        for attr in ("D", "L", "beta_log", "base_log"):
            if hasattr(self, attr):
                setattr(q, attr, copy.copy(getattr(self, attr)))
        return q

    def level(self, t: int):
        raise NotImplementedError

    def _register(self, t: int, p, theta: int, level) -> int:
        self.levels.append(level)
        self.history_p.append(p)
        self.history_theta.append(theta)
        delta = 1 if (level is not None and p <= level) else 0
        if delta:
            self.bt.add((t - 1, p, theta))
            if self.formation_time is None and self.bt.formed():
                self.formation_time = t
        return delta

    def observe(self, t: int, p, theta: int = 0) -> int:
        return self._register(t, p, theta, self.level(t))

    # -- evaluation helpers -------------------------------------------
    def boundary_error_now(self) -> bool:
        return (self.bt.formed()
                and all(theta == 0 for _, _, theta in self.bt.boundary()))

    def state_key(self):
        return (tuple((p, th) for _, p, th in self.bt.topk),
                len(self.bt.rejections))


class ExactBLOCK(_Base):
    """Exact BLOCK (8).  beta via Theorem 2 DP, or brute force when
    feedback is enabled (verified alternatives remove intersections).
    """

    name = "BLOCK-exact"

    def __init__(self, k, alpha, sp, eta=F(1), feedback_delay=None):
        super().__init__(k, alpha, sp, eta)
        self.feedback_delay = feedback_delay
        # L-table: (ell, frozenset S) -> max |I| or -1, S subseteq T.
        self.tracked: tuple[int, ...] = ()
        self.L: dict[tuple[int, frozenset], int] = {
            (ell, frozenset()): 0 for ell in range(k)}
        self.beta_log: list = []

    def verified_alt(self, t: int) -> frozenset:
        if self.feedback_delay is None:
            return frozenset()
        d = self.feedback_delay
        return frozenset(j for j in range(t - 1)
                         if j < t - 1 - d and self.history_theta[j] == 1)

    def _beta_dp(self, m_minus_idx: Sequence[int]):
        S = frozenset(m_minus_idx)
        if self.k > 1 and self.L.get((self.k - 2, S), -1) > -1:
            return NEG_INF
        r = self.L.get((self.k - 1, S), -1)
        if r < 0:
            return NEG_INF
        return self.sp.c(r + 1)

    def level(self, t: int):
        R = len(self.bt.rejections)
        if R < self.k - 1:
            lev = self.sp.c(t)  # warm-up w_t = c_t (compatible choice)
        elif R == self.k - 1:
            m_minus = [j for j, _, _ in self.bt.rejections]
            lev = self._beta(m_minus, t)
        else:
            minus, _ = self.bt.candidate_minus()
            beta = self._beta([j for j, _, _ in minus], t)
            floor = self.bt.floor_level(t)
            lev = floor if beta is None else max(floor, beta)
        return lev

    def _beta(self, m_minus, t):
        if self.feedback_delay is not None:
            return exact_beta_bruteforce(
                self.history_p, m_minus, self.sp, self.verified_alt(t))
        return self._beta_dp(m_minus)

    def observe(self, t: int, p, theta: int = 0) -> int:
        lev = self.level(t)
        delta = self._register(t, p, theta, lev)
        if self.feedback_delay is None:
            self._update_L(t, p, delta)
        return delta

    def _update_L(self, t: int, p, delta: int):
        # New tracked set T_t (Algorithm 1).
        if delta and len(self.bt.rejections) <= self.k:
            new_tracked = tuple(sorted(j for j, _, _ in self.bt.rejections))
        elif self.bt.formed():
            new_tracked = tuple(sorted(j for j, _, _ in self.bt.topk))
        else:
            new_tracked = tuple(sorted(j for j, _, _ in self.bt.rejections))
        old_L, k = self.L, self.k
        new_L: dict[tuple[int, frozenset], int] = {}
        # y_ell(S): S mandatory plus current index t-1 (eq. 34).
        def y(ell: int, S: frozenset) -> int:
            best = -1
            if ell >= 1:
                x = old_L.get((ell - 1, S), -1)
                if x > -1:
                    best = max(best, x + 1)
            x = old_L.get((ell, S), -1)
            if x > -1 and p > self.sp.c(x + 1):
                best = max(best, x + 1)
            return best
        for r in range(len(new_tracked) + 1):
            for S_tuple in itertools.combinations(new_tracked, r):
                S = frozenset(S_tuple)
                for ell in range(k):
                    if (t - 1) in S:
                        new_L[(ell, S)] = y(ell, S - {t - 1})
                    else:
                        new_L[(ell, S)] = max(old_L.get((ell, S), -1),
                                              y(ell, S))
        self.tracked = new_tracked
        self.L = new_L

    def state_key(self):
        if self.feedback_delay is not None:
            # Future feedback admission depends on the full history.
            return (super().state_key(),
                    tuple(self.history_p), tuple(self.history_theta))
        return (super().state_key(),
                tuple(sorted((ell, tuple(sorted(S)), v)
                             for (ell, S), v in self.L.items())),
                tuple((j, self.history_p[j]) for j in self.tracked))


class SufficientBLOCK(_Base):
    """Protected-set implementation (14)-(15)/(20); decay via (30)."""

    name = "BLOCK-sufficient"

    def __init__(self, k, alpha, sp, eta=F(1)):
        super().__init__(k, alpha, sp, eta)
        self.D: set[int] = set()  # protected rejections
        self.base_log: list = []

    def base_level(self, t: int) -> Fraction:
        if len(self.D) < self.k - 1:
            return self.sp.c(t)
        return self.sp.c(t - len(self.D) + self.k - 1)

    def level(self, t: int):
        a = self.base_level(t)
        if len(self.bt.rejections) < self.k:
            return a
        return max(self.bt.floor_level(t), a)

    def observe(self, t: int, p, theta: int = 0) -> int:
        a = self.base_level(t)
        lev = a if len(self.bt.rejections) < self.k else max(
            self.bt.floor_level(t), a)
        self.base_log.append(a)
        delta = self._register(t, p, theta, lev)
        if p <= a:
            self.D.add(t - 1)
        return delta

    def state_key(self):
        return (super().state_key(), len(self.D))


class OCPStyle(_Base):
    """Online closure without the boundary branch: level = base a_t.

    For k=1 this is the closed alpha-spending OCP of Fischer et al.;
    BLOCK additionally rejects below the established boundary.
    """

    name = "OCP-style"

    def __init__(self, k, alpha, sp):
        super().__init__(k, alpha, sp)
        self.D: set[int] = set()

    def level(self, t: int):
        if len(self.D) < self.k - 1:
            return self.sp.c(t)
        return self.sp.c(t - len(self.D) + self.k - 1)

    def observe(self, t: int, p, theta: int = 0) -> int:
        a = self.level(t)
        delta = self._register(t, p, theta, a)
        if p <= a:
            self.D.add(t - 1)
        return delta

    def state_key(self):
        return (super().state_key(), len(self.D))


class AlphaSpending(_Base):
    """Plain alpha-spending at level c_t (budget k*alpha: k-FWER)."""

    name = "alpha-spending"

    def level(self, t: int):
        return self.sp.c(t)


class ConstantLevel(_Base):
    name = "constant-alpha"

    def level(self, t: int):
        return self.alpha


class RewardInvesting(_Base):
    """Stylised alpha-reward rule: level grows with past rejections.

    level_t = min(cap, c_t + reward * R_{t-1}).  Not LORD++; it is the
    minimal mechanism by which early discoveries liberalise later
    levels, which the boundary criterion is designed to police.
    """

    name = "alpha-reward"

    def __init__(self, k, alpha, sp, reward=F(1, 20), cap=F(1, 2)):
        super().__init__(k, alpha, sp)
        self.reward, self.cap = reward, cap

    def level(self, t: int):
        return min(self.cap,
                   self.sp.c(t) + self.reward * len(self.bt.rejections))


# ----------------------------------------------------------------------
# Running paths and exact probability propagation.
# ----------------------------------------------------------------------
def run_path(proc: _Base, p: Sequence, theta: Optional[Sequence[int]] = None,
             check_certificate: bool = False) -> dict:
    """Feed one stream; return summary metrics."""
    theta = theta if theta is not None else [0] * len(p)
    ever_error = False
    cert_ok = True
    phi_null_ever = False
    for t, (pv, th) in enumerate(zip(p, theta), start=1):
        proc.observe(t, pv, th)
        if proc.boundary_error_now():
            ever_error = True
        if check_certificate and proc.bt.formed():
            M = [j for j, _, _ in proc.bt.boundary()]
            va = (proc.verified_alt(t + 1)
                  if isinstance(proc, ExactBLOCK) else frozenset())
            if certificate(proc.history_p, M, proc.sp, va) != 1:
                cert_ok = False
            nulls = [j for j in range(t) if proc.history_theta[j] == 0]
            if nulls and local_test(proc.history_p, nulls, proc.sp):
                phi_null_ever = True
    R = proc.bt.rejections
    tp = sum(1 for _, _, th in R if th == 1)
    v = len(R) - tp
    n_alt = sum(theta)
    return {
        "ever_error": ever_error,
        "final_error": proc.boundary_error_now(),
        "cert_ok": cert_ok,
        "phi_null_ever": phi_null_ever,
        "R": len(R), "TP": tp, "V": v, "n_alt": n_alt,
        "FDP": F(v, len(R)) if R else F(0),
        "power": F(tp, n_alt) if n_alt else F(0),
        "formation_time": proc.formation_time,
        "boundary_changes": proc.bt.changes,
        "B": proc.bt.floor_level(len(p) + 1) if proc.bt.formed() else None,
        "proc": proc,
    }


def exact_distribution(factory: Callable[[], _Base], T: int,
                       outcomes: Callable[[int], list]) -> dict:
    """Exact distribution of run metrics by state merging.

    outcomes(t) (t 1-based) returns [(theta, p, prob Fraction), ...].
    States are merged by (proc.state_key(), ever_error, TP, V, n_alt);
    probabilities stay exact Fractions.  Returns dict of exact
    expectations / probabilities plus the number of merged states.
    """
    # Integer-weight propagation: outcome probabilities at step t
    # share denominator D_t; state weights are integers and are
    # divided by prod D_t at the end.  Exact, but avoids Fraction
    # gcd work in the inner loop.
    states: dict = {}
    proc0 = factory()
    states[(proc0.state_key(), False, 0, 0, 0)] = [1, proc0, False, 0, 0, 0]
    max_states = 1
    denom_prod = 1
    for t in range(1, T + 1):
        outs = [(th, pv, w) for th, pv, w in outcomes(t) if w]
        D = 1
        for _, _, w in outs:
            D = D * w.denominator // math.gcd(D, w.denominator)
        denom_prod *= D
        iouts = [(th, pv, int(w * D)) for th, pv, w in outs]
        new: dict = {}
        for weight, proc, ever, tp, v, n_alt in states.values():
            # Collapse outcomes that cannot affect the future except
            # through theta: p above the current level is not
            # rejected, and p above c_1 is never a local hit at any
            # rank (c_m is nonincreasing), so its exact value is
            # irrelevant for every procedure here.  Representative
            # p=1 preserves all future decisions exactly.
            lev = proc.level(t)
            thresh = proc.sp.c(1)
            if lev is not None:
                thresh = max(thresh, lev)
            grouped: dict = {}
            for theta, pv, iw in iouts:
                if pv > thresh and thresh < 1:
                    key_o = (theta, None)
                    if key_o in grouped:
                        grouped[key_o][2] += iw
                    else:
                        grouped[key_o] = [theta, F(1), iw]
                else:
                    grouped[(theta, pv)] = [theta, pv, iw]
            for theta, pv, iw in grouped.values():
                q = proc.clone()
                delta = q.observe(t, pv, theta)
                ever2 = ever or q.boundary_error_now()
                tp2 = tp + (1 if delta and theta == 1 else 0)
                v2 = v + (1 if delta and theta == 0 else 0)
                na2 = n_alt + theta
                key = (q.state_key(), ever2, tp2, v2, na2)
                add = weight * iw
                if key in new:
                    new[key][0] += add
                else:
                    new[key] = [add, q, ever2, tp2, v2, na2]
        states = new
        max_states = max(max_states, len(states))
    # convert integer weights back to exact probabilities
    for entry in states.values():
        entry[0] = F(entry[0], denom_prod)
    agg = {"ever_error": F(0), "final_error": F(0), "E_R": F(0),
           "E_TP": F(0), "E_V": F(0), "E_FDP": F(0), "E_power": F(0),
           "P_formed": F(0), "E_B_given_formed": F(0),
           "states": max_states, "total_prob": F(0)}
    for prob, proc, ever, tp, v, n_alt in states.values():
        agg["total_prob"] += prob
        agg["ever_error"] += prob * ever
        agg["final_error"] += prob * proc.boundary_error_now()
        agg["E_R"] += prob * (tp + v)
        agg["E_TP"] += prob * tp
        agg["E_V"] += prob * v
        agg["E_FDP"] += prob * (F(v, tp + v) if tp + v else F(0))
        agg["E_power"] += prob * (F(tp, n_alt) if n_alt else F(0))
        if proc.bt.formed():
            agg["P_formed"] += prob
            agg["E_B_given_formed"] += prob * proc.bt.floor_level(T + 1)
    if agg["P_formed"]:
        agg["E_B_given_formed"] /= agg["P_formed"]
    return agg


# ----------------------------------------------------------------------
# Discrete p-value models.
# ----------------------------------------------------------------------
def grid_outcomes(G: int, pi1: Fraction):
    """Independent mixture on p in {1/G, ..., 1}.

    Null: uniform on the grid (super-uniform).  Alternative:
    P(p=j/G) proportional to (G+1-j)^2 (small p favoured).
    Returns outcomes(t) callable and the alt pmf list.
    """
    weights = [(G + 1 - j) ** 2 for j in range(1, G + 1)]
    tot = sum(weights)
    alt = [F(w, tot) for w in weights]

    def outcomes(t: int):
        out = []
        for j in range(1, G + 1):
            out.append((0, F(j, G), (1 - pi1) / G))
            out.append((1, F(j, G), pi1 * alt[j - 1]))
        return out
    return outcomes, alt


def alt_cdf_grid(alt: Sequence[Fraction], x: Fraction, G: int) -> Fraction:
    return sum(alt[j - 1] for j in range(1, G + 1) if F(j, G) <= x)


def dependent_null_scenarios(kind: str, T: int, G: int, shifts=None):
    """Latent scenarios for dependent null p-values on the grid.

    Returns [(weight Fraction, null_p list of Fractions), ...]; every
    scenario family has exactly uniform grid marginals per coordinate.
    kind: 'comonotonic' | 'antithetic' | 'block2' | 'block3' | 'cyclic'
    (cyclic needs shifts, a tuple of T ints mod G).
    """
    if kind == "comonotonic":
        return [(F(1, G), [F(u + 1, G)] * T) for u in range(G)]
    if kind == "antithetic":
        return [(F(1, G),
                 [F((u if t % 2 == 0 else G - 1 - u) + 1, G)
                  for t in range(T)]) for u in range(G)]
    if kind in ("block2", "block3"):
        b = int(kind[-1])
        nb = math.ceil(T / b)
        out = []
        for us in itertools.product(range(G), repeat=nb):
            out.append((F(1, G ** nb),
                        [F(us[t // b] + 1, G) for t in range(T)]))
        return out
    if kind == "cyclic":
        return [(F(1, G),
                 [F(((u + shifts[t]) % G) + 1, G) for t in range(T)])
                for u in range(G)]
    raise ValueError(kind)


def exact_under_dependence(factory, T: int, G: int, pi1: Fraction,
                           scenarios) -> dict:
    """Exact metrics when null p-values follow a latent scenario and
    alternatives (theta, alt p) are independent of everything."""
    _, alt = grid_outcomes(G, pi1)
    keys = ["ever_error", "final_error", "E_R", "E_TP", "E_V", "E_FDP",
            "E_power", "P_formed", "total_prob"]
    b_weighted = F(0)
    agg = {kkey: F(0) for kkey in keys}
    agg["states"] = 0
    for weight, null_p in scenarios:
        def outcomes(t: int, null_p=null_p):
            out = [(0, null_p[t - 1], 1 - pi1)]
            for j in range(1, G + 1):
                out.append((1, F(j, G), pi1 * alt[j - 1]))
            return out
        sub = exact_distribution(factory, T, outcomes)
        for kkey in keys:
            agg[kkey] += weight * sub[kkey]
        b_weighted += weight * sub["P_formed"] * sub["E_B_given_formed"]
        agg["states"] = max(agg["states"], sub["states"])
    agg["E_B_given_formed"] = (b_weighted / agg["P_formed"]
                               if agg["P_formed"] else F(0))
    return agg


# ----------------------------------------------------------------------
# Analytic pieces.
# ----------------------------------------------------------------------
def binom_pmf(n: int, q: Fraction, r: int) -> Fraction:
    return F(math.comb(n, r)) * q ** r * (1 - q) ** (n - r)


def prop3_power_bound(k: int, sp: Spending, m: int, G_of_x: Callable,
                      F_of_x: Callable, xs: Iterable[Fraction]) -> Fraction:
    """Proposition 3 (24): sup over grid x of F(x) P(Z_{m,x} >= k),
    Z ~ Binomial(m, G(h_m) - G(x)), h_m = min_{t<=m} c_t."""
    h_m = min(sp.c(t) for t in range(1, m + 1))
    best = F(0)
    for x in xs:
        if not (0 < x < h_m):
            continue
        q = G_of_x(h_m) - G_of_x(x)
        tail = sum(binom_pmf(m, q, r) for r in range(k, m + 1))
        best = max(best, F_of_x(x) * tail)
    return best


def prop4_boundary_cdf(x: Fraction, alpha: Fraction, m0: int,
                       G_of_x: Callable) -> Fraction:
    """Proposition 4 (25): P(B_inf <= x) = {(1-G(c))/(1-G(x))}^{m0},
    c = alpha/m0, for 0 <= x <= c (k=1 uniform-prefix spending)."""
    c = alpha / m0
    if x < 0:
        return F(0)
    if x >= c:
        return F(1)
    return ((1 - G_of_x(c)) / (1 - G_of_x(x))) ** m0


def local_test_tightness(J_size: int, k: int, alpha: Fraction) -> Fraction:
    """Tightness of Markov bound for (4) with equal allocations
    c = k*alpha/|J|: choose a uniform k-subset to be the hits with
    probability alpha, else no hits.  Marginal hit prob is exactly c
    and P(phi_J=1) = alpha.  Returns that probability, computed by
    enumerating the construction."""
    # outcomes: (prob, hit set)
    outcomes = [(1 - alpha, frozenset())]
    subsets = list(itertools.combinations(range(J_size), k))
    for S in subsets:
        outcomes.append((alpha / len(subsets), frozenset(S)))
    marg = [sum(w for w, S in outcomes if j in S) for j in range(J_size)]
    assert all(mg == k * alpha / J_size for mg in marg)
    return sum(w for w, S in outcomes if len(S) >= k)
