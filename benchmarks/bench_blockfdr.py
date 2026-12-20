"""Benchmark: 15 tables for blockfdr-lab (arXiv:2612.28908).

Exact tables use Fraction arithmetic on discrete p-value grids;
long-run tables use seeded Monte Carlo with the paper's Gaussian
model (Sec. 4: alpha=0.1, pi1=0.3, mu_c=3, T=1000) and are labelled
as Monte Carlo.  Run: python3 benchmarks/bench_blockfdr.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import random
import statistics
import time
from fractions import Fraction as F

from blockfdr_lab.core import (
    AlphaSpending, ConstantLevel, ExactBLOCK, OCPStyle, RewardInvesting,
    SufficientBLOCK, alt_cdf_grid, certificate, dependent_null_scenarios,
    exact_beta_bruteforce, exact_distribution, exact_under_dependence,
    grid_outcomes, local_test_tightness, prop3_power_bound,
    prop4_boundary_cdf, run_path, spending_explicit, spending_geometric,
    spending_poly2_truncated, spending_telescoping, spending_uniform_prefix,
)

ALPHA = F(1, 5)
_cache = {}


def exact(factory, T, G=20, pi1=F(3, 10), tag=""):
    key = (tag, T, G, pi1)
    if key not in _cache:
        out, _ = grid_outcomes(G, pi1)
        _cache[key] = exact_distribution(factory, T, out)
    return _cache[key]


def row(name, agg):
    print(f"  {name:<28} ever={float(agg['ever_error']):.4f} "
          f"final={float(agg['final_error']):.4f} "
          f"E[R]={float(agg['E_R']):.3f} power={float(agg['E_power']):.4f} "
          f"FDP={float(agg['E_FDP']):.4f} formed={float(agg['P_formed']):.3f} "
          f"B={float(agg['E_B_given_formed']):.4f}")


def gauss_stream(rng, T, pi1=0.3, mu=3.0):
    p, th = [], []
    for _ in range(T):
        if rng.random() < pi1:
            th.append(1)
            x = mu + rng.gauss(0, 1)
        else:
            th.append(0)
            x = rng.gauss(0, 1)
        p.append(0.5 * math.erfc(x / math.sqrt(2)))
    return p, th


def mc(factory, T=1000, reps=150, seed=42):
    rng = random.Random(seed)
    ever = fin = pow_ = fdp = R = B = changes = 0.0
    formed = 0
    for _ in range(reps):
        p, th = gauss_stream(rng, T)
        res = run_path(factory(), p, th)
        ever += res["ever_error"]; fin += res["final_error"]
        pow_ += float(res["power"]); fdp += float(res["FDP"])
        R += res["R"]; changes += res["boundary_changes"]
        if res["B"] is not None:
            B += float(res["B"]); formed += 1
    return (ever / reps, fin / reps, pow_ / reps, fdp / reps, R / reps,
            B / max(formed, 1), changes / reps)


def mc_row(name, vals):
    print(f"  {name:<28} ever={vals[0]:.3f} final={vals[1]:.3f} "
          f"power={vals[2]:.3f} FDP={vals[3]:.3f} E[R]={vals[4]:.1f} "
          f"B={vals[5]:.5f} changes={vals[6]:.2f}")


def main():
    t_start = time.time()
    print("== Table 1: spending levels c_m (alpha=1/5) and local-test "
          "tightness ==")
    for k in (1, 2, 5):
        for name, sp in (("telescoping", spending_telescoping(k, ALPHA)),
                         ("geometric", spending_geometric(k, ALPHA)),
                         ("uniform[3]", spending_uniform_prefix(k, ALPHA, 3)),
                         ("poly2[200]", spending_poly2_truncated(k, ALPHA))):
            print(f"  k={k} {name:<12} c1..c6 = "
                  + " ".join(f"{float(sp.c(m)):.4f}" for m in range(1, 7))
                  + f"  sum={float(sum(sp.c(m) for m in range(1, 500))):.4f}"
                  + f" (budget {float(k * ALPHA):.2f})")
    for J, k in ((5, 1), (6, 2), (7, 3), (10, 2)):
        print(f"  tightness |J|={J} k={k}: P(phi_J=1) = "
              f"{local_test_tightness(J, k, ALPHA)} = alpha exactly")

    print("\n== Table 2: Appendix C.3 example; beta vs sufficient level; "
          "certificate invariant ==")
    sp = spending_explicit(2, F(1, 20),
                           [F(4, 100), F(3, 100), F(2, 100), F(1, 100)])
    p = [F(5, 1000), F(35, 1000), F(18, 1000), F(25, 1000)]
    for cls in (ExactBLOCK, SufficientBLOCK):
        res = run_path(cls(2, F(1, 20), sp), p)
        print(f"  {cls.name:<18} levels="
              f"{[str(x) for x in res['proc'].levels]} R={res['R']}")
    rng = random.Random(4)
    for k in (2, 3):
        spk = spending_telescoping(k, F(2, 5))
        divergent = gap_steps = steps = 0
        max_gap = 0.0
        cert_bad = cert_total = 0
        for stream in range(2000):
            p = [rng.random() for _ in range(15)]
            theta = [rng.randint(0, 1) for _ in range(15)]
            ex = ExactBLOCK(k, F(2, 5), spk)
            su = SufficientBLOCK(k, F(2, 5), spk)
            for t, pv in enumerate(p, start=1):
                le, ls = ex.level(t), su.level(t)
                steps += 1
                if le is not None and ls is not None and float(le) > float(ls):
                    gap_steps += 1
                    max_gap = max(max_gap, float(le) - float(ls))
                de = ex.observe(t, pv, theta[t - 1])
                ds = su.observe(t, pv, theta[t - 1])
                if stream < 100 and ex.bt.formed():
                    cert_total += 1
                    M = [j for j, _, _ in ex.bt.boundary()]
                    if certificate(ex.history_p, M, spk) != 1:
                        cert_bad += 1
                if de != ds:
                    divergent += 1
                    break
        print(f"  k={k} alpha=2/5 telescoping, 2000 continuous streams "
              f"T=15: divergent decisions {divergent}, level-gap steps "
              f"{gap_steps}/{steps}, max gap {max_gap:.4f}; certificate "
              f"failures {cert_bad}/{cert_total} (first 100 streams)")

    print("\n== Table 3: exact procedures, k=1 (alpha=1/5, grid G=20, "
          "pi1=3/10, T=8, uniform[3]) ==")
    sp = spending_uniform_prefix(1, ALPHA, 3)
    for name, fac in (
            ("BLOCK-exact", lambda: ExactBLOCK(1, ALPHA, sp)),
            ("BLOCK-sufficient", lambda: SufficientBLOCK(1, ALPHA, sp)),
            ("OCP-style", lambda: OCPStyle(1, ALPHA, sp)),
            ("alpha-spending", lambda: AlphaSpending(1, ALPHA, sp)),
            ("constant-alpha", lambda: ConstantLevel(1, ALPHA, sp)),
            ("alpha-reward", lambda: RewardInvesting(1, ALPHA, sp))):
        row(name, exact(fac, 8, tag=f"t3-{name}"))

    print("\n== Table 4: exact procedures, k=2 (T=7, uniform[3]) ==")
    sp2 = spending_uniform_prefix(2, ALPHA, 3)
    for name, fac in (
            ("BLOCK-exact", lambda: ExactBLOCK(2, ALPHA, sp2)),
            ("BLOCK-sufficient", lambda: SufficientBLOCK(2, ALPHA, sp2)),
            ("OCP-style", lambda: OCPStyle(2, ALPHA, sp2)),
            ("alpha-spending", lambda: AlphaSpending(2, ALPHA, sp2)),
            ("constant-alpha", lambda: ConstantLevel(2, ALPHA, sp2)),
            ("alpha-reward", lambda: RewardInvesting(2, ALPHA, sp2))):
        row(name, exact(fac, 7, tag=f"t4-{name}"))

    print("\n== Table 5: effect of k, exact (T=7, pi1=3/10) ==")
    for spname, spfun in (("telescoping", spending_telescoping),
                          ("uniform[3]", lambda k, a: spending_uniform_prefix(k, a, 3))):
        for k in (1, 2, 3):
            spk = spfun(k, ALPHA)
            row(f"{spname} k={k}",
                exact(lambda k=k, spk=spk: SufficientBLOCK(k, ALPHA, spk),
                      7, tag=f"t5-{spname}-{k}"))

    print("\n== Table 6: global null under dependence, exact "
          "(G=20, T=8, uniform[3], alpha=1/5) ==")
    out0, _ = grid_outcomes(20, F(0))
    for k in (1, 2):
        spk = spending_uniform_prefix(k, ALPHA, 3)
        agg = exact_distribution(lambda k=k, spk=spk: SufficientBLOCK(k, ALPHA, spk), 8, out0)
        row(f"BLOCK k={k} independent", agg)
        for kind in ("comonotonic", "antithetic", "block2"):
            scen = dependent_null_scenarios(kind, 8, 20)
            ever = ER = formed = F(0)
            for w, nullp in scen:
                res = run_path(SufficientBLOCK(k, ALPHA, spk), nullp, [0] * 8)
                ever += w * res["ever_error"]
                ER += w * res["R"]
                formed += w * (res["formation_time"] is not None)
            print(f"  BLOCK k={k} {kind:<22} ever={float(ever):.4f} "
                  f"E[R]={float(ER):.3f} formed={float(formed):.3f}")
    for name, fac in (("constant k=1", lambda sp: ConstantLevel(1, ALPHA, sp)),
                      ("reward k=1", lambda sp: RewardInvesting(1, ALPHA, sp))):
        sp1 = spending_uniform_prefix(1, ALPHA, 3)
        for kind in ("comonotonic", "antithetic"):
            scen = dependent_null_scenarios(kind, 8, 20)
            ever = sum(w * run_path(fac(sp1), nullp, [0] * 8)["ever_error"]
                       for w, nullp in scen)
            print(f"  {name} {kind:<22} ever={float(ever):.4f}")

    print("\n== Table 7: worst cyclic-shift coupling (greedy search, "
          "global null, G=20, T=8, even shifts) ==")
    def ever_cyclic(shifts, k, cls):
        spk = spending_uniform_prefix(k, ALPHA, 3)
        return sum(w * run_path(cls(k, ALPHA, spk), nullp, [0] * 8)["ever_error"]
                   for w, nullp in dependent_null_scenarios("cyclic", 8, 20, shifts))
    for k in (1, 2):
        for cls in (SufficientBLOCK, ConstantLevel):
            best = None
            for start in ([0] * 8, [2 * i % 20 for i in range(8)]):
                shifts = list(start)
                cur = ever_cyclic(shifts, k, cls)
                improved = True
                while improved:
                    improved = False
                    for i in range(8):
                        for s in range(0, 20, 2):
                            if s == shifts[i]:
                                continue
                            cand = shifts.copy(); cand[i] = s
                            val = ever_cyclic(cand, k, cls)
                            if val > cur:
                                shifts, cur, improved = cand, val, True
                if best is None or cur > best[0]:
                    best = (cur, tuple(shifts))
            print(f"  k={k} {cls.name:<18} worst ever={float(best[0]):.4f} "
                  f"shifts={best[1]}")

    print("\n== Table 8: dependence with alternatives, exact "
          "(k=1, G=20, T=7, pi1=3/10, uniform[3]) ==")
    sp1 = spending_uniform_prefix(1, ALPHA, 3)
    row("independent", exact(lambda: SufficientBLOCK(1, ALPHA, sp1), 7,
                             tag="t8-indep"))
    for kind in ("comonotonic", "antithetic"):
        scen = dependent_null_scenarios(kind, 7, 20)
        agg = exact_under_dependence(
            lambda: SufficientBLOCK(1, ALPHA, sp1), 7, 20, F(3, 10), scen)
        row(kind, agg)

    print("\n== Table 9: fixed-time vs ever (adversarial stopping), "
          "exact k=1 uniform[3] ==")
    for name, fac in (("BLOCK-sufficient", lambda: SufficientBLOCK(1, ALPHA, sp1)),
                      ("constant-alpha", lambda: ConstantLevel(1, ALPHA, sp1)),
                      ("alpha-reward", lambda: RewardInvesting(1, ALPHA, sp1))):
        cells = []
        for T in (4, 6, 8):
            agg = exact(fac, T, tag=f"t9-{name}")
            cells.append(f"T={T}: final={float(agg['final_error']):.4f} "
                         f"ever={float(agg['ever_error']):.4f}")
        print(f"  {name:<18} " + " | ".join(cells))

    print("\n== Table 10: exact vs sufficient BLOCK, exact (uniform[3]) ==")
    for k, T in ((1, 8), (2, 7), (3, 6)):
        spk = spending_uniform_prefix(k, ALPHA, 3)
        row(f"k={k} exact", exact(lambda k=k, spk=spk: ExactBLOCK(k, ALPHA, spk),
                                  T, tag=f"t10-ex-{k}"))
        row(f"k={k} sufficient",
            exact(lambda k=k, spk=spk: SufficientBLOCK(k, ALPHA, spk),
                  T, tag=f"t10-su-{k}"))

    print("\n== Table 11: memory decay, exact (uniform[3]) ==")
    for k, T in ((1, 8), (2, 6)):
        spk = spending_uniform_prefix(k, ALPHA, 3)
        for eta in (F(1), F(1, 2), F(1, 4)):
            row(f"k={k} eta={eta}",
                exact(lambda k=k, spk=spk, eta=eta:
                      SufficientBLOCK(k, ALPHA, spk, eta=eta),
                      T, tag=f"t11-{k}-{eta}"))

    print("\n== Table 12: feedback, Monte Carlo discrete "
          "(k=2, G=10, pi1=1/2, T=10, 2000 reps, seed 9) ==")
    rng = random.Random(9)
    spf = spending_uniform_prefix(2, ALPHA, 3)
    alt_w = [(11 - j) ** 2 for j in range(1, 11)]
    for delay in (None, 3, 1, 0):
        ever = pow_ = R = formed = 0.0
        reps = 2000
        for _ in range(reps):
            p, th = [], []
            for _ in range(10):
                if rng.random() < 0.5:
                    th.append(1)
                    p.append(F(rng.choices(range(1, 11), weights=alt_w)[0], 10))
                else:
                    th.append(0)
                    p.append(F(rng.randint(1, 10), 10))
            res = run_path(ExactBLOCK(2, ALPHA, spf, feedback_delay=delay), p, th)
            ever += res["ever_error"]; pow_ += float(res["power"])
            R += res["R"]; formed += res["formation_time"] is not None
        print(f"  delay={delay}: ever={ever/reps:.4f} power={pow_/reps:.4f} "
              f"E[R]={R/reps:.3f} formed={formed/reps:.3f}")

    print("\n== Table 13: Proposition 4 exact B_inf law (k=1 uniform "
          "prefix, alpha=0.1, pi1=0.3, mu=3; MC 20000) ==")
    nd = statistics.NormalDist()
    pi1, mu, alpha_f = 0.3, 3.0, 0.1
    F_alt = lambda x: nd.cdf(mu - nd.inv_cdf(1 - x)) if 0 < x < 1 else float(x >= 1)
    G_mix = lambda x: (1 - pi1) * x + pi1 * F_alt(x)
    rng = random.Random(123)
    for m0 in (10, 50, 100):
        c = alpha_f / m0
        reps = 20000
        Bs = []
        for _ in range(reps):
            failures = 0
            B = 0.0
            while failures < m0:
                x = (mu + rng.gauss(0, 1)) if rng.random() < pi1 else rng.gauss(0, 1)
                pv = 0.5 * math.erfc(x / math.sqrt(2))
                if pv <= c:
                    B = max(B, pv)
                else:
                    failures += 1
            Bs.append(B)
        cells = []
        for frac in (0.25, 0.5, 0.75):
            x = F(frac).limit_denominator(100) * F(1, 10) / m0
            theo = float(prop4_boundary_cdf(x, F(1, 10), m0,
                                           lambda v: F(G_mix(float(v))).limit_denominator(10 ** 12)))
            emp = sum(1 for b in Bs if b <= float(x)) / reps
            cells.append(f"x={frac}c: emp={emp:.4f} theo={theo:.4f}")
        # E[F(B_inf)] by numeric integration of (26) over u=F(x)
        # (uniform grid in x misses the alt density mass near 0).
        n_grid = 4000
        integ = 0.0
        Fc = F_alt(c)
        for i in range(n_grid):
            u = Fc * (i + 0.5) / n_grid
            z = mu - nd.inv_cdf(u)          # F(x)=u  <=>  z = mu-Phi^-1(u)
            x = 1 - nd.cdf(z)
            cdf = ((1 - G_mix(c)) / (1 - G_mix(x))) ** m0
            integ += (1 - cdf) * (Fc / n_grid)
        emp_pow = sum(F_alt(b) for b in Bs) / reps
        print(f"  m0={m0:<4} c={c:.4f} " + " | ".join(cells)
              + f" | E[F(B)] emp={emp_pow:.4f} integral={integ:.4f}")

    print("\n== Table 14: Proposition 3 power lower bound "
          "(alpha=0.1, pi1=0.3, mu=3) ==")
    for spname, spfun in (("uniform[100]", lambda k: spending_uniform_prefix(k, F(1, 10), 100)),
                          ("poly2[200]", lambda k: spending_poly2_truncated(k, F(1, 10)))):
        for k in (1, 2, 5):
            spk = spfun(k)
            best = (0.0, None)
            for m in (10, 20, 50, 100, 200, 500):
                h_m = float(min(spk.c(t) for t in range(1, m + 1)))
                xs = [F(i, 2000) for i in range(1, 40)]
                bound = prop3_power_bound(
                    k, spk, m,
                    lambda v: F(G_mix(float(v))).limit_denominator(10 ** 12),
                    lambda v: F(F_alt(float(v))).limit_denominator(10 ** 12),
                    xs)
                if float(bound) > best[0]:
                    best = (float(bound), m)
            print(f"  {spname:<14} k={k}: bound={best[0]:.4f} at m={best[1]}")

    print("\n== Table 15: long-run Monte Carlo (paper Sec. 4 model: "
          "alpha=0.1, pi1=0.3, mu=3, T=1000, 150 reps) ==")
    for spname, spfun in (("poly2[200]", lambda k: spending_poly2_truncated(k, F(1, 10))),
                          ("uniform[100]", lambda k: spending_uniform_prefix(k, F(1, 10), 100))):
        for k in (1, 2, 5):
            spk = spfun(k)
            mc_row(f"BLOCK {spname} k={k}",
                   mc(lambda k=k, spk=spk: SufficientBLOCK(k, F(1, 10), spk)))
        sp1l = spfun(1)
        mc_row(f"OCP {spname} k=1",
               mc(lambda sp1l=sp1l: OCPStyle(1, F(1, 10), sp1l)))
    sp1l = spending_poly2_truncated(1, F(1, 10))
    mc_row("alpha-reward k=1",
           mc(lambda: RewardInvesting(1, F(1, 10), sp1l,
                                      reward=F(1, 100), cap=F(1, 10))))
    mc_row("constant-alpha k=1",
           mc(lambda: ConstantLevel(1, F(1, 10), sp1l)))

    print(f"\nTotal benchmark time: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
