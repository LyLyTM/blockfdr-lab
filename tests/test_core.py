import itertools
import random
import unittest
from fractions import Fraction as F

from blockfdr_lab.core import (
    AlphaSpending, ConstantLevel, ExactBLOCK, OCPStyle, RewardInvesting,
    SufficientBLOCK, alt_cdf_grid, binom_pmf, certificate,
    dependent_null_scenarios, exact_beta_bruteforce, exact_distribution,
    exact_under_dependence, grid_outcomes, local_hits, local_test,
    local_test_tightness, prop3_power_bound, prop4_boundary_cdf, run_path,
    spending_explicit, spending_geometric, spending_poly2_truncated,
    spending_telescoping, spending_uniform_prefix,
)

ALPHA = F(1, 5)


class TestSpending(unittest.TestCase):
    def test_telescoping_budget(self):
        sp = spending_telescoping(2, ALPHA)
        self.assertEqual(sum(sp.gamma(m) for m in range(1, 10000)),
                         1 - F(1, 10000))
        self.assertEqual(sp.c(1), F(1, 5))
        self.assertEqual(sp.c(2), F(1, 15))

    def test_geometric_budget(self):
        sp = spending_geometric(3, ALPHA)
        self.assertEqual(sum(sp.gamma(m) for m in range(1, 60)),
                         1 - F(1, 2 ** 59))

    def test_uniform_prefix(self):
        sp = spending_uniform_prefix(2, ALPHA, 4)
        self.assertEqual([sp.c(m) for m in range(1, 7)],
                         [F(1, 10)] * 4 + [F(0)] * 2)

    def test_poly2_normalised(self):
        sp = spending_poly2_truncated(1, ALPHA, 50)
        self.assertEqual(sum(sp.gamma(m) for m in range(1, 51)), 1)
        self.assertTrue(all(sp.c(m) >= sp.c(m + 1) for m in range(1, 50)))

    def test_allocation_budget_eq3(self):
        # sum over ranks of c_m <= k*alpha for every spending rule
        for sp in (spending_telescoping(2, ALPHA),
                   spending_geometric(2, ALPHA),
                   spending_uniform_prefix(2, ALPHA, 7),
                   spending_poly2_truncated(2, ALPHA, 100)):
            self.assertLessEqual(sum(sp.c(m) for m in range(1, 500)),
                                 2 * ALPHA)


class TestLocalTest(unittest.TestCase):
    def test_hits_rank_based(self):
        sp = spending_explicit(2, F(1, 20),
                               [F(4, 100), F(3, 100), F(2, 100), F(1, 100)])
        p = [F(5, 1000), F(35, 1000), F(18, 1000)]
        self.assertEqual(local_hits(p, [1, 2], sp), 2)   # .035<=.04, .018<=.03
        self.assertEqual(local_hits(p, [0, 1, 2], sp), 2)
        self.assertEqual(local_test(p, [0, 2], sp), 1)
        self.assertEqual(local_test(p, [1], sp), 0)      # |J| < k

    def test_markov_tightness(self):
        for J, k in ((5, 1), (6, 2), (7, 3)):
            self.assertEqual(local_test_tightness(J, k, ALPHA), ALPHA)

    def test_certificate(self):
        sp = spending_telescoping(1, ALPHA)
        p = [F(1, 20), F(9, 10)]
        self.assertEqual(certificate(p, [0], sp), 1)
        self.assertEqual(certificate(p, [1], sp), 0)


class TestExactVsSufficient(unittest.TestCase):
    def test_appendix_c3_example(self):
        # Paper Appendix C.3: k=2, alpha=.05, c=(.04,.03,.02,.01,0,...),
        # p=(.005,.035,.018): both reject {1,3}; at t=4 sufficient
        # level .02 < exact beta .03, so p4=.025 splits them.
        sp = spending_explicit(2, F(1, 20),
                               [F(4, 100), F(3, 100), F(2, 100), F(1, 100)])
        p = [F(5, 1000), F(35, 1000), F(18, 1000), F(25, 1000)]
        ex = run_path(ExactBLOCK(2, F(1, 20), sp), p)
        su = run_path(SufficientBLOCK(2, F(1, 20), sp), p)
        self.assertEqual(ex["proc"].levels,
                         [F(4, 100), F(3, 100), F(2, 100), F(3, 100)])
        self.assertEqual(su["proc"].levels,
                         [F(4, 100), F(3, 100), F(2, 100), F(2, 100)])
        self.assertEqual(ex["R"], 3)
        self.assertEqual(su["R"], 2)
        # Table 2 of the paper: only J={3,4} constrains p4.
        beta = exact_beta_bruteforce(p[:3], [2], sp)
        self.assertEqual(beta, F(3, 100))

    def test_k1_exact_equals_sufficient_pathwise(self):
        rng = random.Random(7)
        for sp in (spending_telescoping(1, ALPHA),
                   spending_uniform_prefix(1, ALPHA, 3)):
            for _ in range(60):
                p = [F(rng.randint(1, 20), 20) for _ in range(12)]
                ex = run_path(ExactBLOCK(1, ALPHA, sp), p)
                su = run_path(SufficientBLOCK(1, ALPHA, sp), p)
                self.assertEqual(ex["proc"].levels, su["proc"].levels)
                self.assertEqual(ex["R"], su["R"])

    def test_beta_dp_matches_bruteforce(self):
        rng = random.Random(11)
        checks = 0
        for _ in range(200):
            k = rng.choice([1, 2, 3])
            sp = spending_telescoping(k, ALPHA)
            pr = ExactBLOCK(k, ALPHA, sp)
            for t in range(1, 10):
                R = len(pr.bt.rejections)
                if R >= k - 1:
                    mm = ([j for j, _, _ in pr.bt.rejections] if R == k - 1
                          else [j for j, _, _ in pr.bt.candidate_minus()[0]])
                    self.assertEqual(
                        pr._beta_dp(mm),
                        exact_beta_bruteforce(pr.history_p, mm, sp))
                    checks += 1
                pr.observe(t, F(rng.randint(1, 20), 20), rng.randint(0, 1))
        self.assertGreater(checks, 500)

    def test_certificate_invariant_and_nesting(self):
        # Theorem 1 mechanism: boundary always certified; a boundary
        # error forces phi_{H0(t)} = 1.
        rng = random.Random(3)
        for k in (1, 2):
            sp = spending_uniform_prefix(k, ALPHA, 3)
            for cls in (ExactBLOCK, SufficientBLOCK):
                for _ in range(40):
                    p = [F(rng.randint(1, 20), 20) for _ in range(9)]
                    theta = [rng.randint(0, 1) for _ in range(9)]
                    res = run_path(cls(k, ALPHA, sp), p, theta,
                                   check_certificate=True)
                    self.assertTrue(res["cert_ok"])
                    if res["ever_error"]:
                        self.assertTrue(res["phi_null_ever"])

    def test_boundary_branch_rejects_below_floor(self):
        # After formation BLOCK rejects p <= B even when the base
        # level is 0 (uniform prefix exhausted); OCP-style cannot.
        sp = spending_uniform_prefix(1, ALPHA, 2)  # c = .1, .1, 0, ...
        p = [F(1, 10), F(9, 10), F(9, 10), F(1, 20), F(1, 20)]
        block = run_path(SufficientBLOCK(1, ALPHA, sp), p)
        ocp = run_path(OCPStyle(1, ALPHA, sp), p)
        self.assertEqual(block["R"], 3)
        self.assertEqual(ocp["R"], 1)

    def test_decay_boundary_turnover(self):
        sp = spending_uniform_prefix(1, ALPHA, 2)
        p = [F(1, 10)] + [F(9, 10)] * 3 + [F(1, 20)]
        plain = run_path(SufficientBLOCK(1, ALPHA, sp), p)
        decay = run_path(SufficientBLOCK(1, ALPHA, sp, eta=F(1, 2)), p)
        # eta=1/2: comparison level at t=5 is (1/2)^4 * .1 < .05, so
        # the late p=.05 does not enter through the boundary branch.
        self.assertEqual(plain["R"], 2)
        self.assertEqual(decay["R"], 1)

    def test_feedback_beta_dominates(self):
        rng = random.Random(5)
        k = 2
        sp = spending_telescoping(k, ALPHA)
        for _ in range(100):
            p = [F(rng.randint(1, 20), 20) for _ in range(6)]
            mm = [0]
            base = exact_beta_bruteforce(p, mm, sp)
            fb = exact_beta_bruteforce(p, mm, sp, frozenset({1, 3}))
            if base is not None:
                self.assertIsNotNone(fb)
                self.assertGreaterEqual(fb, base)
        # candidate already containing a verified alternative: beta=1
        self.assertEqual(
            exact_beta_bruteforce([F(1, 2)] * 4, [1], sp, frozenset({1})),
            F(1))


class TestExactProbabilities(unittest.TestCase):
    def test_total_probability_and_bound(self):
        out, _ = grid_outcomes(20, F(3, 10))
        for k in (1, 2):
            sp = spending_uniform_prefix(k, ALPHA, 3)
            agg = exact_distribution(
                lambda k=k, sp=sp: SufficientBLOCK(k, ALPHA, sp), 7, out)
            self.assertEqual(agg["total_prob"], 1)
            self.assertLessEqual(agg["ever_error"], ALPHA)
            self.assertLessEqual(agg["final_error"], agg["ever_error"])

    def test_global_null_bound_all_dependence(self):
        # Theorem 1 under arbitrary dependence, exact enumeration.
        for kind in ("comonotonic", "antithetic", "block2"):
            scen = dependent_null_scenarios(kind, 6, 10)
            for k in (1, 2):
                sp = spending_uniform_prefix(k, ALPHA, 3)
                agg = exact_under_dependence(
                    lambda k=k, sp=sp: SufficientBLOCK(k, ALPHA, sp),
                    6, 10, F(0), scen)
                self.assertEqual(agg["total_prob"], 1)
                self.assertLessEqual(agg["ever_error"], ALPHA)

    def test_naive_constant_inflates(self):
        out, _ = grid_outcomes(10, F(0))  # global null
        agg = exact_distribution(
            lambda: ConstantLevel(1, ALPHA, spending_telescoping(1, ALPHA)),
            8, out)
        self.assertGreater(agg["ever_error"], ALPHA)

    def test_reward_rule_inflates_boundary(self):
        out, _ = grid_outcomes(20, F(3, 10))
        sp = spending_telescoping(1, ALPHA)
        block = exact_distribution(
            lambda: SufficientBLOCK(1, ALPHA, sp), 8, out)
        reward = exact_distribution(
            lambda: RewardInvesting(1, ALPHA, sp), 8, out)
        self.assertLessEqual(block["ever_error"], ALPHA)
        self.assertGreater(reward["ever_error"], block["ever_error"])

    def test_alpha_spending_kfwer(self):
        # Plain spending with budget k*alpha controls k-FWER, hence
        # also k-bFDR, but makes no use of the boundary branch.
        out, _ = grid_outcomes(20, F(0))
        sp = spending_uniform_prefix(2, ALPHA, 3)
        agg = exact_distribution(lambda: AlphaSpending(2, ALPHA, sp), 7, out)
        self.assertLessEqual(agg["ever_error"], ALPHA)


class TestAnalytic(unittest.TestCase):
    def test_binom_pmf_sums_to_one(self):
        self.assertEqual(sum(binom_pmf(9, F(2, 7), r) for r in range(10)), 1)

    def test_prop4_cdf_shape(self):
        G = lambda x: x  # global null mixture
        m0 = 4
        c = ALPHA / m0
        self.assertEqual(prop4_boundary_cdf(F(0), ALPHA, m0, G),
                         (1 - c) ** m0)
        self.assertEqual(prop4_boundary_cdf(c, ALPHA, m0, G), 1)
        vals = [prop4_boundary_cdf(F(i, 100), ALPHA, m0, G)
                for i in range(6)]
        self.assertTrue(all(a <= b for a, b in zip(vals, vals[1:])))

    def test_prop3_bound_below_one(self):
        G_, alt = grid_outcomes(20, F(3, 10))
        pi1 = F(3, 10)
        G_of = lambda x: (1 - pi1) * x + pi1 * alt_cdf_grid(alt, x, 20)
        F_of = lambda x: alt_cdf_grid(alt, x, 20)
        sp = spending_uniform_prefix(1, ALPHA, 3)
        bound = prop3_power_bound(1, sp, 20, G_of, F_of,
                                  [F(i, 100) for i in range(1, 10)])
        self.assertGreaterEqual(bound, 0)
        self.assertLessEqual(bound, 1)

    def test_grid_alt_pmf(self):
        _, alt = grid_outcomes(20, F(3, 10))
        self.assertEqual(sum(alt), 1)
        self.assertTrue(all(alt[i] > alt[i + 1] for i in range(19)))


    def test_exact_distribution_matches_path_enumeration(self):
        # Outcome collapsing in exact_distribution must not change
        # any probability: compare against brute-force path sums.
        alpha = F(2, 5)
        for cls, k in ((SufficientBLOCK, 2), (ExactBLOCK, 2),
                       (RewardInvesting, 1)):
            sp = spending_uniform_prefix(k, alpha, 3)
            out, _ = grid_outcomes(5, F(3, 10))
            agg = exact_distribution(
                lambda cls=cls, k=k, sp=sp: cls(k, alpha, sp), 4, out)
            ever = power = F(0)
            for path in itertools.product(out(1), repeat=4):
                w = F(1)
                p, th = [], []
                for theta, pv, pr in path:
                    w *= pr
                    p.append(pv)
                    th.append(theta)
                res = run_path(cls(k, alpha, sp), p, th)
                ever += w * res["ever_error"]
                power += w * res["power"]
            self.assertEqual(agg["ever_error"], ever)
            self.assertEqual(agg["E_power"], power)

class TestExtensionsExact(unittest.TestCase):
    def test_decay_bound_exact(self):
        out, _ = grid_outcomes(20, F(3, 10))
        sp = spending_uniform_prefix(1, ALPHA, 3)
        for eta in (F(1), F(1, 2), F(1, 4)):
            agg = exact_distribution(
                lambda eta=eta: SufficientBLOCK(1, ALPHA, sp, eta=eta), 7, out)
            self.assertLessEqual(agg["ever_error"], ALPHA)

    def test_cyclic_marginals_uniform(self):
        scen = dependent_null_scenarios("cyclic", 5, 10, (0, 3, 7, 1, 9))
        for t in range(5):
            dist = {}
            for w, nullp in scen:
                dist[nullp[t]] = dist.get(nullp[t], F(0)) + w
            self.assertEqual(set(dist.values()), {F(1, 10)})

    def test_feedback_certificate_invariant(self):
        rng = random.Random(21)
        sp = spending_uniform_prefix(2, ALPHA, 3)
        for _ in range(30):
            p = [F(rng.randint(1, 10), 10) for _ in range(8)]
            theta = [rng.randint(0, 1) for _ in range(8)]
            res = run_path(ExactBLOCK(2, ALPHA, sp, feedback_delay=1),
                           p, theta, check_certificate=True)
            self.assertTrue(res["cert_ok"])

    def test_exact_beta_infeasible_case(self):
        # k=2, empty warm-up rejection set cannot certify: with
        # M^- empty the intersection I=empty has Q=0=k-2.
        sp = spending_telescoping(2, ALPHA)
        self.assertIsNone(exact_beta_bruteforce([F(9, 10)], [], sp))


if __name__ == "__main__":
    unittest.main()
