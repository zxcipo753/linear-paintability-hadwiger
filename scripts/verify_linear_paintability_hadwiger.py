"""Arithmetic certificates and finite examples for linear paintability.

Requires Python 3.8 or later and uses only the standard library. Universal
graph and game arguments are given in the accompanying manuscript.
"""

import argparse
import json
from pathlib import Path
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
from math import ceil, comb, isqrt


SCALE = 10**34
CHECKS = Counter()
SECTION = ""


def need(condition, description):
    if not condition:
        raise AssertionError(f"{SECTION}: {description}")
    CHECKS[SECTION] += 1


def floor_grid(value):
    return F((value * SCALE).__floor__(), SCALE)


def ceil_grid(value):
    return F(ceil(value * SCALE), SCALE)


@lru_cache(maxsize=None)
def exp_interval(argument):
    """Range reduction, Taylor lower bound, geometric remainder, outward squaring."""
    x = F(argument)
    if x == 0:
        return F(1), F(1)
    if x < 0:
        lo, hi = exp_interval(-x)
        return 1 / hi, 1 / lo
    steps = 0
    while x > F(1, 2):
        x /= 2
        steps += 1
    term = F(1)
    total = term
    for j in range(1, 33):
        term *= x / j
        total += term
    first_omitted = term * x / 33
    lo = floor_grid(total)
    hi = ceil_grid(total + first_omitted / (1 - x / 34))
    for _ in range(steps):
        lo, hi = floor_grid(lo * lo), ceil_grid(hi * hi)
    return lo, hi


def elo(x):
    return exp_interval(F(x))[0]


def ehi(x):
    return exp_interval(F(x))[1]


def sqrt_interval(value):
    value = F(value)
    t = isqrt(value.numerator * SCALE**2 // value.denominator)
    return F(t, SCALE), F(t + 1, SCALE)


def exp_dominates(rate, start, coefficient, power, label):
    """For every u >= start, exp(rate*u) > coefficient*u**power."""
    rate = F(rate)
    need(rate * start > power, label + " logarithmic derivative")
    need(elo(rate * start) > coefficient * F(start)**power, label + " endpoint")


def analytic_local():
    a, b, g = F(27, 2), F(42, 5), 64
    v, y = 140, F(1, 8)
    delta = F(1, 1000)
    eps = delta
    need(g * y**2 == 1, "geometric ratio")
    need(elo(a) > 720000 and elo(b) > g*g, "tilted survival every stage")
    need(delta * (1-delta) - (delta-delta**2/2) == -delta**2/2, "MGF chord slack")
    need(1 - ehi(-delta) > delta*(1-delta), "strict positive-mean MGF slack")
    # Coefficients of (1+v/3)^3-(1+v) prove the upper-tail curvature comparison
    # on the full nonnegative ray. For the lower tail 1/(1-v)-1 = v/(1-v).
    coeff = tuple(F(comb(3, i), 3**i) - (1 if i < 2 else 0) for i in range(4))
    need(coeff == (0, 0, F(1, 3), F(1, 27)), "Bernstein curvature on the whole ray")
    exp_dominates(F(1, 5), v, 2, 0, "r <= n0")
    exp_dominates(1, v, 10**5*g*1000, 1, "r/g >= 1000")
    need(ehi(4) < g, "g > exp(4)")
    exp_dominates(4, v, 2*10**5*ehi(8), 1, "number of windows <= u")
    need(2*(1+eps)/eps**2 < 3*10**6, "scheduling Chernoff denominator")
    exp_dominates(1, v, 12*10**11, 2, "scheduling exponent exceeds 4u")
    # n*u*exp(-4u) plus n*exp(-2u), n<=exp(1.2u).
    exp_dominates(F(14, 5), v, 8, 1, "sum of window errors < 1/8")
    exp_dominates(F(4, 5), v, 8, 0, "cleanup error < 1/8")
    need(F(1, 2*1000*1001) > F(1, 3*10**6), "theta lower bound")
    kr = F(12*129, 2)
    qr = 129**2
    need(kr == 774 and qr == 16641, "k/r and plane count envelopes")
    need(F(3, 40)-kr*g/720000 > F(1, 200), "separator slack in units r/g")
    w = F(27, 50)
    need(F(1, 50)-w*qr/720000 > F(1, 200), "private-mass slack")
    need(F(qr, 720000) < F(24, 1000), "cover union mean")
    need(F(1, 10)-F(24, 1000) > F(1, 200*g), "neighbor and endpoint slack")
    need(3*10**6*200*g < 10**11, "common exponent")
    need(7*(F(3, 40)+F(1, 1000)) < 1, "fractional extraction threshold")
    need(1-6*(F(3, 40)+F(1, 1000)) >= w, "fractional extraction yield")
    need(w-F(1, 50) > F(51, 100), "private model margin")
    need(128 * 2*10**5 + F(1, v) < 26*10**6, "plane-order ceiling")
    exp_dominates(1, v, 2*26*10**6*100*10**5*g, 2, "line-load rounding")
    need(128 == 2*g, "nominal clique-order allowance")
    need(qr*(2*10**5)**2 < 7*10**14, "q as a polynomial in u")
    # 1/xi <= 12*u*exp(2.4u), hence log(1/xi) <= 3u.
    exp_dominates(F(3, 5), v, 12, 1, "common leaf probability")
    # Test count <= q+n+exp((2+20*exp(u/5)*u)*2u)
    exp_dominates(F(6, 5), v, 7*10**14, 2, "q <= exp(1.2u)")
    need(40+F(4, v)+F(2, v*v) < 100, "log test-count bound including log(3)")
    need(elo(2) > 3 and 3 < 100*v, "local union of separator tests")
    exp_dominates(F(3, 5), v, 2*100*10**21, 4, "T0 beats log test count twice")
    exp_dominates(F(4, 5), v, 42*10**35, 5, "T0 beats rare leaf cost twice")
    need(F(9, 10)-F(1, 5) > F(2, 3), "both cut sides large")
    need(F(7, 10)*10 > 1 and F(1, 3)-F(3, 10) > F(1, 55), "cut tests dominate")
    need(F(9, 10)*12 > 2 and F(9, 20)*12 > 5 and 12//5 >= 2, "anchor knitting")
    loss = F(1003, 1000)-F(1001, 999)
    exp_dominates(1, v, F(10**5)/(a*loss), 1, "stage exposure rounding")
    exp_dominates(1, v, 1/(F(45, 10000)**2-F(1, 50000)), 0, "cleanup rounding")
    root_lo, root_hi = sqrt_interval(a)
    budget = (F(45, 10000) + sqrt_interval(F(2006, 1000))[1] *
              (root_hi/(1-y) + b/(2*root_lo)*y/(1-y)**2))
    need((1+eps)*budget**2 < F(3869, 100), "all-stage budget")
    # Positive series for the limiting optimal fixed-die budget. For j >= J
    # use sqrt(a+b*j) <= a+b*j, and sum that arithmetic-geometric tail.
    J = 18
    intervals = [sqrt_interval(a+b*j) for j in range(J)]
    partial_lo = sum(y**j*lo for j, (lo, _) in enumerate(intervals))
    partial_hi = sum(y**j*hi for j, (_, hi) in enumerate(intervals))
    tail = y**J*((a+b*J)/(1-y) + b*y/(1-y)**2)
    coef_lo, coef_hi = sqrt_interval(F(2002, 999))
    cleanup_lo, cleanup_hi = sqrt_interval(F(1, 50000))
    limit_lo = cleanup_lo+coef_lo*partial_lo
    limit_hi = cleanup_hi+coef_hi*(partial_hi+tail)
    need(F(381764264, 10**7) < (1+eps)*limit_lo**2
         <= (1+eps)*limit_hi**2 < F(381764265, 10**7), "limiting optimized die")
    # sqrt(ceil(n)) <= sqrt(n)+1; S+2<=u, and u*exp(-u/2) decreases.
    exp_dominates(F(1, 2), v, 10**8, 1, "square-root ceiling errors")
    need((1+eps)*(limit_hi+F(1, 10**8))**2+F(1, 10**8) < F(38177, 1000),
         "uniform 38.177 local coefficient including integer windows")
    exp_dominates(1, v, 100, 1, "final window ceilings")
    need(F(3869, 100) + F(1, 100) < 39, "local constant")
    need(ehi(F(2, 3)) < 2 and (58-2*F(2, 3))*3+1 <= 57*3,
         "small graph priority fallback at h>=3")
    need(39*4 <= 57*3, "conversion for large h>=3")
    # This rational test avoids rounding probabilities irrationally in Cauchy--Schwarz.
    demands = (1, 4, 9)
    opt = (F(1, 6), F(2, 6), F(3, 6))
    need(sum(n/p for n, p in zip(demands, opt)) == 36, "fixed-die equality")
    for i in range(1, 11):
        for j in range(1, 12-i):
            probabilities = F(i, 12), F(j, 12), F(12-i-j, 12)
            need(sum(n/p for n, p in zip(demands, probabilities)) >= 36,
                 "fixed-die test")


def analytic_deletion():
    u = 140
    eta, q = F(1, 200), 38  # floor bound for the small-graph palette divided by H
    need(1+2*eta == F(101, 100), "sharp 1.01 Bernoulli charge")
    # (|X|+binom(|X|,2)) <= 2 exp(2.4u) and log(2)<u/10.
    rate = eta**2*q/(2*(1+4*eta/3))
    exp_dominates(1, u, F(5, 2)/rate, 1, "sharp deletion union bound")
    need(elo(3) > 8 and elo(F(u, 10)) > 8, "constant factors in tails")
    need(6400**2 == 40960000 and ehi(F(299, 100)) < 20 < elo(F(2999, 1000))
         and 1600*(1+F(2999, 1000)) < 6400, "published incidence inequality")
    need(F(6400, 1296) > 3 and 60 < 6400//4, "incidence degree and exponent")
    need(2*F(27, 2)+2 <= 38 and 2*6+2 <= 38, "large core incidence")
    reserve = F(1, 1000)
    local = F(3818, 100)
    threshold = local-F(1, 10000)
    need(threshold-(threshold-1-reserve) == 1+reserve and threshold < local,
         "full strong-deletion core range")
    need(6400**2/reserve**2 == 40960000*10**6 and 2/reserve == 2000,
         "fractional incidence multiplier")
    need(13 < local and 38 < local and F(38177, 1000) < local, "sparse block and exterior marks")
    need(2*(local+F(4, 3)*ehi(F(-u, 10))) <= 80, "strong deletion tail denominator")
    need(1+(12+1)/F(2) < 8, "number of monitored vertices")
    exp_dominates(F(4, 5), u, 80*4, 1, "strong deletion tail summation")
    need(F(17, 5)+F(3, u) < 4 and elo(3) > 8, "strong deletion log cost")
    need(2*ehi(F(-u, 10))+ehi(-u) < F(1, 1000), "strong deletion rounding")
    need(F(9, 16) / (1-F(9, 16)) == F(9, 7) < F(3, 2), "prefix kink")
    need(2*(F(9, 8)*F(19, 2)+F(1, 3)) < 24, "reserved-prefix tail")
    need(16+128 == 144 and elo(5) > 144, "reserved-prefix test count")
    exp_dominates(F(4, 5), u, 72, 1, "reserved-prefix tail summation")
    need(2+F(9, 32)+F(3, 8)+F(2, 3*10**6) < 3, "reserved loss below 3k")
    need(3*ehi(-74)+ehi(-740) < F(1, 10**6), "reserved-prefix final rounding")
    need(F(9, 8)+1 < 3 and F(2, 8) < 1, "reservation probability and suffix cost")


def analytic_structure():
    u = 1500
    for a, beta in ((32, 40), (13, 16)):
        gamma = beta*(1-F(2, a))-a
        error = a*6400*sqrt_interval(F(2*beta, 10**16))[1] + F(2*a*beta, 10**16*u)
        need(0 < error < gamma/2, "contraction debit")
        need(F(60*beta, 10**16)/sqrt_interval(u)[0] < gamma/2,
             "contracted-only minor impossible")
        exp_dominates(1, u, F(10**16, a*(a-1)), 1, "component has enough weight")
    need(F(32, 2)-F(1, 200) > F(159, 10) >= 2*4, "district Mader entry")
    need(F(13, 2)-F(1, 200) > F(649, 100) >= 2*2, "junction Mader entry")
    mu = F(649, 100)
    need(mu + sqrt_interval(mu**2-4*mu)[0] > 10, "junction density")
    exp_dominates(1, u, 2*10**16, 2, "district block rounding")
    need(F(3, 10**16*u*u) < F(1, 10), "district root count")
    need(90 < 5*sqrt_interval(u)[0], "district subset forces small clique")
    need(F(13, 2)*(1-F(1, 100)) > 5, "district random subset density")
    need(1+2+F(2, 10) < 15 and 2*(1+F(1, 10)) < 3
         and 5*(1+F(1, 10)) < 7, "district assignment and routing")
    fcoeff = 5*10**7
    need(6400**2+F(3, u) < fcoeff, "incidence uniform multiplier")
    # m0<=b+1 so (b+1)(b+2)/2<=b^2 at b>=4, b=10^16 u^2.
    need((4+1)*(4+2) <= 2*4**2 and 3 < 2*4, "schedule ceiling and slope")
    need(fcoeff*(10**48+11*10**32) < 10**57, "history district and ends")
    need(fcoeff**2 * 3*4*10**64 < 10**81, "all snapshot exceptions")
    exp_dominates(F(1, 5), u, 2*10**57, 6, "history size first terms")
    exp_dominates(F(1, 5), u, 2*10**81, 10, "history size last term")
    need(2*3*2 + F(3, 2) == F(27, 2), "hereditary phase density")
    need(fcoeff*(10*10**16+4) < 10**26, "junction path deletion size")
    exp_dominates(F(1, 5), u, 10**26, 2, "junction deletion threshold")
    need(elo(u) > 5 and 81 > 80, "junction log conversion and district entry")


def points_and_lines(order):
    """Affine chart plus line at infinity, over the prime field for d=2 or 3."""
    d = order
    points = tuple(range(d*d+d+1))
    lines = []
    for slope in range(d):
        for intercept in range(d):
            line = {x*d + (slope*x+intercept) % d for x in range(d)}
            lines.append(line | {d*d+slope})
    for x in range(d):
        lines.append({x*d+y for y in range(d)} | {d*d+d})
    lines.append(set(range(d*d, len(points))))
    need(len(lines) == len(points), "symmetric plane")
    for v in points:
        need(sum(v in line for line in lines) == d+1, "point degree")
    for pair in combinations(points, 2):
        need(sum(set(pair) <= line for line in lines) == 1, "unique line")
    for l1, l2 in combinations(lines, 2):
        need(len(l1 & l2) == 1, "pair of labels shares a piece")
    return points, lines


def verify_allocation(d, loads):
    points, lines = points_and_lines(d)
    weights = [(sum(loads[i] for i in line)-1)/d for line in lines]
    need(all(w > 0 for w in weights) and sum(weights) == 1, "line weights")
    for i in points:
        need(sum(w for line, w in zip(lines, weights) if i in line) == loads[i],
             "exact load reconstruction")
    for n in (1, d+1, 173, 10**6, 10**100+19):
        values = [n*w for w in weights]
        counts = [v.__floor__() for v in values]
        order = sorted(range(len(values)), key=lambda i: values[i]-counts[i], reverse=True)
        for i in order[:n-sum(counts)]:
            counts[i] += 1
        need(sum(counts) == n, "balanced rounding total")
        for i in points:
            actual = sum(k for line, k in zip(lines, counts) if i in line)
            need(abs(actual-n*loads[i]) <= d+1, "rounded incidence load")


X = F(38181, 1000)
C = 572
RECUR = "000 001 010 011 10 110 111".split()
FINAL = "0000 0001 0010 0011 010 0110 0111 100 1010 1011 110 1110 1111".split()


def tree(leaves, theta):
    nodes = {w[:i] for w in leaves for i in range(len(w)+1)}
    cost = {"": F(0)}
    q = {}
    for w in sorted(nodes, key=lambda v: (len(v), v)):
        if w not in leaves:
            need(w+"0" in nodes and w+"1" in nodes, "full binary tree")
        if w:
            bit = int(w[-1])
            q[w] = 4+bit if w in leaves else 2
            cost[w] = cost[w[:-1]] + theta*X + F(5, 2)*q[w]+bit
            need(q[w]-bit >= (4 if w in leaves else 1), "child connectivity")
    return cost, q


def analytic_weaving():
    cost, q = tree(RECUR, 2)
    debts = [10+2*X+cost[w] for w in RECUR]
    margin = (4*C-sum(debts))/7
    loads = [(C-d-margin)/C for d in debts]
    need(sum(cost[w] for w in RECUR) == F(83987, 50), "seven-piece cost sum")
    need(margin > F(49, 100) and sum(loads) == 3, "recursive capacity")
    need(all(F(403, 1000) < v < F(554, 1000) for v in loads), "seven loads")
    verify_allocation(2, loads)
    for w, load in zip(RECUR, loads):
        need(C-C*load-10-2*X-cost[w] == margin, "each recursive leaf")
    for w in q:
        available = C-10-cost[w[:-1]]-2*X
        need(available-F(5, 2)*q[w]-1-162 > 0, "recursive district entry")
        need(available-4*q[w] > 0, "recursive extraction entry")
    need(min(C-10-cost[w[:-1]]-2*X-F(5, 2)*q[w]-1-162 for w in q) == F(72707, 500)
         and min(C-10-cost[w[:-1]]-2*X-4*q[w] for w in q) == F(150457, 500),
         "exact minimum recursive entry slacks")
    need(margin == F(1863, 3500), "exact recursive rounding slack")
    need(margin*10**6 > 3*C and 10**6 < elo(1500), "recursive rounding reserve")
    need(min(loads)-F(3, 10**6) > F(40, 100)
         and max(loads)+F(3, 10**6) < F(56, 100), "recursive rounded range")
    top, qtop = tree(FINAL, 1)
    top_sum = sum(top[w] for w in FINAL)
    need(top_sum == F(2218369, 1000), "thirteen-piece cost sum")
    capacity = (4*C+top_sum)/13
    final_loads = [(capacity-top[w])/C for w in FINAL]
    need(sum(final_loads) == 4 and min(final_loads) > F(283, 1000)
         and max(final_loads) < F(37, 100), "thirteen loads")
    verify_allocation(3, final_loads)
    for w, load in zip(FINAL, final_loads):
        need(C*load+top[w] == capacity, "each final capacity")
    for w in qtop:
        need(capacity-top[w[:-1]]-F(5, 2)*qtop[w]-1-81 > 0, "final district entry")
        need(capacity-top[w[:-1]]-4*qtop[w] > 0, "final extraction entry")
    need(min(capacity-top[w[:-1]]-F(5, 2)*qtop[w]-1-81 for w in qtop) == F(155481, 1300)
         and min(capacity-top[w[:-1]]-4*qtop[w] for w in qtop) == F(252331, 1300),
         "exact minimum final entry slacks")
    need(min(final_loads)-F(4, 10**6) > F(28, 100)
         and max(final_loads)+F(4, 10**6) < F(38, 100), "final rounded range")
    for low, high, excluded_min, excluded_max in (
            (F(40, 100), F(56, 100), 1, 2), (F(28, 100), F(38, 100), 1, 1)):
        need(high < 1 and high <= excluded_min and excluded_max <= 6*low,
             "child minor domain and strict descent")
        need(2*high <= 4 and 4-low <= min(4*excluded_min, 14*low),
             "child terminal domain")
        need(4 > 1+high, "occurrence vertices fit")
    need(C-14 > 32*15 and C>16 and C-10>160, "junction, extraction, group knitting")
    need(10+X+capacity == F(2566361, 6500), "exact global leading coefficient")
    need(capacity+X > 160, "final host knitting")
    three = ["0", "10", "11"]
    c3, q3 = tree(three, 2)
    need(max(c3[w] for w in three) == 4*X+F(39, 2), "three-piece recursive charge")
    need(810//3 - (10+6*X+F(39, 2)) > F(2*810, 10**6), "three-piece capacity")
    for w in q3:
        need(810-10-c3[w[:-1]]-2*X > max(F(5, 2)*q3[w]+1+162, 4*q3[w]),
             "three-piece recursive entry")
    top3, qt3 = tree(three, 1)
    lead3 = 10+3*X+F(39, 2)+540
    need(lead3 == F(684043, 1000), "three-piece final coefficient")
    for w in qt3:
        need(lead3-10-top3[w[:-1]]-X > max(F(5, 2)*qt3[w]+1+81, 4*qt3[w]),
             "three-piece final entry")
    l3, h3 = F(2, 3)-F(2, 10**6), F(2, 3)+F(2, 10**6)
    need(h3 < 1 and 2 < 6*l3 and 4-l3 <= 14*l3 and 4 > 1+h3, "three-piece domains")
    return 10+X+capacity


def finite_crossover(leading):
    hmin = elo(16)
    nmin = 59*hmin
    need(elo(16)>10**6 and 197+2/hmin < F(19701, 100), "finite-range order")
    need(F(1, 2)+(F(2955, 100)-2/hmin)/(197+2/hmin) > F(649, 1000), "finite degree expectation")
    need((F(591, 10)-2/hmin)*(F(15, 100)-1/nmin) > F(88, 10), "finite common neighbors")
    need(F(15, 100)*(197+2/hmin) < 30, "common reservoir size")
    need(2*F(9, 1000)**2*F(85, 100) > F(1, 10000), "first hypergeometric exponent")
    need(2*F(8, 10)**2/30 > F(19701, 100)/10000,
         "second hypergeometric exponent")
    # n>=59*10^6; n^2 exp(-n/10000) decreases for n>20000.
    need(59*10**6 > 20000 and elo(5900)>2*(59*10**6)**2, "finite partition union")
    need(F(105, 100)+1/hmin < F(1051, 1000) and F(1051, 1000)*46 < 50 < F(85, 100)*F(591, 10),
         "enough disjoint blocks")
    miss = F(36, 100)
    bad = ehi(40)*miss**46 + 46*comb(45, 4)*miss**41
    need(bad < F(2, 1000), "block suitability")
    need(46**2/(50*hmin-46) < F(1, 2) and ehi(F(1, 2)) < 2, "conditioning inflation")
    need(46*40-1520 == 320, "unjoined pair exponent")
    need(F(1051, 1000)*bad+F(1051, 1000)**2*ehi(-320) < F(1, 100),
         "block and pair exceptions")
    need(F(105, 100)-F(1, 100)>1 and (46//6)-1 < 8, "branch connectivity reserve")
    need(F(37, 100)>F(3, 10) and (F(37, 100)-F(3, 10))*197 >= F(37, 100),
         "integer dense-minor version")
    need(60*4*F(3, 2)+F(1, 2) == F(721, 2) and 240*2+1 <= 400*2,
         "small excluded orders")
    need(394/(1-ehi(-16)) < F(394001, 1000), "finite normalization")
    need(6*(1+ehi(-1500)) < elo(20) and 400*6<3000, "inductive finite base")
    # Divide numerator and denominator of the additive reserve by exp(1500).
    excess = (3000 + (leading+3000+4*C+1)*ehi(-1500))/(elo(20)-ehi(-1500))
    need(0 < excess < F(1, 10**5) and leading+F(1, 10**5)<F(15793, 40),
         "all large orders normalized to h(G)")
    need(F(15793, 40)-leading == F(3, 13000), "total uniform slack before reserve")


def historical_constants():
    """Arithmetic of the offline comparison in the introduction."""
    error = 10001 * ehi(-20)
    need(9 * sqrt_interval(740)[0] > 244 and 219 < 244,
         "intermediate-order degeneracy comparison")
    need(180 / (1 - ehi(-11)) < F(180004, 1000),
         "intermediate-order density normalization")
    need(F(324044, 1625) + error < F(199412, 1000)
         and F(52148588934125863, 238357119000000) + error < F(218784, 1000),
         "offline chromatic and list upper coefficients")


def subset_masks(mask):
    sub = mask
    while True:
        yield sub
        if sub == 0:
            break
        sub = (sub-1) & mask


def popcount(mask):
    return bin(mask).count("1")


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length()-1
        mask ^= bit


def adjacency(n, edges):
    neighbors = [0]*n
    for i, j in edges:
        neighbors[i] |= 1 << j
        neighbors[j] |= 1 << i
    return tuple(neighbors)


def neighbors_of(adj, mask):
    result = 0
    for i in bits(mask):
        result |= adj[i]
    return result


def independent(adj, mask):
    return not (neighbors_of(adj, mask) & mask)


def component_masks(adj, mask):
    unseen = mask
    while unseen:
        found = unseen & -unseen
        previous = 0
        while found != previous:
            previous, found = found, found | (neighbors_of(adj, found) & mask)
        unseen &= ~found
        yield found


def paint_game(adj):
    """Exact backward induction. Zero denotes painted, last-mark survivors lose."""
    n = len(adj)
    ind = [independent(adj, mask) for mask in range(1 << n)]
    maximal = {}
    for marks in range(1, 1 << n):
        # Painting more compatible vertices weakly improves every later position.
        maximal[marks] = [s for s in subset_masks(marks) if ind[s] and
                          all(not ind[s | (1 << i)] for i in bits(marks & ~s))]

    @lru_cache(maxsize=None)
    def win(tokens):
        alive = sum(1 << i for i, t in enumerate(tokens) if t)
        for marks in subset_masks(alive):
            if not marks:
                continue
            for chosen in maximal[marks]:
                missed = marks & ~chosen
                if any(tokens[i] == 1 for i in bits(missed)):
                    continue
                new = tuple(0 if chosen & (1 << i) else t-int(bool(missed & (1 << i)))
                            for i, t in enumerate(tokens))
                if win(new):
                    break
            else:
                return False
        return True
    return win


def adaptive_checks():
    histogram = Counter()
    unpadded = Counter()
    for tape in product(range(2), repeat=7):
        observed = [tape[0]]
        if observed[-1] == 1:  # predictable second eligibility
            observed.append(tape[1])
        if len(observed) < 2 or observed[-1] == 0:
            observed.append(tape[2])
        if sum(observed) == 0:
            observed.append(tape[3])
        unpadded[tuple(observed)] += 1
        observed.extend(tape[4:])
        histogram[tuple(observed[:3])] += 1
    need(set(histogram.values()) == {16} and len(histogram) == 8, "adaptive iid padding")
    need(len(set(unpadded.values())) > 1, "conditioning on observed length can bias")
    # Choosing a single bar after seeing the first coin biases the next eligible
    # mark. If the first is a head, bar it and take the second. Otherwise take
    # the first. A bar fixed before the first coin preserves the fair law.
    postcoin, precoin = Counter(), Counter()
    for first, second in product(range(2), repeat=2):
        postcoin[second if first else first] += 1
        precoin[second] += 1
    need(postcoin == {0: 3, 1: 1} and precoin == {0: 2, 1: 2},
         "one adaptive post-coin bar biases the first eligible observation")

    # Exact test of the cap construction on a nonuniform fractional sampler.
    distributions = [(F(1, 3), (0, 1, 2, 3)), (F(1, 3), (4, 5)), (F(1, 3), ())]
    cap, r, K = 2, 3, 1
    mass = Counter()
    for prob, part in distributions:
        if not part:
            mass[()] += prob
        for start in range(0, len(part), cap):
            mass[part[start:start+cap]] += prob
    normalization = 1+F(1, K)
    mass[()] += normalization - sum(mass.values())
    need(all(value >= 0 and len(block) <= cap for block, value in mass.items()), "capped support")
    for vertex in range(6):
        need(sum(value for block, value in mass.items() if vertex in block)/normalization
             == 1/(r*normalization), "exact capped marginal")

    delta, rp, cap = F(1, 4), 4, 2
    alpha = 1-(1-delta)/rp
    theta = delta*alpha/cap
    for weights in product((F(0), F(1, 3), F(1)), repeat=4):
        for counters in product(range(2), repeat=4):
            old = [w*alpha**(2-c) for w, c in zip(weights, counters)]
            fresh = [w/alpha for w in old]
            drift = sum(fresh)-sum(old)
            mu = sum(fresh)/rp
            need(drift == (1-delta)*mu, "conditional drift")
            outcomes = ((F(1, 2), F(0)), (F(1, 4), sum(fresh[:2])),
                        (F(1, 4), sum(fresh[2:])))
            upper = sum(prob*ehi(theta*(drift-removed)) for prob, removed in outcomes)
            need(upper <= 1 and (mu == 0 or upper < 1), "exact interval one-step MGF")
    # Graduation precedes later painting. Rejection freezes the permanent capital.
    stage, records, painted = [0, 0], [set(), set()], set()
    for selected_stage, exposed, response, legal in (
            (0, {0, 1}, set(), True), (1, {0, 1}, {0}, True), (2, {1}, set(), False)):
        if not legal:
            break
        for v in exposed:
            need(stage[v] == selected_stage and v not in painted, "reached stage")
            if v in response:
                painted.add(v)
            else:
                records[selected_stage].add(v)
                stage[v] += 1
    need(records == [{0, 1}, {1}] and painted == {0}, "permanent records at abort")

    for p in (F(1, 2), F(1, 7), F(3, 5)):
        for q in range(1, 10):
            b = q-1

            def future(left, current):
                return sum(comb(left, i)*p**i*(1-p)**(left-i)*
                           F(current+i, current+i+1) for i in range(left+1))

            need(future(b, 0) == 1-(1-(1-p)**q)/(q*p), "allocation exact mean")
            for j in range(b):
                for hits in range(j+1):
                    f0, f1 = future(b-j-1, hits), future(b-j-1, hits+1)
                    need(0 <= f1-f0 <= 1 and future(b-j, hits) == f0+p*(f1-f0),
                         "predictable overlap update")

    # Representative scales. Only ln(2) needs evaluation; its artanh series is positive.
    log2_lo = 2*sum(F(1, (2*i+1)*3**(2*i+1)) for i in range(70))
    log2_hi = log2_lo + 2*F(1, 141*3**141)/(1-F(1, 9))
    for exponent in (203, 213, 2165, 2200, 10001):
        h = 1 << exponent
        u_lo, u_hi = exponent*log2_lo, exponent*log2_hi
        lo_r, hi_r = h/(10**5*u_hi), h/(10**5*u_lo)
        nlist = []
        j, r = 0, F(2*h)
        while r > hi_r:
            d = 128 * 64**j
            need(d == 1 << (7+6*j), "local prime-power schedule")
            q, k = d*d+d+1, 12*(d+1)*h
            nu = ceil(F(h, q))
            need(2*(d+1)*nu <= F(51, 100)*r/64, "actual rounded model")
            need(F(k)/r <= 774*64**(2*j) and q <= 16641*64**(2*j), "actual plane bounds")
            nlist.append(ceil(F(1001, 999)*r*(F(27, 2)+F(42, 5)*j)))
            j += 1
            r /= 64
        need(r <= lo_r and len(nlist)+1 <= u_lo, "unambiguous cleanup transition")
        nlist.append(ceil(F(h, 50000)))
        roots = [sqrt_interval(n)[1] for n in nlist]
        cost = sum(ceil(F(1001, 1000)*x*sum(roots)) for x in roots)
        need(cost < F(38177, 1000)*h, "integer schedule incl. all windows")

    # Verify one actual local field, GF(2^7) with modulus X^7+X+1.
    def field_product(x, y):
        result = 0
        while y:
            if y & 1:
                result ^= x
            x <<= 1
            if x & 128:
                x ^= 131
            y >>= 1
        return result
    for slope in range(1, 128):
        need(len({field_product(slope, x) for x in range(128)}) == 128,
             "nonzero slopes in the order-128 plane")


def finite_template_arithmetic():
    for k in range(1, 257):
        c = (k+1)//2-1
        charge = 2*k+c
        need(2*charge < 5*k and 4*k-2 < 4*k-1, "strict extraction loss")
        for ell in range(2*k+1):
            if ell+c < k-1:
                triangle = (ell+c+1)*(ell+c+2)//2
                need(2*triangle > (ell+F(k, 2))**2 >= 2*k*ell, "prefix triangle")
    for k in range(1, 5):
        c = (k+1)//2-1
        for raw in product(range(k), repeat=5):
            ordered = sorted(raw, reverse=True)+[0]
            ell = ceil(F(sum(raw), k))
            j = next(j for j in range(6) if ordered[j]+j <= ell+c)
            need(j<=ell+c and (k-1)+(2*k-ell)+j-1 < 4*k-1,
                 "actual prefix and allowed misses")
    # Test the integral and discrete optimal-prefix certificate at nonintegral kinks.
    for k, h in ((6, 4), (7, 2), (8, 3)):
        for sigma in (9, 20, 51):
            a = F(sigma, 2*(sigma-1))
            d = a*a/(2*(1-a))
            kink = a*h/(1-a)
            area = kink*kink/2+a*(k*k-kink*kink)/2 + a*h*(k-kink)
            mean = a*k/2+a*h-d*h*h/k
            need(area == k*mean and 0 < kink < k, "prefix integral")
            for raw in combinations(range(k+4), 4):
                # Stars and bars bijection onto nondecreasing values in [0,k].
                b = sorted((value-i for i, value in enumerate(raw)), reverse=True)
                if b[0] == k:
                    continue
                ell = F(sum(b), k)
                b.append(0)
                need(any(b[j]+min(j, a*(j+h)) <= ell+mean for j in range(5)),
                     "reserved-prefix witness")
    for s in range(1, 51):
        palette = max(2*s+1, 3*s-1)
        for b in range(s):
            max_originals = (2*s*s-b)//s
            need(b+max_originals < palette, "all original constraints for promotions")
        if s >= 2:
            need(palette == 3*(s+1)-4, "cluster palette")
    for t in range(2, 301):
        p = t+1
        direct = max(3*t+2, ceil(F(31*p, 2))-3)
        split = 15*p+11
        need(direct >= F(31*p, 2)-3 and direct >= 3*t+2, "BKMM threshold")
        need(split == (p-3)+14*p+14 and split >= max(3*t+1, F(27*p, 2)),
             "two treewidth ranges at a common connectivity")
        need(3*min(direct, split)-4 <= 45*t+74, "uniform clustered palette")


def finite_interfaces():
    # All five-vertex graphs with left interior {0}, separator {1,2}, right {3,4}.
    left, sep, right = 1, 6, 24
    pairs = [e for e in combinations(range(5), 2) if not (e[0] == 0 and e[1] >= 3)]
    merged = 0
    remote_needed = False
    for code in range(1 << len(pairs)):
        adj = adjacency(5, [p for i, p in enumerate(pairs) if (code >> i) & 1])
        for oracle in subset_masks(31):
            if not independent(adj, oracle):
                continue
            fixed_first = oracle & (left | sep)
            remote = oracle & right
            for first in subset_masks(left | sep):
                if (first & fixed_first) != fixed_first or not independent(adj, first):
                    continue
                if first & sep & neighbors_of(adj, remote):
                    remote_needed = True
                    continue
                fixed_second = remote | (first & sep)
                need(independent(adj, fixed_second), "separator oracle agreement")
                for extra in subset_masks(right & ~remote):
                    if independent(adj, fixed_second | extra):
                        need(independent(adj, first | remote | extra), "merged independent set")
                        merged += 1
    need(remote_needed and merged > 1000, "actual separator branches")

    # X={0,1}, ordinary Y={2}, reserved Y={3}, monitored R={4}, ordinary R={5}.
    # Enumerate all marks, both coin values and all legal X responses.
    adj = adjacency(6, [(0, 1), (0, 3), (0, 4), (1, 4), (0, 5),
                        (0, 2), (2, 3), (3, 4), (2, 5), (4, 5)])
    for marked in subset_masks(63):
        for coin in (0, 1):
            for picked in subset_masks((marked & 3) if coin else 0):
                if not independent(adj, picked):
                    continue
                for i in (3, 2):
                    if i == 3 and not coin:
                        continue
                    if (marked >> i) & 1 and not (adj[i] & picked):
                        picked |= 1 << i
                blocked = neighbors_of(adj, picked)
                need(coin or not (blocked & 16), "all monitored neighbors paint on heads")
                residual = marked & 48 & ~blocked
                for response in subset_masks(residual):
                    if independent(adj, response):
                        need(independent(adj, response | picked), "strong-deletion union")

    # Binomial high/low counts with a predictable oracle, exact finite distribution.
    p, tokens, q = F(3, 8), 8, 2
    two_sided = F(0)
    for tape in product((0, 1), repeat=tokens):
        heads = sum(tape)
        if q <= heads <= 2*q:
            two_sided += p**heads*(1-p)**(tokens-heads)
    need(F(0)<two_sided<1 and p == F(3, 2)*q/tokens, "finite round-splitting event")


def finite_games():
    pairs = list(combinations(range(4), 2))
    counts = Counter()
    for mask in range(1 << len(pairs)):
        edges = [edge for i, edge in enumerate(pairs) if (mask >> i) & 1]
        adj = adjacency(4, edges)
        play = paint_game(adj)
        z = next(k for k in range(1, 5) if play((k,)*4))
        counts[z] += 1
        dens = max(F(sum(1 for a, b in edges if ((sub >> a) & (sub >> b) & 1)),
                     popcount(sub)) for sub in range(1, 16))
        min_out = 4
        best_at = 5
        for orient in range(1 << len(edges)):
            arcs = [(b, a) if orient & (1 << i) else (a, b) for i, (a, b) in enumerate(edges)]
            maximum = max(sum(tail == v for tail, _ in arcs) for v in range(4))
            min_out = min(min_out, maximum)
            parity = 0
            for chosen in subset_masks((1 << len(arcs))-1):
                balance = [0]*4
                for i in bits(chosen):
                    tail, head = arcs[i]
                    balance[tail] -= 1
                    balance[head] += 1
                if not any(balance):
                    parity += (-1)**popcount(chosen)
            if parity:
                best_at = min(best_at, maximum+1)
        need(min_out == ceil(dens) and best_at >= 1+min_out, "Hakimi and AT")
        need(z <= best_at, "four-vertex paint game")
    need(sum(counts.values()) == 64 and counts[1] == counts[4] == 1, "game census")
    for parts in (2, 3):
        edges = [(i, j) for i, j in combinations(range(2*parts), 2) if i//2 != j//2]
        play = paint_game(adjacency(2*parts, edges))
        need(play((parts,)*(2*parts)) and not play((parts-1,)*(2*parts)), "online prefix graph")
    return counts


def finite_flows():
    # Enumerate systems directly; this check does not reuse the residual-flow proof.
    mandatory = [(0, 3), (3, 5), (1, 4), (4, 6)]
    optional = [(0, 4), (1, 3), (2, 3), (2, 4), (2, 6), (3, 4), (3, 6), (4, 5)]
    examined = 0
    for code in range(1 << len(optional)):
        edges = mandatory + [e for i, e in enumerate(optional) if code & (1 << i)]
        adj = adjacency(7, edges)
        starts, ends = {0, 1, 2}, {5, 6}

        def paths(start):
            def grow(path):
                if path[-1] in ends:
                    yield path
                else:
                    for nxt in bits(adj[path[-1]]):
                        if nxt not in path and nxt not in starts:
                            yield from grow(path+(nxt,))
            return list(grow((start,)))

        wp = paths(0)
        cp = paths(1)+paths(2)
        for first in wp:
            if len(first) != min(map(len, wp)):
                continue
            zero = set(first) | ends
            pairs = [(w, c) for w in wp for c in cp if set(w).isdisjoint(c)]
            if not pairs:
                continue

            def charged(pair):
                return set().union(*pair) - zero

            minimum = min(len(charged(pair)) for pair in pairs)
            valid = False
            for pair in pairs:
                charged_set = charged(pair)
                if len(charged_set) != minimum:
                    continue
                inside = charged_set - {1, 2}
                active = set().union(*pair)
                unused = {1, 2} - active
                exceptions = {v for v in inside if any(adj[c] & (1 << v) for c in unused)}
                if len(exceptions) > 1:
                    continue
                if any(sum((v in charged_set) and bool(adj[x] & (1 << v)) for v in path)>3
                       for x in set(range(7))-zero-active-{1, 2} for path in pair):
                    continue
                allowed = sum(1 << v for v in inside)
                if any(sum(1 for a, b in edges if (sub >> a) & (sub >> b) & 1)>popcount(sub)
                       for sub in subset_masks(allowed)):
                    continue
                valid = True
                break
            need(valid, "minimum mixed system with weighted phase bound")
            examined += 1
    need(examined >= 256, "flow census nonvacuous")
    return examined


def finite_covers():
    # All partial matchings between two binary fibers and all four edge choices on C4.
    possible = [(0, 0), (0, 1), (1, 0), (1, 1)]
    matchings = []
    for mask in range(16):
        matching = {possible[i] for i in bits(mask)}
        if (len({a for a, _ in matching}) == len(matching) ==
                len({b for _, b in matching})):
            matchings.append(matching)
    cycle = [(0, 1), (1, 2), (2, 3), (3, 0)]
    bad = 0
    for choices in product(matchings, repeat=4):
        def conflicts(labels):
            return [(a, b) for (a, b), matches in zip(cycle, choices)
                    if (labels[a], labels[b]) in matches]
        proper = False
        defect_one = False
        for labels in product((0, 1), repeat=4):
            cl = conflicts(labels)
            if not cl:
                proper = True
            if all(sum(v in edge for edge in cl) <= 1 for v in range(4)):
                defect_one = True
        bad += not proper
        need(defect_one, "partial binary correspondence cover")
    need(len(matchings) == 7 and bad == 8, "all 2401 covers and twisted cycle obstruction")

    # A neighbor forbids at most one local label, with -1 for no matched label.
    for k in range(2, 6):
        for ell in range(k, k+3):
            d = ell-k+1
            # Distinct local states up to permuting neighbors, including unused degree.
            def sorted_states(length, minimum=-1):
                if not length:
                    yield ()
                else:
                    for first in range(minimum, k):
                        for tail in sorted_states(length-1, first):
                            yield (first,)+tail
            for state in sorted_states(ell):
                if state.count(0) == d+1:
                    need(any(i not in state for i in range(1, k)), "light-edge recoloring")

    def cone(level, defect):
        if level == 1:
            return 1, []
        n, child = cone(level-1, defect)
        order = 1+(defect+1)*n
        edges = [(0, v) for v in range(1, order)]
        for j in range(defect+1):
            offset = 1+j*n
            edges.extend((a+offset, b+offset) for a, b in child)
        return order, edges

    for level, d in ((2, 3), (3, 1), (3, 2), (4, 0)):
        n, edges = cone(level, d)
        adj = adjacency(n, edges)
        for lab in product(range(level-1), repeat=n):
            need(any(sum(lab[w] == lab[v] for w in bits(adj[v])) > d for v in range(n)),
                 "identity-cover sharpness")
    # Every sufficiently large arithmetic instance uses the s>=2 branch with large side 1.
    for t in range(2, 20):
        for bound in (4*t, 60*(t+1)):
            ell = ((bound-t)*bound)//2+bound
            need(ell >= t and ell-(ell-t+2) == t-2, "explicit defect bound")
    return len(matchings)**4


def proper_template_example():
    # Two copies of K5 with a two-vertex separator. There are eight vertices,
    # so the k=3 small-order base does not apply to the whole graph.
    left, right = {0, 1, 2, 3, 4}, {0, 1, 5, 6, 7}
    edges = sorted(set(combinations(sorted(left), 2)) | set(combinations(sorted(right), 2)))
    k, palette = 3, 11
    separator = {0, 1}
    prescribed = {2: 0, 5: 0}
    original_bans = {v: ({7, 8} if v in separator else {9})
                     for v in (left | right)-prescribed.keys()}
    need(8 > 2*k and len(separator) < k and palette == 4*k-1, "proper template instance")
    need(k*len(prescribed)+sum(map(len, original_bans.values())) <= 2*k*k, "template cost")
    cases = 0
    promotion_sizes = set()
    for code in range(512):
        # Permutations can be restricted on one input label, giving partial
        # matchings as well as perfect ones. Exercise a missing prescribed pair.
        matches = {}
        for i, (v, w) in enumerate(edges):
            shift = ((code >> (i % 9)) + 2*i) % palette
            omitted = 0 if code & (1 << ((i+1) % 9)) else -1
            matches[v, w] = {(a, (a+shift) % palette) for a in range(palette) if a != omitted}

        def at(v, w, label):
            if v < w:
                return {a for a, b in matches.get((v, w), ()) if b == label}
            return {b for a, b in matches.get((w, v), ()) if a == label}

        def color(v, fixed, bans):
            forbidden = set(bans)
            for w, label in fixed.items():
                forbidden.update(at(v, w, label))
            return next(c for c in range(palette) if c not in forbidden)

        enlarged = {v: original_bans[v] | at(v, 5, prescribed[5]) for v in separator}
        promoted = {v for v in separator if len(enlarged[v]) >= k}
        promotion_sizes.add(len(promoted))
        first = {2: prescribed[2]}
        for v in sorted(promoted):
            first[v] = color(v, first, enlarged[v])
        for v in sorted(left-first.keys()):
            first[v] = color(v, first, enlarged.get(v, original_bans[v]))
        second = {0: first[0], 1: first[1], 5: prescribed[5]}
        for v in sorted(right-second.keys()):
            second[v] = color(v, second, original_bans[v])
        result = {**first, **second}
        need(all(result[v] == val for v, val in prescribed.items()), "proper prescriptions")
        need(all(result[v] not in bans for v, bans in original_bans.items()), "proper bans")
        need(all((result[v], result[w]) not in matches[v, w] for v, w in edges),
             "proper two-side transversal")
        cases += 1
    need(promotion_sizes == {0, 1, 2}, "all proper promotion counts attained")

    # A vertex-sum of two K8s has paint and DP numbers exactly 8 by the all-
    # identity cover and clique lower bounds, and the seven-degeneracy order.
    # This exercises the extraction interface at the nonvacuous entry z=4k.
    pieces = (set(range(8)), {0, *range(8, 15)})
    graph = adjacency(15, set().union(*(set(combinations(sorted(c), 2)) for c in pieces)))
    remaining = (1 << 15)-1
    degeneracy = 0
    while remaining:
        v = min(bits(remaining), key=lambda w: popcount(graph[w] & remaining))
        degeneracy = max(degeneracy, popcount(graph[v] & remaining))
        remaining ^= 1 << v
    need(degeneracy == 7 and len(list(component_masks(graph, ((1 << 15)-1) ^ 1))) == 2,
         "actual cut and matching upper/lower bounds")
    for piece in pieces:
        mask = sum(1 << v for v in piece)
        need(all(popcount(graph[v] & mask) == 7 for v in piece), "induced clique witness")
        need(all(len(list(component_masks(graph, mask ^ (1 << v)))) == 1 for v in piece)
             and 8 >= 8-2*2-ceil(F(2, 2))+1, "proper extraction witness")
    return cases


def cluster_example():
    # Two K4s joined on {0,1}. The boundary promotions can conflict with each other.
    cliques = [{0, 1, 2, 3}, {0, 1, 4, 5}]
    edges = sorted(set().union(*(set(combinations(sorted(c), 2)) for c in cliques)))
    adj = adjacency(6, edges)
    s, palette = 2, 5
    promotion_conflict_seen = False
    checks = 0
    for code in range(1 << len(edges)):
        shifts = {edge: (code >> i) & 1 for i, edge in enumerate(edges)}

        def forbidden_at(v, w, label):
            edge = min(v, w), max(v, w)
            if edge not in shifts:
                return set()
            shift = shifts[edge]
            return {(label+(shift if w < v else -shift)) % palette}

        def avoid(v, prescribed, bans):
            excluded = set(bans)
            for w, label in prescribed.items():
                excluded |= forbidden_at(v, w, label)
            return next(i for i in range(palette) if i not in excluded)

        a = {2: 0, 4: 0}
        banned = {v: ({1} if v in (0, 1) else set()) for v in (0, 1, 3, 5)}
        enlarged = {v: banned[v] | forbidden_at(v, 4, a[4]) for v in (0, 1)}
        promoted = [v for v in (0, 1) if len(enlarged[v]) >= s]
        first = {2: a[2]}
        for v in promoted:
            first[v] = avoid(v, a, banned[v])  # other promotions need not be excluded
        first_fixed = dict(first)
        for v in sorted(cliques[0]-first_fixed.keys()):
            first[v] = avoid(v, first_fixed, enlarged.get(v, banned[v]))
        second_fixed = {0: first[0], 1: first[1], 4: a[4]}
        combined = dict(first)
        combined[4] = a[4]
        combined[5] = avoid(5, second_fixed, banned[5])
        bad_edges = [(v, w) for v, w in edges
                     if combined[v] in forbidden_at(v, w, combined[w])]
        need(all(combined[v] not in bans for v, bans in banned.items()), "original bans")
        need(all((v in a) == (w in a) for v, w in bad_edges), "prescribed boundary")
        conflict_graph = adjacency(6, bad_edges)
        free = 63 & ~sum(1 << v for v in a)
        need(max(popcount(c) for c in component_masks(conflict_graph, free)) <= 4,
             "clustered merge")
        if len(promoted) == 2 and (0, 1) in bad_edges:
            promotion_conflict_seen = True
        checks += 1
    need(promotion_conflict_seen and not independent(adj, 3), "conflicting promotions exercised")
    return checks


def run(name, function):
    global SECTION
    SECTION = name
    value = function()
    print(f"PASS  {name} ({CHECKS[name]} checks)")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, metavar="PATH",
                        help="write the deterministic verification summary to PATH")
    args = parser.parse_args()
    CHECKS.clear()
    run("thinning, MGF slack, windows and infinite stage envelopes", analytic_local)
    run("strong deletion and reserved-prefix tails", analytic_deletion)
    run("districts, augmentations and history size", analytic_structure)
    leading = run("separation trees, planes and capacities", analytic_weaving)
    run("finite extremal crossover", lambda: finite_crossover(leading))
    run("predictable tapes, sampler, potential and actual schedules", adaptive_checks)
    run("ordinary and reserved prefix arithmetic", finite_template_arithmetic)
    run("separator and strong-deletion round interfaces", finite_interfaces)
    games = run("exact painting games, orientations and parity", finite_games)
    flows = run("minimum-weight path systems", finite_flows)
    covers = run("partial DP covers, light edges and sharpness", finite_covers)
    proper_covers = run("proper DP separator extensions and extraction", proper_template_example)
    merged_covers = run("clustered correspondence separator extensions", cluster_example)
    run("offline numerical comparison", historical_constants)
    print("Local coefficient 38.177 for ln(H) >= 140; all-order small-graph coefficient 57.")
    print(f"Global leading coefficient {leading}; uniform coefficient {F(15793, 40)}.")
    print(f"Finite witnesses: {sum(games.values())} four-vertex games, {flows} path systems,")
    print(f"  {covers} binary cycle covers, {proper_covers} proper and {merged_covers} clustered merges.")
    summary = {
        "status": "passed",
        "checks_by_section": dict(CHECKS),
        "total_checks": sum(CHECKS.values()),
        "bounds": {
            "paint_number_per_hadwiger_number": str(F(15793, 40)),
            "large_order_leading_coefficient": str(leading),
            "small_graph_per_excluded_order": "38.177",
            "small_graph_log_threshold": 140,
            "uniform_small_graph_per_hadwiger_number": 57,
        },
        "examples": {
            "labeled_graphs_on_four_vertices_by_paint_number": {
                str(k): count for k, count in games.items()
            },
            "minimum_cost_path_instances": flows,
            "binary_cycle_covers": covers,
            "proper_separator_extensions": proper_covers,
            "clustered_separator_extensions": merged_covers,
        },
        "scope": "Exact arithmetic and finite examples. Universal statements have analytic proofs.",
    }
    if args.json:
        args.json.write_bytes((json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    print("PASS  All arithmetic certificates and finite checks.")


if __name__ == "__main__":
    main()
