#!/usr/bin/env python3
"""Rational estimates and finite graph checks for linear paintability.

Run with Python 3.8 or later. The JSON report records exact bounds and finite
test counts. The graph-theoretic and probabilistic arguments are in the paper.
"""

import argparse
import json
from collections import Counter, deque
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
from math import ceil, comb, isqrt
from pathlib import Path

CHECKS = Counter()
SECTION = ""


def check(condition, description):
    if not condition:
        raise AssertionError(f"{SECTION}: {description}")
    CHECKS[SECTION] += 1


GRID = 10**35


@lru_cache(None)
def exp_bounds(x):
    """Enclose exp(x) by range reduction, Taylor bounds and outward squaring."""
    x = F(x)
    if x < 0:
        l, h = exp_bounds(-x)
        return 1 / h, 1 / l
    s = 0
    while x > F(1, 2):
        x /= 2
        s += 1
    t = v = F(1)
    for i in range(1, 37):
        t *= x / i
        v += t

    def down(z):
        return F(int(z * GRID), GRID)

    def up(z):
        return F(ceil(z * GRID), GRID)

    l, h = down(v), up(v + t * x / 37 / (1 - x / 38))
    for _ in range(s):
        l, h = down(l * l), up(h * h)
    return l, h


def exp_lower(x):
    return exp_bounds(x)[0]


def exp_upper(x):
    return exp_bounds(x)[1]


def sqrt_upper(x):
    v = F(x)
    return F(1 + isqrt(v.numerator * GRID**2 // v.denominator), GRID)


def eventually(rate, u, coeff, power):
    check(
        rate * u >= power and exp_lower(rate * u) > coeff * F(u) ** power,
        "monotone exponential envelope",
    )


def log_upper(x):
    # Enclose a positive logarithm to a thousandth using certified exponentials.
    x = F(x)
    lo, hi = 0, 1000
    while exp_lower(F(hi, 1000)) < x:
        hi *= 2
    while hi - lo > 1:
        m = (hi + lo) // 2
        if exp_lower(F(m, 1000)) >= x:
            hi = m
        else:
            lo = m
    return F(hi, 1000)


U0, U1 = 870, 890
OFF, ON = F("18.011"), F("32.371")
ORDERS = (2, 3, 4, 5, 7, 8, 9)


def local_schedules():
    # Common local estimates for the two stage schedules.
    check(F(".001") ** 2 / (2 * F("1.001")) > F(1, 3 * 10**6), "stage label Chernoff exponent")
    check(F(".999") < 1 - F(".001") / 2, "log(1+theta) lower slope")
    check(2 * 102500000 * 256 * 10**5 * 100 < 10**20, "plane label quota rounding")
    check(F(".001") / (3 * 10**6 * 256) > F(1, 10**13), "one-copy MGF slack")
    K, delta, eps = 1000, F(1, 1000), F(1, 1000)
    hit = F(".19") * (1 + F(1, 16 * 17))
    check(hit < F(".191") and F(".2") - hit > F(".009"), "union probability per vertex")
    check(F(7, 2) * F(".19") / 4 + F(".0001") < F(".167"), "rounded separator hit rate")
    check(F("13.5") * F(".19") / 4 + F(".0001") < F(".642"), "rounded degree hit rate")
    check(
        F(49, 16) * F(".171") < 1 and 1 - 2 * F(".171") > F(".655"), "Nguyen fractional extraction"
    )
    check(
        F(1, 5) + F(2, 7) < F(1, 2) < F(".51") < 1 - F(1, 5) - F(2, 7),
        "reservoir cut matching and both interiors",
    )
    check(F("13.5") * (1 - F(1, 5)) / 2 > F(16, 3), "surviving dense subgraph")
    check(
        F(".999") * F(".10") - F(".655") * hit / 2 > F(".001") and F(".655") - F(".10") > F(".55"),
        "allocated dual margin",
    )
    check(
        1 - exp_upper(-delta) > delta * (1 - delta) and 1 / (2 * F(K + 1) * 1000) > F(1, 3000000),
        "supermartingale and parameter",
    )
    check(F(1, 2) + F(1, 100) < F(55, 100), "line quota including rounding")
    # r >= H/(100000u); next r >= r/256; d <= 1024 H/r <= 1.024e8 u.
    eventually(1, U0, 10**20, 2)
    eventually(F(1, 5), U0, 2, 0)
    eventually(1, U0, 12 * 10**11, 2)
    eventually(F(3, 5), U0, 12, 1)
    eventually(F(3, 5), U0, 2 * 10**27, 4)
    eventually(F(4, 5), U0, 2 * 10**43, 5)
    check(3 * 10**6 * 256 * 1000 < 10**12, "ordinary test exponent")
    check(F(1, 1000) / (6 * 10**6 * 256) > F(1, 10**13), "allocation test exponent")
    check(F(".648") + F(1, 1000) < F(".655"), "degree-order test margin")
    budgets = {}
    for online, d0, g in ((False, 16, 8), (True, 128, 256)):
        # Actual log demands bounded above on j=0..11. For j>=12,
        # log(d*(d+1)/.19) <= a+b*j, with a,b rounded up.
        a = log_upper(F(d0 * (d0 + 1), 1) / F(".19"))
        slope = log_upper(g * g)
        cut = 12
        nrate = F(1001, 999)
        whole = F(0)
        for j in range(cut):
            d = d0 * g**j
            h = log_upper(F(d * (d + 1), 1) / F(".19"))
            r = 2 if j == 0 else F(4, d0 * g ** (j - 1))
            c = nrate * r * h
            whole += sqrt_upper(c) if online else c
        if online:
            y = F(1, isqrt(g))
            check(y * y * g == 1, "online geometric ratio")
            # sqrt(a+b*j) <= a+b*j.
            tail = (
                sqrt_upper(nrate * F(4 * g, d0))
                * y**cut
                * ((a + slope * cut) / (1 - y) + slope * y / (1 - y) ** 2)
            )
            budget = (1 + eps) * (whole + tail + sqrt_upper(F(1, 50000)) + F(1, 10**7)) ** 2 + F(
                1, 10**7
            )
            check(budget < F("32.37"), "local paint budget")
        else:
            y = F(1, g)
            tail = (
                nrate
                * F(4 * g, d0)
                * y**cut
                * ((a + slope * cut) / (1 - y) + slope * y / (1 - y) ** 2)
            )
            budget = (1 + eps) * (whole + tail + F(1, 50000) + F(1, 10**7)) + F(1, 10**7)
            check(budget < F("18.01"), "local list budget")
        budgets["paint" if online else "list"] = budget
        print("Local", "paint" if online else "list / ordinary", "upper envelope", float(budget))
    eventually(F(1, 2), U0, 10**8, 1)
    eventually(F(1, 10), U0, 10**8, 0)
    return budgets


def routing_estimates():
    u = U0
    check(exp_lower(3) > 20 and F(6400, 1296) > 3, "published incidence constants")
    check(2 * (ON + F(".002")) < 80 and 2 * F("91.01") < 200, "reserved-head tails")
    check(2 * F(1, 10**8) + F(1, 10**8) < F(".001"), "strong deletion finite rounding")
    eventually(F(4, 5), u, 200 * 20, 1)
    # Union of arbitrary active histories, including up to 91 slots.
    eta = F(1, 25)
    check(F(11, 10) * (1 - F(49, 50)) / (F(11, 10) - 1 - eta) < F(1, 2), "sampled path losses")
    check(100 * (6400**2 / eta**2 + 2 / (eta * u)) < 3 * 10**12, "all path exceptions")
    check(
        2 * (F(3, 2) + 6 * F(11, 10)) + F("1.75") < F("17.99") < OFF - F(".001"),
        "sparse phase and peeling at incidence eta=3/4",
    )
    f_bound = 8 * 10**7
    check(6400**2 / F(".75") ** 2 + (1 + 2 / F(".75")) / u < f_bound, "core size")
    snapshot = 91 * f_bound * 10**32 * (10**14 + 11 + 4 * 3 * 10**12)
    check(snapshot < 2 * 10**56, "active size including the entire live round count")
    eventually(F(1, 5), u, 2 * 10**56, 6)
    check(f_bound * (10**38 + 40 + 10 * 3 * 10**12) < 10**50, "one-junction footprint")
    eventually(F(1, 5), u, 10**50, 2)
    eventually(F(1, 10), u, 10**8, 0)
    eventually(F(4, 5), u, 10**5, 1)
    # Density reduction: gamma=beta(1-2/a)-a. Integer density can change beta by <=1/H.
    for a, beta, L in ((13, 16, 10**14),):
        gamma = beta * (1 - F(2, a)) - a
        err = a * 6400 * sqrt_upper(F(2 * beta, L)) + F(2 * a * beta, L * u)
        check(2 * err < gamma, "district density reduction")
    # Offset deletion rule for the bounded-order junction, P <= j <= 10P.
    beta, scale, order = 109, 10**5, 10**38
    err = scale * 6400 * sqrt_upper(F(2 * beta, order)) + F(2 * scale * beta, order * u)
    check(F(".01") - F(2 * beta, scale) - err > F(".005"), "junction density reserve")
    check(F(60 * beta, order) < F(".005"), "contracted vertices cannot exhaust the reserve")
    eventually(1, u, 10**38, 1)
    mu = F("6.49")
    ell = F("2.11")
    check(
        mu >= 2 * ell and mu**2 - 2 * mu * ell > (2 * F("5.12") - mu) ** 2,
        "district dense connected core",
    )
    check(
        F("5.12") - F(".03") > 5 * F("1.01") and F("2.10") - F(".03") > 2 * F("1.01"),
        "district after sampling",
    )
    check(
        F("2.10") * (F(".029")) / 10**14 > F(90, 10**16 * 29),
        "sample forces scheduled small clique",
    )
    check(29**2 < u and F(3, 10**16 * u * u) < F(1, 100), "clique rounding")
    mu = F(16, 3)
    check(mu**2 - 4 * mu == (8 - mu) ** 2 and (mu - 5) * (8 - 2) == 2, "Thomas-Wollan mass")
    check(F("10.67") - F(1, 10**5) > 2 * mu, "junction floor allowance")
    check(
        F("2.2") + F(2, 1000) < F("8.1") and F("3.3") < F("6.6"),
        "one-family interval and exterior bounds for up to 10P paths",
    )
    eventually(1, u, 10**18, 2)


def finite_density():
    # All rows are independent finite-range certificates. The first suffices for the theorem.
    envelopes = {}
    c, freq, reserve = F(6518, 10000), F(193, 200), F(1, 100)
    for D, upper in ((44, 890), (48, 1020), (58, 1520), (66, 2000)):
        k = D // 2
        bad, extra = F(0), F(0)
        for b in range(int(freq * k), 61):
            p = max(c, freq * k / (b + 1)) if b < 60 else c
            if p >= 1:
                continue
            bad = max(bad, exp_upper(F(upper + 10, b)) * (1 - p) ** b)
            extra = max(extra, (b - 1) * (1 - p) * ((2 - 2 * p) * F(100001, 100000)) ** (b - 2))
        envelopes[D, upper] = (bad, extra)
        check(bad < F(".011") and extra < F(".0005"), "finite block and connector table")

        check(F("1.025") * freq + reserve + F(60, 22 * 100000) < 1, "packing and ceilings")
        check(
            F(60**2, 22 * 100000 - 60) < F(1, 2) and exp_upper(F(1, 2)) < 2,
            "conditional pair inflation",
        )
        check(
            (2 * c - 1) * 22 * (reserve - F(1, 22 * 100000)) > F(".066"),
            "common-neighbour reserve mean",
        )
        check(2 * F(".036") ** 2 / (4 * 33 * reserve) > F(".0018"), "reservoir Hoeffding tail")
        check(exp_lower(180) > 1000 * (132 * 100000) ** 2 and 180 > 2, "all reserve tests")
        check(
            F("1.026") * (bad + F(1, 100000)) + F("1.026") ** 2 * exp_upper(-10) < F(".012"),
            "expected discarded blocks",
        )
        check(
            F(".012") / F(".025") + F("1.026") * extra / F(".03") + F(".001") < 1,
            "simultaneous finite choices",
        )
    # n>=22H even in the small-H row, and q<=1.1H+1<=1.6H.
    check(6 * F("1.6") < 22 and 22 * (2 - 1 / c) > 10, "small-range capacity and common neighbours")
    check(exp_upper(F(36, 44 - 6)) < 3, "small-block pair inflation")
    bad = exp_upper(F(265, 100)) * (1 - c) ** 6 + (1 - c) ** 5
    check(
        F("1.6") * bad + F(3, 2) * F("1.6") ** 2 * 100000 * exp_upper(F(-159, 10)) < F(1, 10),
        "small-H uniform deletion budget",
    )
    check(F(88 * 9, 8) == 99, "finite H-1 conversion")
    return envelopes


def extraction(k, P, ordinary):
    if ordinary:
        return 2 * k
    if F(3, 2) * P <= k <= 8 * P:
        A = F(8, 15)
        return (2 + A / 2) * k + A * P - A**2 * P**2 / (2 * (1 - A) * k) + F(1, 10**6) * P
    return F(5, 2) * k


def small_loss(b, ordinary=False):
    b = F(b)
    # b is the overlap budget in multiples of P. Lower integer values only help.
    if b == 0:
        return F(0)
    if b <= 1:
        return F(b)
    cheap = min(F(b), (b + 1) / 2, max(b / 2, b / 3 + 1) if b >= 3 else b)
    if ordinary:
        cheap = min(cheap, b / 3 + F(2, 3), b / 4 + F(13, 12))
    if b > 2:
        cheap = min(cheap, 2 * (1 + log_upper(b / 2)))
    return cheap + F("0.001")


def row(mode, d, rooted):
    P = F(2 if rooted else 1)
    t = d + 1 + int(rooted)
    q = d * d + d + 1
    x = ON if mode == "P" else OFF
    ordinary = mode == "C"
    debit = (
        x * P
        + extraction(2 * P, P, ordinary)
        + small_loss(F(q - 1, 2), ordinary) * P
        + extraction(F(t), P, ordinary)
    )
    # The literal version needs this common raw connectivity even with free erasures.
    literal_best_case = x * P + 2 * (t + (q - 1) * P)
    check(literal_best_case > debit + 3, "uniform raw connectivity versus balanced ownership")
    # For t/P varying on [t/2,t] the reserved formula is available throughout
    # for d<=5 in recursive rows. The top has a single P.
    return t, F(d + 1, q), debit, F("21.34") * (t - 1) + F("2.02") * P, x, P


def recurrence(mode, dr, dt):
    ordinary = mode == "C"
    alpha = F(2) if ordinary else F(5, 2)
    tr, lr, pr, jr, x, Pr = row(mode, dr, True)
    tt, lt, pt, jt, xx, Pt = row(mode, dt, False)
    # Keep at least 0.01 per large label for *all* finite rounding errors.
    pad = F(".01")
    R = max(
        (pr + x * Pr + alpha * tr * lr + pad) / (1 - lr), pr + jr + pad, F("12.6") * (tr - 1) + pad
    )
    check(R >= x * Pr + extraction(2 * Pr, Pr, ordinary) + 33 * Pr, "recursive district")
    check(R - x * Pr >= 36 * Pr + F(1, 10**6), "recursive probe entry")
    check(
        R - (pr - extraction(F(tr), Pr, ordinary)) > 18 * tr + F(1, 10**6),
        "recursive output extraction entry",
    )
    extra = F(0) if ordinary else extraction(F(tt), Pt, False)
    B = extra + max(
        pt + x + (R + alpha * tr) * lt + pad,
        pt + jt + pad,
        F("12.6") * (tt - 1) + pad,
        x + extraction(2 * Pt, Pt, ordinary) + 33,
    )
    check(
        B - extra - x > 36
        and B - extra - pt + extraction(F(tt), Pt, ordinary) > 18 * tt + F(1, 10**6),
        "top entry for both extraction calls",
    )
    check(ordinary or B > 18 * tt + F(1, 10**6), "host extraction entry")
    if ordinary:
        check(2 * B / 27 > tt, "ordinary critical host")
    check(min(lr, lt) > 0 and max(lr, lt) < F(1, 2) and R > 4 * tr, "child root connectivity")
    return R, B


def verify_plane_grid():
    chosen = {}
    for mode in ("C", "L", "P"):
        values = []
        for dt, dr in product(ORDERS, (2, 3, 4, 5)):
            R, B = recurrence(mode, dr, dt)
            values.append((B, dr, dt, R))
        B, dr, dt, R = min(values)
        chosen[mode] = (dr, dt, R, B)
        print(mode, "grid minimum (recursive, top)", (dr, dt), "R, B", float(R), float(B))
        # Traverse by rows for the printed grid, independently of selecting its minimum.
        for recursive_order in (2, 3, 4, 5):
            values_in_row = [
                recurrence(mode, recursive_order, final_order)[1] for final_order in ORDERS
            ]
            print(" ", recursive_order, " ".join(f"{float(value):.3f}" for value in values_in_row))
    return chosen


def field(order):
    p = next(p for p in (2, 3, 5, 7) if order % p == 0)
    degree = {4: 2, 8: 3, 9: 2}.get(order, 1)
    # x^2+x+1, x^3+x+1 and x^2+1 over the corresponding prime field.
    rel = {4: (1, 1), 8: (1, 1, 0), 9: (1, 0)}.get(order, ())

    def digits(a):
        return [(a // (p**i)) % p for i in range(degree)]

    def encode(v):
        return sum((a % p) * p**i for i, a in enumerate(v))

    def add(a, b):
        return encode([x + y for x, y in zip(digits(a), digits(b))])

    def mul(a, b):
        poly = [0] * (2 * degree - 1)
        for i, x in enumerate(digits(a)):
            for j, y in enumerate(digits(b)):
                poly[i + j] += x * y
        for i in range(len(poly) - 1, degree - 1, -1):
            for k, c in enumerate(rel):
                poly[i - degree + k] -= poly[i] * c
        return encode(poly[:degree])

    for a in range(1, order):
        check(len({mul(a, b) for b in range(order)}) == order, "finite-field inverse")
    return add, mul


def designs():
    for d in ORDERS:
        add, mul = field(d)
        q = d * d + d + 1
        lines = [
            {x * d + add(mul(s, x), b) for x in range(d)} | {d * d + s}
            for s, b in product(range(d), repeat=2)
        ]
        lines += [{x * d + y for y in range(d)} | {d * d + d} for x in range(d)]
        lines += [set(range(d * d, q))]
        check(len(lines) == q and all(len(L) == d + 1 for L in lines), "plane orders")
        check(all(len(L & M) == 1 for L, M in combinations(lines, 2)), "line pairs")
        check(
            all(sum(i in L and j in L for L in lines) == 1 for i, j in combinations(range(q), 2)),
            "point pairs",
        )
        base = F(d + 1, q)
        # Compare equal losses with the actual certified costs of erasing
        # i(p-1) vertices in literal sequential slots. Equalise load cost
        # plus erasure debt. The positive scale ensures feasible point loads.
        plans = [[base] * q]
        P = 101
        for ordinary in (False, True):
            debts = [small_loss(F(i * (P - 1), P), ordinary) for i in range(q)]
            mean = sum(debts) / q
            scale = 2 * q * q * (1 + max(debts))
            loads = [base + (mean - cost) / scale for cost in debts]
            check(
                all(scale * load + cost == scale * base + mean for load, cost in zip(loads, debts)),
                "sequential erasure equalisation",
            )
            plans.append(loads)
        for loads in plans:
            weights = [(sum(loads[i] for i in L) - 1) / d for L in lines]
            check(min(weights) > 0 and sum(weights) == 1, "feasible unequal slot loads")
            check(
                all(sum(w for w, L in zip(weights, lines) if i in L) == loads[i] for i in range(q)),
                "incidence inverse",
            )
            for n in (1, d + 1, q - 1, 83, 10**7 + 17, 10**100 + 37):
                nums = [int(n * w) for w in weights]
                inds = sorted(range(q), key=lambda i: n * weights[i] - nums[i], reverse=True)
                for i in inds[: n - sum(nums)]:
                    nums[i] += 1
                check(
                    sum(nums) == n
                    and all(
                        abs(sum(c for L, c in zip(lines, nums) if i in L) - n * v) < d + 1
                        for i, v in enumerate(loads)
                    ),
                    "finite label rounding",
                )


def separation_states():
    for N, q in product(range(1, 5), range(2, 6)):
        states = [v for s in range(q) for v in product(range(N), repeat=s)]

        def rank(v):
            return sum((t + 1) * (N + 1) ** (q - 1 - i) for i, t in enumerate(v))

        seen = {()}
        for v in sorted(states, key=rank):
            check(v in seen, "every abstract state reached")
            moves = []
            if len(v) + 1 < q:
                moves.append(v + (0,))
            for r, t in enumerate(v):
                if t + 1 < N:
                    moves.append(v[:r] + (t + 1,))
            for w in moves:
                check(rank(v) < rank(w) < (N + 1) ** q, "lexicographic step")
                seen.add(w)
            check(sum(t + 1 for t in v) <= q * N, "live footprint measure")
    # Actual induced regions and saved shortest systems on a complete graph, p=2.
    # Regions can be chosen from the pools given below. Paths of later slots can
    # visit earlier unoccupied carrier vertices. Keep full (untrimmed) footprints.
    G = set(range(70))
    slots = []
    events = []

    def step(C, tips, district):
        used = set().union(*(f for _, f, _, _ in slots)) if slots else set()
        check(C <= G - used, "candidate off every saved footprint")
        r = next((i for i, (J, _, _, _) in enumerate(slots) if len(C & J) >= 2), len(slots))
        if r == len(slots):
            earlier = slots[:]
            new = set(tips)
            footprint = new.copy()
            event = "append"
        else:
            J, f, w, D = slots[r]
            earlier = slots[:r]
            new = set(tips)
            check(new <= C & J and len(D) >= 4 and len(w) == 2, "augmentation witness")
            # K70: the four length-one paths have distinct ends in the saved district.
            pairs = list(zip(sorted(w) + sorted(new), sorted(D)[:4]))
            check(len(set(x for pair in pairs for x in pair)) == 8, "disjoint mixed paths")
            footprint = f | new
            event = "truncate" if len(slots) > r + 1 else "advance"
        clean = C - set().union(*(J for J, _, _, _ in earlier)) if earlier else C
        check(len(C - clean) <= r and new <= clean, "least-index retained tips and erasures")
        newD = set(district)
        check(newD <= clean - new and len(newD) == 4, "valid new district")
        slots[:] = earlier + [(clean, footprint | newD, new, newD)]
        check(
            all(not a[1] & b[1] and not a[0] & b[0] for a, b in combinations(slots, 2)),
            "pairwise disjoint footprints and literal regions",
        )
        events.append(event)

    step(set(range(20)), {0, 1}, {2, 3, 4, 5})
    step({19} | set(range(20, 38)), {20, 21}, {22, 23, 24, 25})
    step({18, 37} | set(range(38, 52)), {38, 39}, {40, 41, 42, 43})
    step({6, 7, 8, 9, 10, 11, 12, 26, 27, 44, 45}, {6, 7}, {8, 9, 10, 11})
    check(
        events == ["append", "append", "append", "truncate"] and len(slots) == 1,
        "discard two live suffixes",
    )
    # Five joined four-cliques provide a 4-connected younger carrier.
    # Two unused vertices of the older clique give strictly shorter routes
    # from the new tips to their new district than any route inside the carrier.
    layers = [set(range(4 * i, 4 * i + 4)) for i in range(5)]
    old = set(range(20, 28))
    old_tips, old_district = {20, 21}, set(range(22, 26))
    young = set.union(*layers)
    edges = {tuple(sorted(e)) for L in layers + [old] for e in combinations(L, 2)}
    edges.update((x, y) for a, b in zip(layers, layers[1:]) for x in a for y in b)
    edges.update({(0, 26), (16, 26), (1, 27), (17, 27)})
    nbr = {v: set() for v in old | young}
    for x, y in edges:
        nbr[x].add(y)
        nbr[y].add(x)

    def distances(starts, allowed):
        dist = {v: 0 for v in starts}
        queue = deque(starts)
        while queue:
            x = queue.popleft()
            for y in (nbr[x] & allowed) - dist.keys():
                dist[y] = dist[x] + 1
                queue.append(y)
        return dist

    old_snapshot = old_tips | old_district
    saved = [(0, 26, 16), (1, 27, 17)]
    used = set()
    for path in saved:
        allowed = (old | young) - old_snapshot
        check(
            all(y in nbr[x] for x, y in zip(path, path[1:])) and set(path) <= allowed,
            "younger route uses admissible edges",
        )
        check(
            distances(layers[-1], allowed)[path[0]] == len(path) - 1
            and distances(layers[-1], young)[path[0]] == 4,
            "strict global shortcut",
        )
        check(
            not used.intersection(path) and bool(set(path) & (old - old_snapshot)),
            "disjoint globally shortest paths through unused older vertices",
        )
        used.update(path)
    check(
        len(distances(old_tips, old)) == len(old) and used & old == {26, 27},
        "discarding the younger history restores the complete older carrier",
    )
    # In a complete join of a 4p-clique separator with two disjoint cliques, deletion
    # of the separator strands the roots on the left. The host is 4p-connected.
    for p in (1, 2, 3):
        S = set(range(4 * p))
        L = set(range(4 * p, 7 * p))
        R = set(range(7 * p, 10 * p))
        edges = set(combinations(sorted(S | L), 2)) | set(combinations(sorted(S | R), 2))
        check(
            all(tuple(sorted((s, v))) in edges for s in S for v in L | R)
            and not any((l, r) in edges for l in L for r in R),
            "shared-root counterexample",
        )


def finite_paths():
    # All 256 variants of a two-start augmentation; costs, neighbourhoods and
    # hereditary density checked on the graph itself.
    mandatory = {(0, 3), (3, 5), (1, 4), (4, 6)}
    opts = ((0, 4), (1, 3), (2, 3), (2, 4), (2, 6), (3, 4), (3, 6), (4, 5))
    total = 0
    for mask in range(256):
        edges = mandatory | {e for j, e in enumerate(opts) if mask >> j & 1}
        nbr = {i: set() for i in range(7)}
        for u, v in edges:
            nbr[u].add(v)
            nbr[v].add(u)

        def paths(path):
            if path[-1] in {5, 6}:
                yield path
            else:
                for v in sorted(nbr[path[-1]] - set(path) - {0, 1, 2}):
                    yield from paths(path + (v,))

        first = list(paths((0,)))
        choices = [
            (w, c) for w in first for s in (1, 2) for c in paths((s,)) if not set(w) & set(c)
        ]
        for Q in (q for q in first if len(q) == min(map(len, first))):
            zero = set(Q) | {5, 6}

            def charged(pair):
                return (set(pair[0]) | set(pair[1])) - zero

            cost = min(map(lambda p: len(charged(p)), choices))
            for pair in choices:
                if len(charged(pair)) != cost:
                    continue
                active = set(pair[0]) | set(pair[1])
                Y = charged(pair) - {1, 2}
                unused = {1, 2} - active
                exc = {v for v in Y if nbr[v] & unused}
                if len(exc) > 1 or any(
                    len(nbr[x] & charged(pair) & set(P)) > 3
                    for P in pair
                    for x in set(nbr) - active - zero - {1, 2}
                ):
                    continue
                if all(
                    sum(u in A and v in A for u, v in edges) <= len(A)
                    for k in range(len(Y) + 1)
                    for A in combinations(Y, k)
                ):
                    check(
                        not any(nbr[v] & (Y - exc) for v in unused),
                        "outside history inside unused C",
                    )
                    break
            else:
                raise AssertionError("weighted path witness")
            total += 1
    check(total >= 256, "mixed path census")
    return total


def ownership():
    # Each mask records the exact set of carriers containing a contested vertex.
    masks = (3, 5, 6, 7)
    for counts in product(range(3), repeat=len(masks)):
        vertices = [mask for mask, count in zip(masks, counts) for _ in range(count)]
        states = {(0, 0, 0)}
        for mask in vertices:
            owners = [i for i in range(3) if mask & (1 << i)]
            states = {
                tuple(v + (j == i) for j, v in enumerate(state)) for state in states for i in owners
            }
        totals = [sum(bool(mask & (1 << i)) for mask in vertices) for i in range(3)]
        shares = [
            sum((F(1, bin(mask).count("1")) for mask in vertices if mask & (1 << i)), F(0))
            for i in range(3)
        ]
        overlap = [
            sum(bool(mask & (1 << i)) * (bin(mask).count("1") - 1) for mask in vertices)
            for i in range(3)
        ]
        feasible = [st for st in states if all(st[i] >= int(shares[i]) for i in range(3))]
        check(
            bool(feasible)
            and all(
                all(totals[i] - st[i] <= ceil(F(overlap[i], 2)) for i in range(3))
                for st in feasible
            ),
            "integral ownership with all two- and three-carrier overlaps",
        )


def unused_start_example():
    # One old terminal w=0 and two allowed new starts 1,2. Either start
    # must use vertex 3, then 4. The unused start sees 3 but does not see 4.
    nbr = ({5}, {3}, {3}, {1, 2, 4}, {3, 6}, {0}, {4})
    district = {5, 6}
    first = (0, 5)

    def enumerate_paths(prefix):
        if prefix[-1] in district:
            yield prefix
            return
        for nxt in nbr[prefix[-1]] - set(prefix) - {0, 1, 2}:
            yield from enumerate_paths(prefix + (nxt,))

    alternatives = [
        (first, path)
        for start in (1, 2)
        for path in enumerate_paths((start,))
        if not set(first).intersection(path)
    ]
    zero = set(first) | district

    def cost(pair):
        return len(set().union(*pair) - zero)

    best = min(map(cost, alternatives))
    for paths in alternatives:
        if cost(paths) != best:
            continue
        used = set().union(*paths)
        charged = used - zero - {1, 2}
        unused = {1, 2} - used
        adjacent = set.union(*(nbr[x] for x in unused)) & charged
        check(
            best == 3 and adjacent == {3} and charged - adjacent == {4},
            "genuine nonempty augmentation exception and later charged vertex",
        )


def completed_model():
    # A sparse graph with four branches grown for three successive districts.
    # The same-level edges certify only the pairs actually scheduled that round.
    p = 4
    branches = [{i} for i in range(p)]
    tips = list(range(p))
    edges, first_used, mixed_used = set(), set(), set()

    def edge(x, y):
        return tuple(sorted((x, y)))

    for round_no, active in enumerate(({0, 1}, {2, 3}, {0, 1, 2, 3})):
        base = p + round_no * (3 * p)
        new_tips = []
        for i, old_tip in enumerate(tips):
            left, right, new = base + 3 * i, base + 3 * i + 1, base + 3 * i + 2
            edges.update({edge(old_tip, left), edge(left, right), edge(right, new)})
            check(
                left not in first_used and not ({left, right} & mixed_used),
                "trimmed first and mixed families disjoint across successive rounds",
            )
            first_used.add(left)
            mixed_used.update((left, right))
            branches[i].update((left, right, new))
            new_tips.append(new)
        for i, j in combinations(active, 2):
            edges.add(edge(base + 3 * i, base + 3 * j))
        tips = new_tips
        check(sum(map(len, branches)) == len(set.union(*branches)), "active model disjointness")
    for branch in branches:
        reached = {next(iter(branch))}
        while True:
            more = reached | {v for v in branch if any(edge(u, v) in edges for u in reached)}
            if more == reached:
                break
            reached = more
        check(reached == branch, "final branch connected")
    check(
        all(
            any(edge(x, y) in edges for x in left for y in right)
            for left, right in combinations(branches, 2)
        ),
        "completed four-branch clique minor",
    )


def finite_list_games():
    # Exact ordinary and painting numbers for all labelled four-vertex graphs.
    # Check every assignment of k-lists from four colours at the painting threshold.
    for graph in range(64):
        edges = [e for i, e in enumerate(combinations(range(4), 2)) if graph & (1 << i)]
        independent = [
            mask
            for mask in range(1, 16)
            if all(not (mask & (1 << a) and mask & (1 << b)) for a, b in edges)
        ]

        @lru_cache(None)
        def ordinary(live):
            if not live:
                return 0
            return 1 + min(
                ordinary(live ^ choice) for choice in independent if choice & live == choice
            )

        @lru_cache(None)
        def wins(tokens):
            live = sum(1 << i for i, t in enumerate(tokens) if t)
            marks = live
            while marks:
                last = sum(1 << i for i, t in enumerate(tokens) if t == 1 and marks & (1 << i))
                replies = (
                    choice
                    for choice in independent
                    if choice & marks == choice and choice & last == last
                )

                def after(choice):
                    return tuple(
                        0 if choice & (1 << i) else t - int(bool(marks & (1 << i)))
                        for i, t in enumerate(tokens)
                    )

                if not any(wins(after(choice)) for choice in replies):
                    return False
                marks = (marks - 1) & live
            return True

        paint = next(k for k in range(1, 5) if wins((k,) * 4))
        chrom = ordinary(15)
        # Lists are represented by the set of vertices eligible for each colour.
        palettes = [m for m in range(1, 16) if bin(m).count("1") == paint]

        @lru_cache(None)
        def can_list(lists):
            if not lists:
                return True
            masks = [
                sum(1 << i for i, x in enumerate(lists) if x & (1 << digit)) for digit in range(4)
            ]
            achievable = {0}
            for allowed in masks:
                valid = [0] + [m for m in independent if m & allowed == m]
                achievable = {v | m for m in valid for v in achievable}
            return 15 in achievable

        check(
            1 <= chrom <= paint <= 4 and all(can_list(ls) for ls in product(palettes, repeat=4)),
            "exact finite game and four-colour-list census",
        )
        if graph in (0, 63):
            check(paint == (1 if graph == 0 else 4), "extremal finite games")
        if graph == 45:  # an explicit bipartite four-cycle
            check(chrom == paint == 2, "four-cycle painting threshold")


def reserved_prefix():
    A = F(8, 15)
    for P in range(2, 10):
        for k in range(ceil(3 * F(P) / 2), 8 * P + 1):
            kink = A * P / (1 - A)

            def cost(y):
                return min(y, A * (y + P))

            area = (kink**2 + (k - kink) * (cost(kink) + cost(k))) / 2
            mean = A * k / 2 + A * P - A**2 * P**2 / (2 * (1 - A) * k)
            check(area == k * mean and kink < k, "reserved-prefix exact kink and area")
            for ell in (0, 1, k // 2, k, 2 * k):
                if ell + mean >= k - 1:
                    continue
                forbidden = sum(max(0, F(ell) + mean - cost(j)) for j in range(2 * k))
                check(forbidden >= k * ell, "discrete prefix obstruction bounds available bans")
    check(
        16 * F(1, 15) == 2 * A and 3 * F(1, 10**7) < F(1, 10**6),
        "reserved-head probability and ceiling slack",
    )


def verify_targets(chosen):
    target = {"C": F("99.417"), "L": F("114.047"), "P": F("154.150")}
    certified = {
        "C": (3, 3, F(222901, 1500), F(258483, 2600)),
        "L": (3, 3, F(805448521, 5250000), F(6226957231, 54600000)),
        "P": (4, 4, F(2635912063, 12000000), F(38845797071, 252000000)),
    }
    check(chosen == certified, "exact selected plane orders and manuscript coefficients")
    for mode, (dr, dt, R, B) in chosen.items():
        extra = (1000 + (B + 1000) * exp_upper(-U0)) / (exp_lower(U1 - U0) - exp_upper(-U0))
        check(B + extra < target[mode], "uniform bound relative to h, including all additive terms")
        check(
            88 * 2 < 1000 and 2 * (1 + exp_upper(-U0)) < exp_lower(U1 - U0), "rooted induction base"
        )
        check(F(".01") * 10**9 > (R + 20) * (max(dr, dt) + 1) + 1000, "integer load reserve")
        check(
            target[mode] >= 99 and all(2 ** (H - 1) <= target[mode] * (H - 1) for H in range(2, 9)),
            "finite and elementary H-1 conversion",
        )
    return chosen


def prefix_tail_bounds():
    u = 140
    check(F(9, 16) / (1 - F(9, 16)) == F(9, 7) < F(3, 2), "prefix kink")
    check(2 * (F(9, 8) * F(19, 2) + F(1, 3)) < 24, "reserved-prefix tail")
    check(16 + 128 == 144 and exp_lower(5) > 144, "reserved-prefix test count")
    check(F(4, 5) * u > 1, "prefix tail logarithmic derivative")
    check(exp_lower(F(4, 5) * u) > 72 * u, "prefix tail endpoint")
    check(2 + F(9, 32) + F(3, 8) + F(2, 3 * 10**6) < 3, "reserved loss below 3k")
    check(3 * exp_upper(-74) + exp_upper(-740) < F(1, 10**6), "reserved-prefix final rounding")
    check(F(9, 8) + 1 < 3 and F(2, 8) < 1, "reservation probability and suffix cost")


def verify_printed_tables(chosen, budgets, density_bounds):
    """Check the more tightly rounded entries printed in the paper."""
    check(budgets["list"] < F("18.007"), "list schedule displayed envelope")
    check(budgets["paint"] < F("32.364"), "online schedule displayed envelope")
    table_limits = {
        (44, 890): (".00975", ".000210"),
        (48, 1020): (".00149", ".000080"),
        (58, 1520): (".00048", ".000008"),
        (66, 2000): (".00024", ".000001"),
    }
    check(density_bounds.keys() == table_limits.keys(), "density row parameters")
    for window, (bad, requests) in density_bounds.items():
        bad_limit, request_limit = map(F, table_limits[window])
        check(bad < bad_limit and requests < request_limit, "row-specific probability bounds")
    lower_margins = {"C": (40, 38, 2), "L": (45, 41, 6), "P": (73, 72, 10)}
    for mode, (recursive_order, final_order, R, B) in chosen.items():
        margins = []
        ordinary = mode == "C"
        for rooted, order in ((True, recursive_order), (False, final_order)):
            t, _, cost, _, x, scale = row(mode, order, rooted)
            host_cost = 0 if ordinary else extraction(F(t), scale, False)
            available = R if rooted else B - host_cost
            margins.append(
                (
                    available - (x + 36) * scale,
                    available - x * scale - extraction(2 * scale, scale, ordinary) - 33 * scale,
                    available - cost + extraction(F(t), scale, ordinary) - 18 * t,
                )
            )
        check(
            tuple(int(min(pair)) for pair in zip(*margins)) == lower_margins[mode],
            "printed integer entry margins",
        )
        excess = (1000 + (B + 1000) * exp_upper(-U0)) / (exp_lower(U1 - U0) - exp_upper(-U0))
        check(excess < F(".000003"), "printed H-1 normalization allowance")


def subset_masks(mask):
    sub = mask
    while True:
        yield sub
        if sub == 0:
            break
        sub = (sub - 1) & mask


def popcount(mask):
    return bin(mask).count("1")


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def adjacency(n, edges):
    neighbors = [0] * n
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
        maximal[marks] = [
            s
            for s in subset_masks(marks)
            if ind[s] and all(not ind[s | (1 << i)] for i in bits(marks & ~s))
        ]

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
                new = tuple(
                    0 if chosen & (1 << i) else t - int(bool(missed & (1 << i)))
                    for i, t in enumerate(tokens)
                )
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
    check(set(histogram.values()) == {16} and len(histogram) == 8, "adaptive iid padding")
    check(len(set(unpadded.values())) > 1, "conditioning on observed length can bias")
    # Choosing a single bar after seeing the first coin biases the next eligible
    # mark. If the first is a head, bar it and take the second. Otherwise take
    # the first. A bar fixed before the first coin preserves the fair law.
    postcoin, precoin = Counter(), Counter()
    for first, second in product(range(2), repeat=2):
        postcoin[second if first else first] += 1
        precoin[second] += 1
    check(
        postcoin == {0: 3, 1: 1} and precoin == {0: 2, 1: 2},
        "one adaptive post-coin bar biases the first eligible observation",
    )

    # Exact test of the cap construction on a nonuniform fractional sampler.
    distributions = [(F(1, 3), (0, 1, 2, 3)), (F(1, 3), (4, 5)), (F(1, 3), ())]
    cap, r, K = 2, 3, 1
    mass = Counter()
    for prob, part in distributions:
        if not part:
            mass[()] += prob
        for start in range(0, len(part), cap):
            mass[part[start : start + cap]] += prob
    normalization = 1 + F(1, K)
    mass[()] += normalization - sum(mass.values())
    check(all(value >= 0 and len(block) <= cap for block, value in mass.items()), "capped support")
    for vertex in range(6):
        check(
            sum(value for block, value in mass.items() if vertex in block) / normalization
            == 1 / (r * normalization),
            "exact capped marginal",
        )

    delta, rp, cap = F(1, 4), 4, 2
    alpha = 1 - (1 - delta) / rp
    theta = delta * alpha / cap
    for weights in product((F(0), F(1, 3), F(1)), repeat=4):
        for counters in product(range(2), repeat=4):
            old = [w * alpha ** (2 - c) for w, c in zip(weights, counters)]
            fresh = [w / alpha for w in old]
            drift = sum(fresh) - sum(old)
            mu = sum(fresh) / rp
            check(drift == (1 - delta) * mu, "conditional drift")
            outcomes = ((F(1, 2), F(0)), (F(1, 4), sum(fresh[:2])), (F(1, 4), sum(fresh[2:])))
            upper = sum(prob * exp_upper(theta * (drift - removed)) for prob, removed in outcomes)
            check(upper <= 1 and (mu == 0 or upper < 1), "exact interval one-step MGF")
    # Graduation precedes later painting. Rejection freezes the permanent capital.
    stage, records, painted = [0, 0], [set(), set()], set()
    for selected_stage, exposed, response, legal in (
        (0, {0, 1}, set(), True),
        (1, {0, 1}, {0}, True),
        (2, {1}, set(), False),
    ):
        if not legal:
            break
        for v in exposed:
            check(stage[v] == selected_stage and v not in painted, "reached stage")
            if v in response:
                painted.add(v)
            else:
                records[selected_stage].add(v)
                stage[v] += 1
    check(records == [{0, 1}, {1}] and painted == {0}, "permanent records at abort")

    for p in (F(1, 2), F(1, 7), F(3, 5)):
        for q in range(1, 10):
            b = q - 1

            def future(left, current):
                return sum(
                    comb(left, i) * p**i * (1 - p) ** (left - i) * F(current + i, current + i + 1)
                    for i in range(left + 1)
                )

            check(future(b, 0) == 1 - (1 - (1 - p) ** q) / (q * p), "allocation exact mean")
            for j in range(b):
                for hits in range(j + 1):
                    f0, f1 = future(b - j - 1, hits), future(b - j - 1, hits + 1)
                    check(
                        0 <= f1 - f0 <= 1 and future(b - j, hits) == f0 + p * (f1 - f0),
                        "predictable overlap update",
                    )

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
        check(
            len({field_product(slope, x) for x in range(128)}) == 128,
            "nonzero slopes in the order-128 plane",
        )


def finite_template_arithmetic():
    for k in range(1, 257):
        c = (k + 1) // 2 - 1
        charge = 2 * k + c
        check(2 * charge < 5 * k and 4 * k - 2 < 4 * k - 1, "strict extraction loss")
        for ell in range(2 * k + 1):
            if ell + c < k - 1:
                triangle = (ell + c + 1) * (ell + c + 2) // 2
                check(2 * triangle > (ell + F(k, 2)) ** 2 >= 2 * k * ell, "prefix triangle")
    for k in range(1, 5):
        c = (k + 1) // 2 - 1
        for raw in product(range(k), repeat=5):
            ordered = sorted(raw, reverse=True) + [0]
            ell = ceil(F(sum(raw), k))
            j = next(j for j in range(6) if ordered[j] + j <= ell + c)
            check(
                j <= ell + c and (k - 1) + (2 * k - ell) + j - 1 < 4 * k - 1,
                "actual prefix and allowed misses",
            )
    # Test the integral and discrete optimal-prefix certificate at nonintegral kinks.
    for k, h in ((6, 4), (7, 2), (8, 3)):
        for sigma in (9, 20, 51):
            a = F(sigma, 2 * (sigma - 1))
            d = a * a / (2 * (1 - a))
            kink = a * h / (1 - a)
            area = kink * kink / 2 + a * (k * k - kink * kink) / 2 + a * h * (k - kink)
            mean = a * k / 2 + a * h - d * h * h / k
            check(area == k * mean and 0 < kink < k, "prefix integral")
            for raw in combinations(range(k + 4), 4):
                # Stars and bars bijection onto nondecreasing values in [0,k].
                b = sorted((value - i for i, value in enumerate(raw)), reverse=True)
                if b[0] == k:
                    continue
                ell = F(sum(b), k)
                b.append(0)
                check(
                    any(b[j] + min(j, a * (j + h)) <= ell + mean for j in range(5)),
                    "reserved-prefix witness",
                )
    for s in range(1, 51):
        palette = max(2 * s + 1, 3 * s - 1)
        for b in range(s):
            max_originals = (2 * s * s - b) // s
            check(b + max_originals < palette, "all original constraints for promotions")
        if s >= 2:
            check(palette == 3 * (s + 1) - 4, "cluster palette")
    for t in range(2, 301):
        p = t + 1
        direct = max(3 * t + 2, ceil(F(31 * p, 2)) - 3)
        split = 15 * p + 11
        check(direct >= F(31 * p, 2) - 3 and direct >= 3 * t + 2, "BKMM threshold")
        check(
            split == (p - 3) + 14 * p + 14 and split >= max(3 * t + 1, F(27 * p, 2)),
            "two treewidth ranges at a common connectivity",
        )
        check(3 * min(direct, split) - 4 <= 45 * t + 74, "uniform clustered palette")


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
                check(independent(adj, fixed_second), "separator oracle agreement")
                for extra in subset_masks(right & ~remote):
                    if independent(adj, fixed_second | extra):
                        check(independent(adj, first | remote | extra), "merged independent set")
                        merged += 1
    check(remote_needed and merged > 1000, "actual separator branches")

    # X={0,1}, ordinary Y={2}, reserved Y={3}, monitored R={4}, ordinary R={5}.
    # Enumerate all marks, both coin values and all legal X responses.
    adj = adjacency(
        6, [(0, 1), (0, 3), (0, 4), (1, 4), (0, 5), (0, 2), (2, 3), (3, 4), (2, 5), (4, 5)]
    )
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
                check(coin or not (blocked & 16), "all monitored neighbors paint on heads")
                residual = marked & 48 & ~blocked
                for response in subset_masks(residual):
                    if independent(adj, response):
                        check(independent(adj, response | picked), "strong-deletion union")

    # Binomial high/low counts with a predictable oracle, exact finite distribution.
    p, tokens, q = F(3, 8), 8, 2
    two_sided = F(0)
    for tape in product((0, 1), repeat=tokens):
        heads = sum(tape)
        if q <= heads <= 2 * q:
            two_sided += p**heads * (1 - p) ** (tokens - heads)
    check(F(0) < two_sided < 1 and p == F(3, 2) * q / tokens, "finite round-splitting event")


def finite_games():
    pairs = list(combinations(range(4), 2))
    counts = Counter()
    for mask in range(1 << len(pairs)):
        edges = [edge for i, edge in enumerate(pairs) if (mask >> i) & 1]
        adj = adjacency(4, edges)
        play = paint_game(adj)
        z = next(k for k in range(1, 5) if play((k,) * 4))
        counts[z] += 1
        dens = max(
            F(sum(1 for a, b in edges if ((sub >> a) & (sub >> b) & 1)), popcount(sub))
            for sub in range(1, 16)
        )
        min_out = 4
        best_at = 5
        for orient in range(1 << len(edges)):
            arcs = [(b, a) if orient & (1 << i) else (a, b) for i, (a, b) in enumerate(edges)]
            maximum = max(sum(tail == v for tail, _ in arcs) for v in range(4))
            min_out = min(min_out, maximum)
            parity = 0
            for chosen in subset_masks((1 << len(arcs)) - 1):
                balance = [0] * 4
                for i in bits(chosen):
                    tail, head = arcs[i]
                    balance[tail] -= 1
                    balance[head] += 1
                if not any(balance):
                    parity += (-1) ** popcount(chosen)
            if parity:
                best_at = min(best_at, maximum + 1)
        check(min_out == ceil(dens) and best_at >= 1 + min_out, "Hakimi and AT")
        check(z <= best_at, "four-vertex paint game")
    check(sum(counts.values()) == 64 and counts[1] == counts[4] == 1, "game census")
    for parts in (2, 3):
        edges = [(i, j) for i, j in combinations(range(2 * parts), 2) if i // 2 != j // 2]
        play = paint_game(adjacency(2 * parts, edges))
        check(
            play((parts,) * (2 * parts)) and not play((parts - 1,) * (2 * parts)),
            "online prefix graph",
        )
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
                            yield from grow(path + (nxt,))

            return list(grow((start,)))

        wp = paths(0)
        cp = paths(1) + paths(2)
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
                if any(
                    sum((v in charged_set) and bool(adj[x] & (1 << v)) for v in path) > 3
                    for x in set(range(7)) - zero - active - {1, 2}
                    for path in pair
                ):
                    continue
                allowed = sum(1 << v for v in inside)
                if any(
                    sum(1 for a, b in edges if (sub >> a) & (sub >> b) & 1) > popcount(sub)
                    for sub in subset_masks(allowed)
                ):
                    continue
                valid = True
                break
            check(valid, "minimum mixed system with weighted phase bound")
            examined += 1
    check(examined >= 256, "flow census nonvacuous")
    return examined


def finite_covers():
    # All partial matchings between two binary fibers and all four edge choices on C4.
    possible = [(0, 0), (0, 1), (1, 0), (1, 1)]
    matchings = []
    for mask in range(16):
        matching = {possible[i] for i in bits(mask)}
        if len({a for a, _ in matching}) == len(matching) == len({b for _, b in matching}):
            matchings.append(matching)
    cycle = [(0, 1), (1, 2), (2, 3), (3, 0)]
    bad = 0
    for choices in product(matchings, repeat=4):

        def conflicts(labels):
            return [
                (a, b)
                for (a, b), matches in zip(cycle, choices)
                if (labels[a], labels[b]) in matches
            ]

        proper = False
        defect_one = False
        for labels in product((0, 1), repeat=4):
            cl = conflicts(labels)
            if not cl:
                proper = True
            if all(sum(v in edge for edge in cl) <= 1 for v in range(4)):
                defect_one = True
        bad += not proper
        check(defect_one, "partial binary correspondence cover")
    check(len(matchings) == 7 and bad == 8, "all 2401 covers and twisted cycle obstruction")

    # A neighbor forbids at most one local label, with -1 for no matched label.
    for k in range(2, 6):
        for ell in range(k, k + 3):
            d = ell - k + 1

            # Distinct local states up to permuting neighbors, including unused degree.
            def sorted_states(length, minimum=-1):
                if not length:
                    yield ()
                else:
                    for first in range(minimum, k):
                        for tail in sorted_states(length - 1, first):
                            yield (first,) + tail

            for state in sorted_states(ell):
                if state.count(0) == d + 1:
                    check(any(i not in state for i in range(1, k)), "light-edge recoloring")

    def cone(level, defect):
        if level == 1:
            return 1, []
        n, child = cone(level - 1, defect)
        order = 1 + (defect + 1) * n
        edges = [(0, v) for v in range(1, order)]
        for j in range(defect + 1):
            offset = 1 + j * n
            edges.extend((a + offset, b + offset) for a, b in child)
        return order, edges

    for level, d in ((2, 3), (3, 1), (3, 2), (4, 0)):
        n, edges = cone(level, d)
        adj = adjacency(n, edges)
        for lab in product(range(level - 1), repeat=n):
            check(
                any(sum(lab[w] == lab[v] for w in bits(adj[v])) > d for v in range(n)),
                "identity-cover sharpness",
            )
    # Every sufficiently large arithmetic instance uses the s>=2 branch with large side 1.
    for t in range(2, 20):
        for bound in (4 * t, 60 * (t + 1)):
            ell = ((bound - t) * bound) // 2 + bound
            check(ell >= t and ell - (ell - t + 2) == t - 2, "explicit defect bound")
    return len(matchings) ** 4


def proper_template_example():
    # Two copies of K5 with a two-vertex separator. There are eight vertices,
    # so the k=3 small-order base does not apply to the whole graph.
    left, right = {0, 1, 2, 3, 4}, {0, 1, 5, 6, 7}
    edges = sorted(set(combinations(sorted(left), 2)) | set(combinations(sorted(right), 2)))
    k, palette = 3, 11
    separator = {0, 1}
    prescribed = {2: 0, 5: 0}
    original_bans = {
        v: ({7, 8} if v in separator else {9}) for v in (left | right) - prescribed.keys()
    }
    check(8 > 2 * k and len(separator) < k and palette == 4 * k - 1, "proper template instance")
    check(k * len(prescribed) + sum(map(len, original_bans.values())) <= 2 * k * k, "template cost")
    cases = 0
    promotion_sizes = set()
    for code in range(512):
        # Permutations can be restricted on one input label, giving partial
        # matchings as well as perfect ones. Exercise a missing prescribed pair.
        matches = {}
        for i, (v, w) in enumerate(edges):
            shift = ((code >> (i % 9)) + 2 * i) % palette
            omitted = 0 if code & (1 << ((i + 1) % 9)) else -1
            matches[v, w] = {(a, (a + shift) % palette) for a in range(palette) if a != omitted}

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
        for v in sorted(left - first.keys()):
            first[v] = color(v, first, enlarged.get(v, original_bans[v]))
        second = {0: first[0], 1: first[1], 5: prescribed[5]}
        for v in sorted(right - second.keys()):
            second[v] = color(v, second, original_bans[v])
        result = {**first, **second}
        check(all(result[v] == val for v, val in prescribed.items()), "proper prescriptions")
        check(all(result[v] not in bans for v, bans in original_bans.items()), "proper bans")
        check(
            all((result[v], result[w]) not in matches[v, w] for v, w in edges),
            "proper two-side transversal",
        )
        cases += 1
    check(promotion_sizes == {0, 1, 2}, "all proper promotion counts attained")

    # A vertex-sum of two K8s has paint and DP numbers exactly 8 by the all-
    # identity cover and clique lower bounds, and the seven-degeneracy order.
    # This exercises the extraction interface at the nonvacuous entry z=4k.
    pieces = (set(range(8)), {0, *range(8, 15)})
    graph = adjacency(15, set().union(*(set(combinations(sorted(c), 2)) for c in pieces)))
    remaining = (1 << 15) - 1
    degeneracy = 0
    while remaining:
        v = min(bits(remaining), key=lambda w: popcount(graph[w] & remaining))
        degeneracy = max(degeneracy, popcount(graph[v] & remaining))
        remaining ^= 1 << v
    check(
        degeneracy == 7 and len(list(component_masks(graph, ((1 << 15) - 1) ^ 1))) == 2,
        "actual cut and matching upper/lower bounds",
    )
    for piece in pieces:
        mask = sum(1 << v for v in piece)
        check(all(popcount(graph[v] & mask) == 7 for v in piece), "induced clique witness")
        check(
            all(len(list(component_masks(graph, mask ^ (1 << v)))) == 1 for v in piece)
            and 8 >= 8 - 2 * 2 - ceil(F(2, 2)) + 1,
            "proper extraction witness",
        )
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
            return {(label + (shift if w < v else -shift)) % palette}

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
        for v in sorted(cliques[0] - first_fixed.keys()):
            first[v] = avoid(v, first_fixed, enlarged.get(v, banned[v]))
        second_fixed = {0: first[0], 1: first[1], 4: a[4]}
        combined = dict(first)
        combined[4] = a[4]
        combined[5] = avoid(5, second_fixed, banned[5])
        bad_edges = [(v, w) for v, w in edges if combined[v] in forbidden_at(v, w, combined[w])]
        check(all(combined[v] not in bans for v, bans in banned.items()), "original bans")
        check(all((v in a) == (w in a) for v, w in bad_edges), "prescribed boundary")
        conflict_graph = adjacency(6, bad_edges)
        free = 63 & ~sum(1 << v for v in a)
        check(
            max(popcount(c) for c in component_masks(conflict_graph, free)) <= 4, "clustered merge"
        )
        if len(promoted) == 2 and (0, 1) in bad_edges:
            promotion_conflict_seen = True
        checks += 1
    check(promotion_conflict_seen and not independent(adj, 3), "conflicting promotions exercised")
    return checks


def run(name, function):
    global SECTION
    SECTION = name
    value = function()
    print(f"PASS  {name} ({CHECKS[name]} checks)")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json",
        type=Path,
        metavar="PATH",
        default=Path(__file__).resolve().parents[1] / "verification_summary.json",
        help="output file (defaults to verification_summary.json beside main.tex)",
    )
    args = parser.parse_args()
    CHECKS.clear()
    budgets = run("list and painting schedules", local_schedules)
    run("density reduction, deletion and routing estimates", routing_estimates)
    density_bounds = run("finite density windows", finite_density)
    run("finite planes and integral label loads", designs)
    run("lexicographic separation and frozen carriers", separation_states)
    mixed = run("weighted augmentation on finite graphs", finite_paths)
    run("integral ownership", ownership)
    run("unused start in a mixed linkage", unused_start_example)
    run("completed clique model", completed_model)
    run("four-vertex lists and painting games", finite_list_games)
    run("reserved-prefix area and discrete budget", reserved_prefix)
    chosen = run("plane recurrence and entry conditions", verify_plane_grid)
    run("exact coefficients and normalization", lambda: verify_targets(chosen))
    three_tier_checks = sum(CHECKS.values())

    run(
        "displayed numerical envelopes and margins",
        lambda: verify_printed_tables(chosen, budgets, density_bounds),
    )
    run("reserved-prefix tail bounds", prefix_tail_bounds)
    run("predictable trials, capped samples and overlap", adaptive_checks)
    run("template and reserved-prefix arithmetic", finite_template_arithmetic)
    run("separator and deletion round interfaces", finite_interfaces)
    games = run("painting, orientation and parity", finite_games)
    paths = run("minimum-cost path systems", finite_flows)
    covers = run("partial DP covers, light edges and sharpness", finite_covers)
    proper = run("proper DP separator extensions and extraction", proper_template_example)
    clustered = run("clustered correspondence separator extensions", cluster_example)
    names = {"C": "ordinary", "L": "list", "P": "paint"}
    uniform = {"C": "99.417", "L": "114.047", "P": "154.150"}
    bounds = {}
    for mode, (recursive, final, coefficient, leading) in chosen.items():
        bounds[names[mode]] = {
            "recursive_plane": recursive,
            "top_plane": final,
            "rooted_leading": str(coefficient),
            "large_order_leading": str(leading),
            "uniform_per_hadwiger_number": uniform[mode],
        }
    summary = {
        "bounds": bounds,
        "small_graph": {
            "log_threshold": U0,
            "order_exponent": "6/5",
            "list_per_excluded_order": "18.01",
            "paint_per_excluded_order": "32.37",
        },
        "density_windows": [list(pair) for pair in sorted(density_bounds)],
        "checks_by_section": dict(CHECKS),
        "total_checks": sum(CHECKS.values()),
        "three_tier_checks": three_tier_checks,
        "examples": {
            "plane_order_combinations": 84,
            "mixed_path_instances": mixed,
            "minimum_cost_path_instances": paths,
            "binary_cycle_covers": covers,
            "proper_separator_extensions": proper,
            "clustered_separator_extensions": clustered,
            "labeled_four_vertex_graphs_by_paint_number": dict(games),
        },
        "scope": "Exact numerical bounds and finite examples. General graph and game arguments are analytic.",
        "status": "passed",
    }
    args.json.write_bytes((json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("ascii"))
    print(f"PASS  {three_tier_checks} three-tier checks; {sum(CHECKS.values())} checks in total.")


if __name__ == "__main__":
    main()
