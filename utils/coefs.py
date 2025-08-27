import numpy as np
from itertools import combinations


def get_raw_ypsilon(x, eta):
    p = 1
    for e in eta:
        p *= x - e
    return np.sqrt(p)


def get_refined_ypsilon(yps_raw):
    yps_ref = yps_raw.copy()

    for n in range(1, len(yps_raw)):
        if np.abs(yps_ref[n - 1] + yps_ref[n]) < abs(yps_ref[n - 1] - yps_ref[n]):
            yps_ref[n] = -yps_ref[n]

    return yps_ref


def p(zero, pole):
    a = pole.x
    Yps_a = pole.y

    z = zero.x
    Yps_z = zero.y

    return (Yps_z + Yps_a) ** 2 / (z - a) ** 2


def g(zero, pole):
    a = pole.x
    Yps_a = pole.y

    z = zero.x
    Yps_z = zero.y

    return (Yps_z + Yps_a) / (z - a)


def get_coefficients(pole1, pole2, zero1, zero2, eta):
    c1 = -np.sum(eta)
    c2 = sum(a * b for a, b in combinations(eta, 2))
    c3 = -sum(a * b * c for a, b, c in combinations(eta, 3))

    a_0 = pole1.x
    Upsilon_a = pole1.y

    b_0 = pole2.x
    Upsilon_b = pole2.y

    z1 = zero1.x
    z2 = zero2.x

    p1z1 = p(zero1, pole1)
    p1z2 = p(zero2, pole1)
    p2z1 = p(zero1, pole2)
    p2z2 = p(zero2, pole2)
    g1z1 = g(zero1, pole1)
    g1z2 = g(zero2, pole1)
    g2z1 = g(zero1, pole2)
    g2z2 = g(zero2, pole2)

    alph1 = (
        -2 * Upsilon_a * g1z1
        + 2 * Upsilon_a * g1z2
        + 2 * Upsilon_a * g2z1
        - 2 * Upsilon_a * g2z2
        - 4 * a_0**4 * z1
        + 4 * a_0**4 * z2
        + 4 * a_0**3 * b_0 * z1
        - 4 * a_0**3 * b_0 * z2
        - 3 * a_0**3 * c1 * z1
        + 3 * a_0**3 * c1 * z2
        - 3 * a_0**3 * z1**2
        + 3 * a_0**3 * z2**2
        + 3 * a_0**2 * b_0 * c1 * z1
        - 3 * a_0**2 * b_0 * c1 * z2
        + 3 * a_0**2 * b_0 * z1**2
        - 3 * a_0**2 * b_0 * z2**2
        - 2 * a_0**2 * c1 * z1**2
        + 2 * a_0**2 * c1 * z2**2
        - 2 * a_0**2 * c2 * z1
        + 2 * a_0**2 * c2 * z2
        - 2 * a_0**2 * z1**3
        + 2 * a_0**2 * z2**3
        + 2 * a_0 * b_0 * c1 * z1**2
        - 2 * a_0 * b_0 * c1 * z2**2
        + 2 * a_0 * b_0 * c2 * z1
        - 2 * a_0 * b_0 * c2 * z2
        + 2 * a_0 * b_0 * z1**3
        - 2 * a_0 * b_0 * z2**3
        - a_0 * c1 * z1**3
        + a_0 * c1 * z2**3
        - a_0 * c2 * z1**2
        + a_0 * c2 * z2**2
        - a_0 * c3 * z1
        + a_0 * c3 * z2
        + a_0 * p1z1
        - a_0 * p1z2
        - a_0 * z1**4
        + a_0 * z2**4
        + b_0 * c1 * z1**3
        - b_0 * c1 * z2**3
        + b_0 * c2 * z1**2
        - b_0 * c2 * z2**2
        + b_0 * c3 * z1
        - b_0 * c3 * z2
        - b_0 * p1z1
        + b_0 * p1z2
        + b_0 * z1**4
        - b_0 * z2**4
    ) / (
        2 * Upsilon_b * g1z1
        - 2 * Upsilon_b * g1z2
        - 2 * Upsilon_b * g2z1
        + 2 * Upsilon_b * g2z2
        + 4 * a_0 * b_0**3 * z1
        - 4 * a_0 * b_0**3 * z2
        + 3 * a_0 * b_0**2 * c1 * z1
        - 3 * a_0 * b_0**2 * c1 * z2
        + 3 * a_0 * b_0**2 * z1**2
        - 3 * a_0 * b_0**2 * z2**2
        + 2 * a_0 * b_0 * c1 * z1**2
        - 2 * a_0 * b_0 * c1 * z2**2
        + 2 * a_0 * b_0 * c2 * z1
        - 2 * a_0 * b_0 * c2 * z2
        + 2 * a_0 * b_0 * z1**3
        - 2 * a_0 * b_0 * z2**3
        + a_0 * c1 * z1**3
        - a_0 * c1 * z2**3
        + a_0 * c2 * z1**2
        - a_0 * c2 * z2**2
        + a_0 * c3 * z1
        - a_0 * c3 * z2
        - a_0 * p2z1
        + a_0 * p2z2
        + a_0 * z1**4
        - a_0 * z2**4
        - 4 * b_0**4 * z1
        + 4 * b_0**4 * z2
        - 3 * b_0**3 * c1 * z1
        + 3 * b_0**3 * c1 * z2
        - 3 * b_0**3 * z1**2
        + 3 * b_0**3 * z2**2
        - 2 * b_0**2 * c1 * z1**2
        + 2 * b_0**2 * c1 * z2**2
        - 2 * b_0**2 * c2 * z1
        + 2 * b_0**2 * c2 * z2
        - 2 * b_0**2 * z1**3
        + 2 * b_0**2 * z2**3
        - b_0 * c1 * z1**3
        + b_0 * c1 * z2**3
        - b_0 * c2 * z1**2
        + b_0 * c2 * z2**2
        - b_0 * c3 * z1
        + b_0 * c3 * z2
        + b_0 * p2z1
        - b_0 * p2z2
        - b_0 * z1**4
        + b_0 * z2**4
    )
    alph2 = (
        2 * Upsilon_a * g1z1
        - 2 * Upsilon_a * g1z2
        - 2 * Upsilon_a * g2z1
        + 2 * Upsilon_a * g2z2
        - 2 * Upsilon_b * g1z1
        + 2 * Upsilon_b * g1z2
        + 2 * Upsilon_b * g2z1
        - 2 * Upsilon_b * g2z2
        + 4 * a_0**4 * z1
        - 4 * a_0**4 * z2
        - 4 * a_0**3 * b_0 * z1
        + 4 * a_0**3 * b_0 * z2
        + 3 * a_0**3 * c1 * z1
        - 3 * a_0**3 * c1 * z2
        + 3 * a_0**3 * z1**2
        - 3 * a_0**3 * z2**2
        - 3 * a_0**2 * b_0 * c1 * z1
        + 3 * a_0**2 * b_0 * c1 * z2
        - 3 * a_0**2 * b_0 * z1**2
        + 3 * a_0**2 * b_0 * z2**2
        + 2 * a_0**2 * c1 * z1**2
        - 2 * a_0**2 * c1 * z2**2
        + 2 * a_0**2 * c2 * z1
        - 2 * a_0**2 * c2 * z2
        + 2 * a_0**2 * z1**3
        - 2 * a_0**2 * z2**3
        - 4 * a_0 * b_0**3 * z1
        + 4 * a_0 * b_0**3 * z2
        - 3 * a_0 * b_0**2 * c1 * z1
        + 3 * a_0 * b_0**2 * c1 * z2
        - 3 * a_0 * b_0**2 * z1**2
        + 3 * a_0 * b_0**2 * z2**2
        - 4 * a_0 * b_0 * c1 * z1**2
        + 4 * a_0 * b_0 * c1 * z2**2
        - 4 * a_0 * b_0 * c2 * z1
        + 4 * a_0 * b_0 * c2 * z2
        - 4 * a_0 * b_0 * z1**3
        + 4 * a_0 * b_0 * z2**3
        - a_0 * p1z1
        + a_0 * p1z2
        + a_0 * p2z1
        - a_0 * p2z2
        + 4 * b_0**4 * z1
        - 4 * b_0**4 * z2
        + 3 * b_0**3 * c1 * z1
        - 3 * b_0**3 * c1 * z2
        + 3 * b_0**3 * z1**2
        - 3 * b_0**3 * z2**2
        + 2 * b_0**2 * c1 * z1**2
        - 2 * b_0**2 * c1 * z2**2
        + 2 * b_0**2 * c2 * z1
        - 2 * b_0**2 * c2 * z2
        + 2 * b_0**2 * z1**3
        - 2 * b_0**2 * z2**3
        + b_0 * p1z1
        - b_0 * p1z2
        - b_0 * p2z1
        + b_0 * p2z2
    ) / (
        2 * Upsilon_b * g1z1
        - 2 * Upsilon_b * g1z2
        - 2 * Upsilon_b * g2z1
        + 2 * Upsilon_b * g2z2
        + 4 * a_0 * b_0**3 * z1
        - 4 * a_0 * b_0**3 * z2
        + 3 * a_0 * b_0**2 * c1 * z1
        - 3 * a_0 * b_0**2 * c1 * z2
        + 3 * a_0 * b_0**2 * z1**2
        - 3 * a_0 * b_0**2 * z2**2
        + 2 * a_0 * b_0 * c1 * z1**2
        - 2 * a_0 * b_0 * c1 * z2**2
        + 2 * a_0 * b_0 * c2 * z1
        - 2 * a_0 * b_0 * c2 * z2
        + 2 * a_0 * b_0 * z1**3
        - 2 * a_0 * b_0 * z2**3
        + a_0 * c1 * z1**3
        - a_0 * c1 * z2**3
        + a_0 * c2 * z1**2
        - a_0 * c2 * z2**2
        + a_0 * c3 * z1
        - a_0 * c3 * z2
        - a_0 * p2z1
        + a_0 * p2z2
        + a_0 * z1**4
        - a_0 * z2**4
        - 4 * b_0**4 * z1
        + 4 * b_0**4 * z2
        - 3 * b_0**3 * c1 * z1
        + 3 * b_0**3 * c1 * z2
        - 3 * b_0**3 * z1**2
        + 3 * b_0**3 * z2**2
        - 2 * b_0**2 * c1 * z1**2
        + 2 * b_0**2 * c1 * z2**2
        - 2 * b_0**2 * c2 * z1
        + 2 * b_0**2 * c2 * z2
        - 2 * b_0**2 * z1**3
        + 2 * b_0**2 * z2**3
        - b_0 * c1 * z1**3
        + b_0 * c1 * z2**3
        - b_0 * c2 * z1**2
        + b_0 * c2 * z2**2
        - b_0 * c3 * z1
        + b_0 * c3 * z2
        + b_0 * p2z1
        - b_0 * p2z2
        - b_0 * z1**4
        + b_0 * z2**4
    )
    alph3 = (
        4 * Upsilon_a * b_0 * g1z1
        - 4 * Upsilon_a * b_0 * g1z2
        - 4 * Upsilon_a * b_0 * g2z1
        + 4 * Upsilon_a * b_0 * g2z2
        + 2 * Upsilon_a * c1 * g1z1
        - 2 * Upsilon_a * c1 * g1z2
        - 2 * Upsilon_a * c1 * g2z1
        + 2 * Upsilon_a * c1 * g2z2
        - 4 * Upsilon_b * a_0 * g1z1
        + 4 * Upsilon_b * a_0 * g1z2
        + 4 * Upsilon_b * a_0 * g2z1
        - 4 * Upsilon_b * a_0 * g2z2
        - 2 * Upsilon_b * c1 * g1z1
        + 2 * Upsilon_b * c1 * g1z2
        + 2 * Upsilon_b * c1 * g2z1
        - 2 * Upsilon_b * c1 * g2z2
        + 8 * a_0**4 * b_0 * z1
        - 8 * a_0**4 * b_0 * z2
        + 4 * a_0**4 * c1 * z1
        - 4 * a_0**4 * c1 * z2
        - 8 * a_0**3 * b_0**2 * z1
        + 8 * a_0**3 * b_0**2 * z2
        + 2 * a_0**3 * b_0 * c1 * z1
        - 2 * a_0**3 * b_0 * c1 * z2
        + 6 * a_0**3 * b_0 * z1**2
        - 6 * a_0**3 * b_0 * z2**2
        + 3 * a_0**3 * c1**2 * z1
        - 3 * a_0**3 * c1**2 * z2
        + 3 * a_0**3 * c1 * z1**2
        - 3 * a_0**3 * c1 * z2**2
        - 8 * a_0**2 * b_0**3 * z1
        + 8 * a_0**2 * b_0**3 * z2
        - 12 * a_0**2 * b_0**2 * c1 * z1
        + 12 * a_0**2 * b_0**2 * c1 * z2
        - 12 * a_0**2 * b_0**2 * z1**2
        + 12 * a_0**2 * b_0**2 * z2**2
        - 3 * a_0**2 * b_0 * c1**2 * z1
        + 3 * a_0**2 * b_0 * c1**2 * z2
        - 3 * a_0**2 * b_0 * c1 * z1**2
        + 3 * a_0**2 * b_0 * c1 * z2**2
        + 2 * a_0**2 * c1**2 * z1**2
        - 2 * a_0**2 * c1**2 * z2**2
        + 2 * a_0**2 * c1 * c2 * z1
        - 2 * a_0**2 * c1 * c2 * z2
        - 2 * a_0**2 * c2 * z1**2
        + 2 * a_0**2 * c2 * z2**2
        - 2 * a_0**2 * c3 * z1
        + 2 * a_0**2 * c3 * z2
        + 2 * a_0**2 * p2z1
        - 2 * a_0**2 * p2z2
        - 2 * a_0**2 * z1**4
        + 2 * a_0**2 * z2**4
        + 8 * a_0 * b_0**4 * z1
        - 8 * a_0 * b_0**4 * z2
        + 2 * a_0 * b_0**3 * c1 * z1
        - 2 * a_0 * b_0**3 * c1 * z2
        + 6 * a_0 * b_0**3 * z1**2
        - 6 * a_0 * b_0**3 * z2**2
        - 3 * a_0 * b_0**2 * c1**2 * z1
        + 3 * a_0 * b_0**2 * c1**2 * z2
        - 3 * a_0 * b_0**2 * c1 * z1**2
        + 3 * a_0 * b_0**2 * c1 * z2**2
        - 4 * a_0 * b_0 * c1**2 * z1**2
        + 4 * a_0 * b_0 * c1**2 * z2**2
        - 4 * a_0 * b_0 * c1 * c2 * z1
        + 4 * a_0 * b_0 * c1 * c2 * z2
        + 4 * a_0 * b_0 * c2 * z1**2
        - 4 * a_0 * b_0 * c2 * z2**2
        + 4 * a_0 * b_0 * c3 * z1
        - 4 * a_0 * b_0 * c3 * z2
        - 2 * a_0 * b_0 * p1z1
        + 2 * a_0 * b_0 * p1z2
        - 2 * a_0 * b_0 * p2z1
        + 2 * a_0 * b_0 * p2z2
        + 4 * a_0 * b_0 * z1**4
        - 4 * a_0 * b_0 * z2**4
        - a_0 * c1 * p1z1
        + a_0 * c1 * p1z2
        + a_0 * c1 * p2z1
        - a_0 * c1 * p2z2
        + 4 * b_0**4 * c1 * z1
        - 4 * b_0**4 * c1 * z2
        + 3 * b_0**3 * c1**2 * z1
        - 3 * b_0**3 * c1**2 * z2
        + 3 * b_0**3 * c1 * z1**2
        - 3 * b_0**3 * c1 * z2**2
        + 2 * b_0**2 * c1**2 * z1**2
        - 2 * b_0**2 * c1**2 * z2**2
        + 2 * b_0**2 * c1 * c2 * z1
        - 2 * b_0**2 * c1 * c2 * z2
        - 2 * b_0**2 * c2 * z1**2
        + 2 * b_0**2 * c2 * z2**2
        - 2 * b_0**2 * c3 * z1
        + 2 * b_0**2 * c3 * z2
        + 2 * b_0**2 * p1z1
        - 2 * b_0**2 * p1z2
        - 2 * b_0**2 * z1**4
        + 2 * b_0**2 * z2**4
        + b_0 * c1 * p1z1
        - b_0 * c1 * p1z2
        - b_0 * c1 * p2z1
        + b_0 * c1 * p2z2
    ) / (
        2 * Upsilon_b * g1z1
        - 2 * Upsilon_b * g1z2
        - 2 * Upsilon_b * g2z1
        + 2 * Upsilon_b * g2z2
        + 4 * a_0 * b_0**3 * z1
        - 4 * a_0 * b_0**3 * z2
        + 3 * a_0 * b_0**2 * c1 * z1
        - 3 * a_0 * b_0**2 * c1 * z2
        + 3 * a_0 * b_0**2 * z1**2
        - 3 * a_0 * b_0**2 * z2**2
        + 2 * a_0 * b_0 * c1 * z1**2
        - 2 * a_0 * b_0 * c1 * z2**2
        + 2 * a_0 * b_0 * c2 * z1
        - 2 * a_0 * b_0 * c2 * z2
        + 2 * a_0 * b_0 * z1**3
        - 2 * a_0 * b_0 * z2**3
        + a_0 * c1 * z1**3
        - a_0 * c1 * z2**3
        + a_0 * c2 * z1**2
        - a_0 * c2 * z2**2
        + a_0 * c3 * z1
        - a_0 * c3 * z2
        - a_0 * p2z1
        + a_0 * p2z2
        + a_0 * z1**4
        - a_0 * z2**4
        - 4 * b_0**4 * z1
        + 4 * b_0**4 * z2
        - 3 * b_0**3 * c1 * z1
        + 3 * b_0**3 * c1 * z2
        - 3 * b_0**3 * z1**2
        + 3 * b_0**3 * z2**2
        - 2 * b_0**2 * c1 * z1**2
        + 2 * b_0**2 * c1 * z2**2
        - 2 * b_0**2 * c2 * z1
        + 2 * b_0**2 * c2 * z2
        - 2 * b_0**2 * z1**3
        + 2 * b_0**2 * z2**3
        - b_0 * c1 * z1**3
        + b_0 * c1 * z2**3
        - b_0 * c2 * z1**2
        + b_0 * c2 * z2**2
        - b_0 * c3 * z1
        + b_0 * c3 * z2
        + b_0 * p2z1
        - b_0 * p2z2
        - b_0 * z1**4
        + b_0 * z2**4
    )
    alph4 = (
        6 * Upsilon_a * b_0**2 * g1z1
        - 6 * Upsilon_a * b_0**2 * g1z2
        - 6 * Upsilon_a * b_0**2 * g2z1
        + 6 * Upsilon_a * b_0**2 * g2z2
        + 4 * Upsilon_a * b_0 * c1 * g1z1
        - 4 * Upsilon_a * b_0 * c1 * g1z2
        - 4 * Upsilon_a * b_0 * c1 * g2z1
        + 4 * Upsilon_a * b_0 * c1 * g2z2
        + 2 * Upsilon_a * c2 * g1z1
        - 2 * Upsilon_a * c2 * g1z2
        - 2 * Upsilon_a * c2 * g2z1
        + 2 * Upsilon_a * c2 * g2z2
        - 6 * Upsilon_b * a_0**2 * g1z1
        + 6 * Upsilon_b * a_0**2 * g1z2
        + 6 * Upsilon_b * a_0**2 * g2z1
        - 6 * Upsilon_b * a_0**2 * g2z2
        - 4 * Upsilon_b * a_0 * c1 * g1z1
        + 4 * Upsilon_b * a_0 * c1 * g1z2
        + 4 * Upsilon_b * a_0 * c1 * g2z1
        - 4 * Upsilon_b * a_0 * c1 * g2z2
        - 2 * Upsilon_b * c2 * g1z1
        + 2 * Upsilon_b * c2 * g1z2
        + 2 * Upsilon_b * c2 * g2z1
        - 2 * Upsilon_b * c2 * g2z2
        + 12 * a_0**4 * b_0**2 * z1
        - 12 * a_0**4 * b_0**2 * z2
        + 8 * a_0**4 * b_0 * c1 * z1
        - 8 * a_0**4 * b_0 * c1 * z2
        + 4 * a_0**4 * c2 * z1
        - 4 * a_0**4 * c2 * z2
        - 24 * a_0**3 * b_0**3 * z1
        + 24 * a_0**3 * b_0**3 * z2
        - 8 * a_0**3 * b_0**2 * c1 * z1
        + 8 * a_0**3 * b_0**2 * c1 * z2
        + 6 * a_0**3 * b_0 * c1**2 * z1
        - 6 * a_0**3 * b_0 * c1**2 * z2
        - 10 * a_0**3 * b_0 * c2 * z1
        + 10 * a_0**3 * b_0 * c2 * z2
        - 6 * a_0**3 * b_0 * z1**3
        + 6 * a_0**3 * b_0 * z2**3
        + 3 * a_0**3 * c1 * c2 * z1
        - 3 * a_0**3 * c1 * c2 * z2
        - 3 * a_0**3 * c1 * z1**3
        + 3 * a_0**3 * c1 * z2**3
        - 3 * a_0**3 * c3 * z1
        + 3 * a_0**3 * c3 * z2
        + 3 * a_0**3 * p2z1
        - 3 * a_0**3 * p2z2
        - 3 * a_0**3 * z1**4
        + 3 * a_0**3 * z2**4
        + 12 * a_0**2 * b_0**4 * z1
        - 12 * a_0**2 * b_0**4 * z2
        - 8 * a_0**2 * b_0**3 * c1 * z1
        + 8 * a_0**2 * b_0**3 * c1 * z2
        - 12 * a_0**2 * b_0**2 * c1**2 * z1
        + 12 * a_0**2 * b_0**2 * c1**2 * z2
        + 12 * a_0**2 * b_0**2 * c2 * z1
        - 12 * a_0**2 * b_0**2 * c2 * z2
        + 12 * a_0**2 * b_0**2 * z1**3
        - 12 * a_0**2 * b_0**2 * z2**3
        - 3 * a_0**2 * b_0 * c1 * c2 * z1
        + 3 * a_0**2 * b_0 * c1 * c2 * z2
        + 3 * a_0**2 * b_0 * c1 * z1**3
        - 3 * a_0**2 * b_0 * c1 * z2**3
        + 3 * a_0**2 * b_0 * c3 * z1
        - 3 * a_0**2 * b_0 * c3 * z2
        - 3 * a_0**2 * b_0 * p2z1
        + 3 * a_0**2 * b_0 * p2z2
        + 3 * a_0**2 * b_0 * z1**4
        - 3 * a_0**2 * b_0 * z2**4
        - 2 * a_0**2 * c1**2 * z1**3
        + 2 * a_0**2 * c1**2 * z2**3
        - 2 * a_0**2 * c1 * c3 * z1
        + 2 * a_0**2 * c1 * c3 * z2
        + 2 * a_0**2 * c1 * p2z1
        - 2 * a_0**2 * c1 * p2z2
        - 2 * a_0**2 * c1 * z1**4
        + 2 * a_0**2 * c1 * z2**4
        + 2 * a_0**2 * c2**2 * z1
        - 2 * a_0**2 * c2**2 * z2
        + 2 * a_0**2 * c2 * z1**3
        - 2 * a_0**2 * c2 * z2**3
        + 8 * a_0 * b_0**4 * c1 * z1
        - 8 * a_0 * b_0**4 * c1 * z2
        + 6 * a_0 * b_0**3 * c1**2 * z1
        - 6 * a_0 * b_0**3 * c1**2 * z2
        - 10 * a_0 * b_0**3 * c2 * z1
        + 10 * a_0 * b_0**3 * c2 * z2
        - 6 * a_0 * b_0**3 * z1**3
        + 6 * a_0 * b_0**3 * z2**3
        - 3 * a_0 * b_0**2 * c1 * c2 * z1
        + 3 * a_0 * b_0**2 * c1 * c2 * z2
        + 3 * a_0 * b_0**2 * c1 * z1**3
        - 3 * a_0 * b_0**2 * c1 * z2**3
        + 3 * a_0 * b_0**2 * c3 * z1
        - 3 * a_0 * b_0**2 * c3 * z2
        - 3 * a_0 * b_0**2 * p1z1
        + 3 * a_0 * b_0**2 * p1z2
        + 3 * a_0 * b_0**2 * z1**4
        - 3 * a_0 * b_0**2 * z2**4
        + 4 * a_0 * b_0 * c1**2 * z1**3
        - 4 * a_0 * b_0 * c1**2 * z2**3
        + 4 * a_0 * b_0 * c1 * c3 * z1
        - 4 * a_0 * b_0 * c1 * c3 * z2
        - 2 * a_0 * b_0 * c1 * p1z1
        + 2 * a_0 * b_0 * c1 * p1z2
        - 2 * a_0 * b_0 * c1 * p2z1
        + 2 * a_0 * b_0 * c1 * p2z2
        + 4 * a_0 * b_0 * c1 * z1**4
        - 4 * a_0 * b_0 * c1 * z2**4
        - 4 * a_0 * b_0 * c2**2 * z1
        + 4 * a_0 * b_0 * c2**2 * z2
        - 4 * a_0 * b_0 * c2 * z1**3
        + 4 * a_0 * b_0 * c2 * z2**3
        - a_0 * c2 * p1z1
        + a_0 * c2 * p1z2
        + a_0 * c2 * p2z1
        - a_0 * c2 * p2z2
        + 4 * b_0**4 * c2 * z1
        - 4 * b_0**4 * c2 * z2
        + 3 * b_0**3 * c1 * c2 * z1
        - 3 * b_0**3 * c1 * c2 * z2
        - 3 * b_0**3 * c1 * z1**3
        + 3 * b_0**3 * c1 * z2**3
        - 3 * b_0**3 * c3 * z1
        + 3 * b_0**3 * c3 * z2
        + 3 * b_0**3 * p1z1
        - 3 * b_0**3 * p1z2
        - 3 * b_0**3 * z1**4
        + 3 * b_0**3 * z2**4
        - 2 * b_0**2 * c1**2 * z1**3
        + 2 * b_0**2 * c1**2 * z2**3
        - 2 * b_0**2 * c1 * c3 * z1
        + 2 * b_0**2 * c1 * c3 * z2
        + 2 * b_0**2 * c1 * p1z1
        - 2 * b_0**2 * c1 * p1z2
        - 2 * b_0**2 * c1 * z1**4
        + 2 * b_0**2 * c1 * z2**4
        + 2 * b_0**2 * c2**2 * z1
        - 2 * b_0**2 * c2**2 * z2
        + 2 * b_0**2 * c2 * z1**3
        - 2 * b_0**2 * c2 * z2**3
        + b_0 * c2 * p1z1
        - b_0 * c2 * p1z2
        - b_0 * c2 * p2z1
        + b_0 * c2 * p2z2
    ) / (
        2 * Upsilon_b * g1z1
        - 2 * Upsilon_b * g1z2
        - 2 * Upsilon_b * g2z1
        + 2 * Upsilon_b * g2z2
        + 4 * a_0 * b_0**3 * z1
        - 4 * a_0 * b_0**3 * z2
        + 3 * a_0 * b_0**2 * c1 * z1
        - 3 * a_0 * b_0**2 * c1 * z2
        + 3 * a_0 * b_0**2 * z1**2
        - 3 * a_0 * b_0**2 * z2**2
        + 2 * a_0 * b_0 * c1 * z1**2
        - 2 * a_0 * b_0 * c1 * z2**2
        + 2 * a_0 * b_0 * c2 * z1
        - 2 * a_0 * b_0 * c2 * z2
        + 2 * a_0 * b_0 * z1**3
        - 2 * a_0 * b_0 * z2**3
        + a_0 * c1 * z1**3
        - a_0 * c1 * z2**3
        + a_0 * c2 * z1**2
        - a_0 * c2 * z2**2
        + a_0 * c3 * z1
        - a_0 * c3 * z2
        - a_0 * p2z1
        + a_0 * p2z2
        + a_0 * z1**4
        - a_0 * z2**4
        - 4 * b_0**4 * z1
        + 4 * b_0**4 * z2
        - 3 * b_0**3 * c1 * z1
        + 3 * b_0**3 * c1 * z2
        - 3 * b_0**3 * z1**2
        + 3 * b_0**3 * z2**2
        - 2 * b_0**2 * c1 * z1**2
        + 2 * b_0**2 * c1 * z2**2
        - 2 * b_0**2 * c2 * z1
        + 2 * b_0**2 * c2 * z2
        - 2 * b_0**2 * z1**3
        + 2 * b_0**2 * z2**3
        - b_0 * c1 * z1**3
        + b_0 * c1 * z2**3
        - b_0 * c2 * z1**2
        + b_0 * c2 * z2**2
        - b_0 * c3 * z1
        + b_0 * c3 * z2
        + b_0 * p2z1
        - b_0 * p2z2
        - b_0 * z1**4
        + b_0 * z2**4
    )
    alph5 = (
        8 * Upsilon_a * b_0**3 * g1z1
        - 8 * Upsilon_a * b_0**3 * g1z2
        - 8 * Upsilon_a * b_0**3 * g2z1
        + 8 * Upsilon_a * b_0**3 * g2z2
        + 6 * Upsilon_a * b_0**2 * c1 * g1z1
        - 6 * Upsilon_a * b_0**2 * c1 * g1z2
        - 6 * Upsilon_a * b_0**2 * c1 * g2z1
        + 6 * Upsilon_a * b_0**2 * c1 * g2z2
        + 4 * Upsilon_a * b_0 * c2 * g1z1
        - 4 * Upsilon_a * b_0 * c2 * g1z2
        - 4 * Upsilon_a * b_0 * c2 * g2z1
        + 4 * Upsilon_a * b_0 * c2 * g2z2
        + 2 * Upsilon_a * c3 * g1z1
        - 2 * Upsilon_a * c3 * g1z2
        - 2 * Upsilon_a * c3 * g2z1
        + 2 * Upsilon_a * c3 * g2z2
        - 8 * Upsilon_b * a_0**3 * g1z1
        + 8 * Upsilon_b * a_0**3 * g1z2
        + 8 * Upsilon_b * a_0**3 * g2z1
        - 8 * Upsilon_b * a_0**3 * g2z2
        - 6 * Upsilon_b * a_0**2 * c1 * g1z1
        + 6 * Upsilon_b * a_0**2 * c1 * g1z2
        + 6 * Upsilon_b * a_0**2 * c1 * g2z1
        - 6 * Upsilon_b * a_0**2 * c1 * g2z2
        - 4 * Upsilon_b * a_0 * c2 * g1z1
        + 4 * Upsilon_b * a_0 * c2 * g1z2
        + 4 * Upsilon_b * a_0 * c2 * g2z1
        - 4 * Upsilon_b * a_0 * c2 * g2z2
        - 2 * Upsilon_b * c3 * g1z1
        + 2 * Upsilon_b * c3 * g1z2
        + 2 * Upsilon_b * c3 * g2z1
        - 2 * Upsilon_b * c3 * g2z2
        - 12 * a_0**4 * b_0**2 * z1**2
        + 12 * a_0**4 * b_0**2 * z2**2
        - 8 * a_0**4 * b_0 * c1 * z1**2
        + 8 * a_0**4 * b_0 * c1 * z2**2
        - 8 * a_0**4 * b_0 * z1**3
        + 8 * a_0**4 * b_0 * z2**3
        - 4 * a_0**4 * c1 * z1**3
        + 4 * a_0**4 * c1 * z2**3
        - 4 * a_0**4 * c2 * z1**2
        + 4 * a_0**4 * c2 * z2**2
        + 4 * a_0**4 * p2z1
        - 4 * a_0**4 * p2z2
        - 4 * a_0**4 * z1**4
        + 4 * a_0**4 * z2**4
        + 24 * a_0**3 * b_0**3 * z1**2
        - 24 * a_0**3 * b_0**3 * z2**2
        + 8 * a_0**3 * b_0**2 * c1 * z1**2
        - 8 * a_0**3 * b_0**2 * c1 * z2**2
        + 8 * a_0**3 * b_0**2 * z1**3
        - 8 * a_0**3 * b_0**2 * z2**3
        - 6 * a_0**3 * b_0 * c1**2 * z1**2
        + 6 * a_0**3 * b_0 * c1**2 * z2**2
        - 2 * a_0**3 * b_0 * c1 * z1**3
        + 2 * a_0**3 * b_0 * c1 * z2**3
        + 10 * a_0**3 * b_0 * c2 * z1**2
        - 10 * a_0**3 * b_0 * c2 * z2**2
        - 4 * a_0**3 * b_0 * p2z1
        + 4 * a_0**3 * b_0 * p2z2
        + 4 * a_0**3 * b_0 * z1**4
        - 4 * a_0**3 * b_0 * z2**4
        - 3 * a_0**3 * c1**2 * z1**3
        + 3 * a_0**3 * c1**2 * z2**3
        - 3 * a_0**3 * c1 * c2 * z1**2
        + 3 * a_0**3 * c1 * c2 * z2**2
        + 3 * a_0**3 * c1 * p2z1
        - 3 * a_0**3 * c1 * p2z2
        - 3 * a_0**3 * c1 * z1**4
        + 3 * a_0**3 * c1 * z2**4
        + 3 * a_0**3 * c3 * z1**2
        - 3 * a_0**3 * c3 * z2**2
        - 12 * a_0**2 * b_0**4 * z1**2
        + 12 * a_0**2 * b_0**4 * z2**2
        + 8 * a_0**2 * b_0**3 * c1 * z1**2
        - 8 * a_0**2 * b_0**3 * c1 * z2**2
        + 8 * a_0**2 * b_0**3 * z1**3
        - 8 * a_0**2 * b_0**3 * z2**3
        + 12 * a_0**2 * b_0**2 * c1**2 * z1**2
        - 12 * a_0**2 * b_0**2 * c1**2 * z2**2
        + 12 * a_0**2 * b_0**2 * c1 * z1**3
        - 12 * a_0**2 * b_0**2 * c1 * z2**3
        - 12 * a_0**2 * b_0**2 * c2 * z1**2
        + 12 * a_0**2 * b_0**2 * c2 * z2**2
        + 3 * a_0**2 * b_0 * c1**2 * z1**3
        - 3 * a_0**2 * b_0 * c1**2 * z2**3
        + 3 * a_0**2 * b_0 * c1 * c2 * z1**2
        - 3 * a_0**2 * b_0 * c1 * c2 * z2**2
        - 3 * a_0**2 * b_0 * c1 * p2z1
        + 3 * a_0**2 * b_0 * c1 * p2z2
        + 3 * a_0**2 * b_0 * c1 * z1**4
        - 3 * a_0**2 * b_0 * c1 * z2**4
        - 3 * a_0**2 * b_0 * c3 * z1**2
        + 3 * a_0**2 * b_0 * c3 * z2**2
        - 2 * a_0**2 * c1 * c2 * z1**3
        + 2 * a_0**2 * c1 * c2 * z2**3
        + 2 * a_0**2 * c1 * c3 * z1**2
        - 2 * a_0**2 * c1 * c3 * z2**2
        - 2 * a_0**2 * c2**2 * z1**2
        + 2 * a_0**2 * c2**2 * z2**2
        + 2 * a_0**2 * c2 * p2z1
        - 2 * a_0**2 * c2 * p2z2
        - 2 * a_0**2 * c2 * z1**4
        + 2 * a_0**2 * c2 * z2**4
        + 2 * a_0**2 * c3 * z1**3
        - 2 * a_0**2 * c3 * z2**3
        - 8 * a_0 * b_0**4 * c1 * z1**2
        + 8 * a_0 * b_0**4 * c1 * z2**2
        - 8 * a_0 * b_0**4 * z1**3
        + 8 * a_0 * b_0**4 * z2**3
        - 6 * a_0 * b_0**3 * c1**2 * z1**2
        + 6 * a_0 * b_0**3 * c1**2 * z2**2
        - 2 * a_0 * b_0**3 * c1 * z1**3
        + 2 * a_0 * b_0**3 * c1 * z2**3
        + 10 * a_0 * b_0**3 * c2 * z1**2
        - 10 * a_0 * b_0**3 * c2 * z2**2
        - 4 * a_0 * b_0**3 * p1z1
        + 4 * a_0 * b_0**3 * p1z2
        + 4 * a_0 * b_0**3 * z1**4
        - 4 * a_0 * b_0**3 * z2**4
        + 3 * a_0 * b_0**2 * c1**2 * z1**3
        - 3 * a_0 * b_0**2 * c1**2 * z2**3
        + 3 * a_0 * b_0**2 * c1 * c2 * z1**2
        - 3 * a_0 * b_0**2 * c1 * c2 * z2**2
        - 3 * a_0 * b_0**2 * c1 * p1z1
        + 3 * a_0 * b_0**2 * c1 * p1z2
        + 3 * a_0 * b_0**2 * c1 * z1**4
        - 3 * a_0 * b_0**2 * c1 * z2**4
        - 3 * a_0 * b_0**2 * c3 * z1**2
        + 3 * a_0 * b_0**2 * c3 * z2**2
        + 4 * a_0 * b_0 * c1 * c2 * z1**3
        - 4 * a_0 * b_0 * c1 * c2 * z2**3
        - 4 * a_0 * b_0 * c1 * c3 * z1**2
        + 4 * a_0 * b_0 * c1 * c3 * z2**2
        + 4 * a_0 * b_0 * c2**2 * z1**2
        - 4 * a_0 * b_0 * c2**2 * z2**2
        - 2 * a_0 * b_0 * c2 * p1z1
        + 2 * a_0 * b_0 * c2 * p1z2
        - 2 * a_0 * b_0 * c2 * p2z1
        + 2 * a_0 * b_0 * c2 * p2z2
        + 4 * a_0 * b_0 * c2 * z1**4
        - 4 * a_0 * b_0 * c2 * z2**4
        - 4 * a_0 * b_0 * c3 * z1**3
        + 4 * a_0 * b_0 * c3 * z2**3
        - a_0 * c3 * p1z1
        + a_0 * c3 * p1z2
        + a_0 * c3 * p2z1
        - a_0 * c3 * p2z2
        - 4 * b_0**4 * c1 * z1**3
        + 4 * b_0**4 * c1 * z2**3
        - 4 * b_0**4 * c2 * z1**2
        + 4 * b_0**4 * c2 * z2**2
        + 4 * b_0**4 * p1z1
        - 4 * b_0**4 * p1z2
        - 4 * b_0**4 * z1**4
        + 4 * b_0**4 * z2**4
        - 3 * b_0**3 * c1**2 * z1**3
        + 3 * b_0**3 * c1**2 * z2**3
        - 3 * b_0**3 * c1 * c2 * z1**2
        + 3 * b_0**3 * c1 * c2 * z2**2
        + 3 * b_0**3 * c1 * p1z1
        - 3 * b_0**3 * c1 * p1z2
        - 3 * b_0**3 * c1 * z1**4
        + 3 * b_0**3 * c1 * z2**4
        + 3 * b_0**3 * c3 * z1**2
        - 3 * b_0**3 * c3 * z2**2
        - 2 * b_0**2 * c1 * c2 * z1**3
        + 2 * b_0**2 * c1 * c2 * z2**3
        + 2 * b_0**2 * c1 * c3 * z1**2
        - 2 * b_0**2 * c1 * c3 * z2**2
        - 2 * b_0**2 * c2**2 * z1**2
        + 2 * b_0**2 * c2**2 * z2**2
        + 2 * b_0**2 * c2 * p1z1
        - 2 * b_0**2 * c2 * p1z2
        - 2 * b_0**2 * c2 * z1**4
        + 2 * b_0**2 * c2 * z2**4
        + 2 * b_0**2 * c3 * z1**3
        - 2 * b_0**2 * c3 * z2**3
        + b_0 * c3 * p1z1
        - b_0 * c3 * p1z2
        - b_0 * c3 * p2z1
        + b_0 * c3 * p2z2
    ) / (
        2 * Upsilon_b * g1z1
        - 2 * Upsilon_b * g1z2
        - 2 * Upsilon_b * g2z1
        + 2 * Upsilon_b * g2z2
        + 4 * a_0 * b_0**3 * z1
        - 4 * a_0 * b_0**3 * z2
        + 3 * a_0 * b_0**2 * c1 * z1
        - 3 * a_0 * b_0**2 * c1 * z2
        + 3 * a_0 * b_0**2 * z1**2
        - 3 * a_0 * b_0**2 * z2**2
        + 2 * a_0 * b_0 * c1 * z1**2
        - 2 * a_0 * b_0 * c1 * z2**2
        + 2 * a_0 * b_0 * c2 * z1
        - 2 * a_0 * b_0 * c2 * z2
        + 2 * a_0 * b_0 * z1**3
        - 2 * a_0 * b_0 * z2**3
        + a_0 * c1 * z1**3
        - a_0 * c1 * z2**3
        + a_0 * c2 * z1**2
        - a_0 * c2 * z2**2
        + a_0 * c3 * z1
        - a_0 * c3 * z2
        - a_0 * p2z1
        + a_0 * p2z2
        + a_0 * z1**4
        - a_0 * z2**4
        - 4 * b_0**4 * z1
        + 4 * b_0**4 * z2
        - 3 * b_0**3 * c1 * z1
        + 3 * b_0**3 * c1 * z2
        - 3 * b_0**3 * z1**2
        + 3 * b_0**3 * z2**2
        - 2 * b_0**2 * c1 * z1**2
        + 2 * b_0**2 * c1 * z2**2
        - 2 * b_0**2 * c2 * z1
        + 2 * b_0**2 * c2 * z2
        - 2 * b_0**2 * z1**3
        + 2 * b_0**2 * z2**3
        - b_0 * c1 * z1**3
        + b_0 * c1 * z2**3
        - b_0 * c2 * z1**2
        + b_0 * c2 * z2**2
        - b_0 * c3 * z1
        + b_0 * c3 * z2
        + b_0 * p2z1
        - b_0 * p2z2
        - b_0 * z1**4
        + b_0 * z2**4
    )
    alph6 = (
        2
        * (
            -4 * Upsilon_a * b_0**3 * z1
            + 4 * Upsilon_a * b_0**3 * z2
            - 3 * Upsilon_a * b_0**2 * c1 * z1
            + 3 * Upsilon_a * b_0**2 * c1 * z2
            - 3 * Upsilon_a * b_0**2 * z1**2
            + 3 * Upsilon_a * b_0**2 * z2**2
            - 2 * Upsilon_a * b_0 * c1 * z1**2
            + 2 * Upsilon_a * b_0 * c1 * z2**2
            - 2 * Upsilon_a * b_0 * c2 * z1
            + 2 * Upsilon_a * b_0 * c2 * z2
            - 2 * Upsilon_a * b_0 * z1**3
            + 2 * Upsilon_a * b_0 * z2**3
            - Upsilon_a * c1 * z1**3
            + Upsilon_a * c1 * z2**3
            - Upsilon_a * c2 * z1**2
            + Upsilon_a * c2 * z2**2
            - Upsilon_a * c3 * z1
            + Upsilon_a * c3 * z2
            + Upsilon_a * p2z1
            - Upsilon_a * p2z2
            - Upsilon_a * z1**4
            + Upsilon_a * z2**4
            + 4 * Upsilon_b * a_0**3 * z1
            - 4 * Upsilon_b * a_0**3 * z2
            + 3 * Upsilon_b * a_0**2 * c1 * z1
            - 3 * Upsilon_b * a_0**2 * c1 * z2
            + 3 * Upsilon_b * a_0**2 * z1**2
            - 3 * Upsilon_b * a_0**2 * z2**2
            + 2 * Upsilon_b * a_0 * c1 * z1**2
            - 2 * Upsilon_b * a_0 * c1 * z2**2
            + 2 * Upsilon_b * a_0 * c2 * z1
            - 2 * Upsilon_b * a_0 * c2 * z2
            + 2 * Upsilon_b * a_0 * z1**3
            - 2 * Upsilon_b * a_0 * z2**3
            + Upsilon_b * c1 * z1**3
            - Upsilon_b * c1 * z2**3
            + Upsilon_b * c2 * z1**2
            - Upsilon_b * c2 * z2**2
            + Upsilon_b * c3 * z1
            - Upsilon_b * c3 * z2
            - Upsilon_b * p1z1
            + Upsilon_b * p1z2
            + Upsilon_b * z1**4
            - Upsilon_b * z2**4
        )
        / (
            2 * Upsilon_b * g1z1
            - 2 * Upsilon_b * g1z2
            - 2 * Upsilon_b * g2z1
            + 2 * Upsilon_b * g2z2
            + 4 * a_0 * b_0**3 * z1
            - 4 * a_0 * b_0**3 * z2
            + 3 * a_0 * b_0**2 * c1 * z1
            - 3 * a_0 * b_0**2 * c1 * z2
            + 3 * a_0 * b_0**2 * z1**2
            - 3 * a_0 * b_0**2 * z2**2
            + 2 * a_0 * b_0 * c1 * z1**2
            - 2 * a_0 * b_0 * c1 * z2**2
            + 2 * a_0 * b_0 * c2 * z1
            - 2 * a_0 * b_0 * c2 * z2
            + 2 * a_0 * b_0 * z1**3
            - 2 * a_0 * b_0 * z2**3
            + a_0 * c1 * z1**3
            - a_0 * c1 * z2**3
            + a_0 * c2 * z1**2
            - a_0 * c2 * z2**2
            + a_0 * c3 * z1
            - a_0 * c3 * z2
            - a_0 * p2z1
            + a_0 * p2z2
            + a_0 * z1**4
            - a_0 * z2**4
            - 4 * b_0**4 * z1
            + 4 * b_0**4 * z2
            - 3 * b_0**3 * c1 * z1
            + 3 * b_0**3 * c1 * z2
            - 3 * b_0**3 * z1**2
            + 3 * b_0**3 * z2**2
            - 2 * b_0**2 * c1 * z1**2
            + 2 * b_0**2 * c1 * z2**2
            - 2 * b_0**2 * c2 * z1
            + 2 * b_0**2 * c2 * z2
            - 2 * b_0**2 * z1**3
            + 2 * b_0**2 * z2**3
            - b_0 * c1 * z1**3
            + b_0 * c1 * z2**3
            - b_0 * c2 * z1**2
            + b_0 * c2 * z2**2
            - b_0 * c3 * z1
            + b_0 * c3 * z2
            + b_0 * p2z1
            - b_0 * p2z2
            - b_0 * z1**4
            + b_0 * z2**4
        )
    )
    alph7 = (
        2
        * (
            4 * Upsilon_a * b_0**3 * z1
            - 4 * Upsilon_a * b_0**3 * z2
            + 3 * Upsilon_a * b_0**2 * c1 * z1
            - 3 * Upsilon_a * b_0**2 * c1 * z2
            + 3 * Upsilon_a * b_0**2 * z1**2
            - 3 * Upsilon_a * b_0**2 * z2**2
            + 2 * Upsilon_a * b_0 * c1 * z1**2
            - 2 * Upsilon_a * b_0 * c1 * z2**2
            + 2 * Upsilon_a * b_0 * c2 * z1
            - 2 * Upsilon_a * b_0 * c2 * z2
            + 2 * Upsilon_a * b_0 * z1**3
            - 2 * Upsilon_a * b_0 * z2**3
            + Upsilon_a * c1 * z1**3
            - Upsilon_a * c1 * z2**3
            + Upsilon_a * c2 * z1**2
            - Upsilon_a * c2 * z2**2
            + Upsilon_a * c3 * z1
            - Upsilon_a * c3 * z2
            - Upsilon_a * p2z1
            + Upsilon_a * p2z2
            + Upsilon_a * z1**4
            - Upsilon_a * z2**4
            - 4 * Upsilon_b * a_0**3 * z1
            + 4 * Upsilon_b * a_0**3 * z2
            - 3 * Upsilon_b * a_0**2 * c1 * z1
            + 3 * Upsilon_b * a_0**2 * c1 * z2
            - 3 * Upsilon_b * a_0**2 * z1**2
            + 3 * Upsilon_b * a_0**2 * z2**2
            - 2 * Upsilon_b * a_0 * c1 * z1**2
            + 2 * Upsilon_b * a_0 * c1 * z2**2
            - 2 * Upsilon_b * a_0 * c2 * z1
            + 2 * Upsilon_b * a_0 * c2 * z2
            - 2 * Upsilon_b * a_0 * z1**3
            + 2 * Upsilon_b * a_0 * z2**3
            - Upsilon_b * c1 * z1**3
            + Upsilon_b * c1 * z2**3
            - Upsilon_b * c2 * z1**2
            + Upsilon_b * c2 * z2**2
            - Upsilon_b * c3 * z1
            + Upsilon_b * c3 * z2
            + Upsilon_b * p1z1
            - Upsilon_b * p1z2
            - Upsilon_b * z1**4
            + Upsilon_b * z2**4
        )
        / (
            2 * Upsilon_b * g1z1
            - 2 * Upsilon_b * g1z2
            - 2 * Upsilon_b * g2z1
            + 2 * Upsilon_b * g2z2
            + 4 * a_0 * b_0**3 * z1
            - 4 * a_0 * b_0**3 * z2
            + 3 * a_0 * b_0**2 * c1 * z1
            - 3 * a_0 * b_0**2 * c1 * z2
            + 3 * a_0 * b_0**2 * z1**2
            - 3 * a_0 * b_0**2 * z2**2
            + 2 * a_0 * b_0 * c1 * z1**2
            - 2 * a_0 * b_0 * c1 * z2**2
            + 2 * a_0 * b_0 * c2 * z1
            - 2 * a_0 * b_0 * c2 * z2
            + 2 * a_0 * b_0 * z1**3
            - 2 * a_0 * b_0 * z2**3
            + a_0 * c1 * z1**3
            - a_0 * c1 * z2**3
            + a_0 * c2 * z1**2
            - a_0 * c2 * z2**2
            + a_0 * c3 * z1
            - a_0 * c3 * z2
            - a_0 * p2z1
            + a_0 * p2z2
            + a_0 * z1**4
            - a_0 * z2**4
            - 4 * b_0**4 * z1
            + 4 * b_0**4 * z2
            - 3 * b_0**3 * c1 * z1
            + 3 * b_0**3 * c1 * z2
            - 3 * b_0**3 * z1**2
            + 3 * b_0**3 * z2**2
            - 2 * b_0**2 * c1 * z1**2
            + 2 * b_0**2 * c1 * z2**2
            - 2 * b_0**2 * c2 * z1
            + 2 * b_0**2 * c2 * z2
            - 2 * b_0**2 * z1**3
            + 2 * b_0**2 * z2**3
            - b_0 * c1 * z1**3
            + b_0 * c1 * z2**3
            - b_0 * c2 * z1**2
            + b_0 * c2 * z2**2
            - b_0 * c3 * z1
            + b_0 * c3 * z2
            + b_0 * p2z1
            - b_0 * p2z2
            - b_0 * z1**4
            + b_0 * z2**4
        )
    )
    alph10 = (
        -8 * Upsilon_a * b_0**3 * g1z1 * z2
        + 8 * Upsilon_a * b_0**3 * g1z2 * z1
        + 8 * Upsilon_a * b_0**3 * g2z1 * z2
        - 8 * Upsilon_a * b_0**3 * g2z2 * z1
        - 6 * Upsilon_a * b_0**2 * c1 * g1z1 * z2
        + 6 * Upsilon_a * b_0**2 * c1 * g1z2 * z1
        + 6 * Upsilon_a * b_0**2 * c1 * g2z1 * z2
        - 6 * Upsilon_a * b_0**2 * c1 * g2z2 * z1
        - 6 * Upsilon_a * b_0**2 * g1z1 * z2**2
        + 6 * Upsilon_a * b_0**2 * g1z2 * z1**2
        + 6 * Upsilon_a * b_0**2 * g2z1 * z2**2
        - 6 * Upsilon_a * b_0**2 * g2z2 * z1**2
        - 4 * Upsilon_a * b_0 * c1 * g1z1 * z2**2
        + 4 * Upsilon_a * b_0 * c1 * g1z2 * z1**2
        + 4 * Upsilon_a * b_0 * c1 * g2z1 * z2**2
        - 4 * Upsilon_a * b_0 * c1 * g2z2 * z1**2
        - 4 * Upsilon_a * b_0 * c2 * g1z1 * z2
        + 4 * Upsilon_a * b_0 * c2 * g1z2 * z1
        + 4 * Upsilon_a * b_0 * c2 * g2z1 * z2
        - 4 * Upsilon_a * b_0 * c2 * g2z2 * z1
        - 4 * Upsilon_a * b_0 * g1z1 * z2**3
        + 4 * Upsilon_a * b_0 * g1z2 * z1**3
        + 4 * Upsilon_a * b_0 * g2z1 * z2**3
        - 4 * Upsilon_a * b_0 * g2z2 * z1**3
        - 2 * Upsilon_a * c1 * g1z1 * z2**3
        + 2 * Upsilon_a * c1 * g1z2 * z1**3
        + 2 * Upsilon_a * c1 * g2z1 * z2**3
        - 2 * Upsilon_a * c1 * g2z2 * z1**3
        - 2 * Upsilon_a * c2 * g1z1 * z2**2
        + 2 * Upsilon_a * c2 * g1z2 * z1**2
        + 2 * Upsilon_a * c2 * g2z1 * z2**2
        - 2 * Upsilon_a * c2 * g2z2 * z1**2
        - 2 * Upsilon_a * c3 * g1z1 * z2
        + 2 * Upsilon_a * c3 * g1z2 * z1
        + 2 * Upsilon_a * c3 * g2z1 * z2
        - 2 * Upsilon_a * c3 * g2z2 * z1
        + 2 * Upsilon_a * g1z1 * p2z2
        - 2 * Upsilon_a * g1z1 * z2**4
        - 2 * Upsilon_a * g1z2 * p2z1
        + 2 * Upsilon_a * g1z2 * z1**4
        - 2 * Upsilon_a * g2z1 * p2z2
        + 2 * Upsilon_a * g2z1 * z2**4
        + 2 * Upsilon_a * g2z2 * p2z1
        - 2 * Upsilon_a * g2z2 * z1**4
        + 8 * Upsilon_b * a_0**3 * g1z1 * z2
        - 8 * Upsilon_b * a_0**3 * g1z2 * z1
        - 8 * Upsilon_b * a_0**3 * g2z1 * z2
        + 8 * Upsilon_b * a_0**3 * g2z2 * z1
        + 6 * Upsilon_b * a_0**2 * c1 * g1z1 * z2
        - 6 * Upsilon_b * a_0**2 * c1 * g1z2 * z1
        - 6 * Upsilon_b * a_0**2 * c1 * g2z1 * z2
        + 6 * Upsilon_b * a_0**2 * c1 * g2z2 * z1
        + 6 * Upsilon_b * a_0**2 * g1z1 * z2**2
        - 6 * Upsilon_b * a_0**2 * g1z2 * z1**2
        - 6 * Upsilon_b * a_0**2 * g2z1 * z2**2
        + 6 * Upsilon_b * a_0**2 * g2z2 * z1**2
        + 4 * Upsilon_b * a_0 * c1 * g1z1 * z2**2
        - 4 * Upsilon_b * a_0 * c1 * g1z2 * z1**2
        - 4 * Upsilon_b * a_0 * c1 * g2z1 * z2**2
        + 4 * Upsilon_b * a_0 * c1 * g2z2 * z1**2
        + 4 * Upsilon_b * a_0 * c2 * g1z1 * z2
        - 4 * Upsilon_b * a_0 * c2 * g1z2 * z1
        - 4 * Upsilon_b * a_0 * c2 * g2z1 * z2
        + 4 * Upsilon_b * a_0 * c2 * g2z2 * z1
        + 4 * Upsilon_b * a_0 * g1z1 * z2**3
        - 4 * Upsilon_b * a_0 * g1z2 * z1**3
        - 4 * Upsilon_b * a_0 * g2z1 * z2**3
        + 4 * Upsilon_b * a_0 * g2z2 * z1**3
        + 2 * Upsilon_b * c1 * g1z1 * z2**3
        - 2 * Upsilon_b * c1 * g1z2 * z1**3
        - 2 * Upsilon_b * c1 * g2z1 * z2**3
        + 2 * Upsilon_b * c1 * g2z2 * z1**3
        + 2 * Upsilon_b * c2 * g1z1 * z2**2
        - 2 * Upsilon_b * c2 * g1z2 * z1**2
        - 2 * Upsilon_b * c2 * g2z1 * z2**2
        + 2 * Upsilon_b * c2 * g2z2 * z1**2
        + 2 * Upsilon_b * c3 * g1z1 * z2
        - 2 * Upsilon_b * c3 * g1z2 * z1
        - 2 * Upsilon_b * c3 * g2z1 * z2
        + 2 * Upsilon_b * c3 * g2z2 * z1
        - 2 * Upsilon_b * g1z1 * p1z2
        + 2 * Upsilon_b * g1z1 * z2**4
        + 2 * Upsilon_b * g1z2 * p1z1
        - 2 * Upsilon_b * g1z2 * z1**4
        + 2 * Upsilon_b * g2z1 * p1z2
        - 2 * Upsilon_b * g2z1 * z2**4
        - 2 * Upsilon_b * g2z2 * p1z1
        + 2 * Upsilon_b * g2z2 * z1**4
        + 12 * a_0**4 * b_0**2 * z1**2 * z2
        - 12 * a_0**4 * b_0**2 * z1 * z2**2
        + 8 * a_0**4 * b_0 * c1 * z1**2 * z2
        - 8 * a_0**4 * b_0 * c1 * z1 * z2**2
        + 8 * a_0**4 * b_0 * z1**3 * z2
        - 8 * a_0**4 * b_0 * z1 * z2**3
        + 4 * a_0**4 * c1 * z1**3 * z2
        - 4 * a_0**4 * c1 * z1 * z2**3
        + 4 * a_0**4 * c2 * z1**2 * z2
        - 4 * a_0**4 * c2 * z1 * z2**2
        - 4 * a_0**4 * p2z1 * z2
        + 4 * a_0**4 * p2z2 * z1
        + 4 * a_0**4 * z1**4 * z2
        - 4 * a_0**4 * z1 * z2**4
        - 24 * a_0**3 * b_0**3 * z1**2 * z2
        + 24 * a_0**3 * b_0**3 * z1 * z2**2
        - 8 * a_0**3 * b_0**2 * c1 * z1**2 * z2
        + 8 * a_0**3 * b_0**2 * c1 * z1 * z2**2
        - 8 * a_0**3 * b_0**2 * z1**3 * z2
        + 8 * a_0**3 * b_0**2 * z1 * z2**3
        + 6 * a_0**3 * b_0 * c1**2 * z1**2 * z2
        - 6 * a_0**3 * b_0 * c1**2 * z1 * z2**2
        + 2 * a_0**3 * b_0 * c1 * z1**3 * z2
        - 2 * a_0**3 * b_0 * c1 * z1 * z2**3
        - 10 * a_0**3 * b_0 * c2 * z1**2 * z2
        + 10 * a_0**3 * b_0 * c2 * z1 * z2**2
        + 4 * a_0**3 * b_0 * p2z1 * z2
        - 4 * a_0**3 * b_0 * p2z2 * z1
        - 4 * a_0**3 * b_0 * z1**4 * z2
        + 6 * a_0**3 * b_0 * z1**3 * z2**2
        - 6 * a_0**3 * b_0 * z1**2 * z2**3
        + 4 * a_0**3 * b_0 * z1 * z2**4
        + 3 * a_0**3 * c1**2 * z1**3 * z2
        - 3 * a_0**3 * c1**2 * z1 * z2**3
        + 3 * a_0**3 * c1 * c2 * z1**2 * z2
        - 3 * a_0**3 * c1 * c2 * z1 * z2**2
        - 3 * a_0**3 * c1 * p2z1 * z2
        + 3 * a_0**3 * c1 * p2z2 * z1
        + 3 * a_0**3 * c1 * z1**4 * z2
        + 3 * a_0**3 * c1 * z1**3 * z2**2
        - 3 * a_0**3 * c1 * z1**2 * z2**3
        - 3 * a_0**3 * c1 * z1 * z2**4
        - 3 * a_0**3 * c3 * z1**2 * z2
        + 3 * a_0**3 * c3 * z1 * z2**2
        - 3 * a_0**3 * p2z1 * z2**2
        + 3 * a_0**3 * p2z2 * z1**2
        + 3 * a_0**3 * z1**4 * z2**2
        - 3 * a_0**3 * z1**2 * z2**4
        + 12 * a_0**2 * b_0**4 * z1**2 * z2
        - 12 * a_0**2 * b_0**4 * z1 * z2**2
        - 8 * a_0**2 * b_0**3 * c1 * z1**2 * z2
        + 8 * a_0**2 * b_0**3 * c1 * z1 * z2**2
        - 8 * a_0**2 * b_0**3 * z1**3 * z2
        + 8 * a_0**2 * b_0**3 * z1 * z2**3
        - 12 * a_0**2 * b_0**2 * c1**2 * z1**2 * z2
        + 12 * a_0**2 * b_0**2 * c1**2 * z1 * z2**2
        - 12 * a_0**2 * b_0**2 * c1 * z1**3 * z2
        + 12 * a_0**2 * b_0**2 * c1 * z1 * z2**3
        + 12 * a_0**2 * b_0**2 * c2 * z1**2 * z2
        - 12 * a_0**2 * b_0**2 * c2 * z1 * z2**2
        - 12 * a_0**2 * b_0**2 * z1**3 * z2**2
        + 12 * a_0**2 * b_0**2 * z1**2 * z2**3
        - 3 * a_0**2 * b_0 * c1**2 * z1**3 * z2
        + 3 * a_0**2 * b_0 * c1**2 * z1 * z2**3
        - 3 * a_0**2 * b_0 * c1 * c2 * z1**2 * z2
        + 3 * a_0**2 * b_0 * c1 * c2 * z1 * z2**2
        + 3 * a_0**2 * b_0 * c1 * p2z1 * z2
        - 3 * a_0**2 * b_0 * c1 * p2z2 * z1
        - 3 * a_0**2 * b_0 * c1 * z1**4 * z2
        - 3 * a_0**2 * b_0 * c1 * z1**3 * z2**2
        + 3 * a_0**2 * b_0 * c1 * z1**2 * z2**3
        + 3 * a_0**2 * b_0 * c1 * z1 * z2**4
        + 3 * a_0**2 * b_0 * c3 * z1**2 * z2
        - 3 * a_0**2 * b_0 * c3 * z1 * z2**2
        + 3 * a_0**2 * b_0 * p2z1 * z2**2
        - 3 * a_0**2 * b_0 * p2z2 * z1**2
        - 3 * a_0**2 * b_0 * z1**4 * z2**2
        + 3 * a_0**2 * b_0 * z1**2 * z2**4
        + 2 * a_0**2 * c1**2 * z1**3 * z2**2
        - 2 * a_0**2 * c1**2 * z1**2 * z2**3
        + 2 * a_0**2 * c1 * c2 * z1**3 * z2
        - 2 * a_0**2 * c1 * c2 * z1 * z2**3
        - 2 * a_0**2 * c1 * c3 * z1**2 * z2
        + 2 * a_0**2 * c1 * c3 * z1 * z2**2
        - 2 * a_0**2 * c1 * p2z1 * z2**2
        + 2 * a_0**2 * c1 * p2z2 * z1**2
        + 2 * a_0**2 * c1 * z1**4 * z2**2
        - 2 * a_0**2 * c1 * z1**2 * z2**4
        + 2 * a_0**2 * c2**2 * z1**2 * z2
        - 2 * a_0**2 * c2**2 * z1 * z2**2
        - 2 * a_0**2 * c2 * p2z1 * z2
        + 2 * a_0**2 * c2 * p2z2 * z1
        + 2 * a_0**2 * c2 * z1**4 * z2
        - 2 * a_0**2 * c2 * z1**3 * z2**2
        + 2 * a_0**2 * c2 * z1**2 * z2**3
        - 2 * a_0**2 * c2 * z1 * z2**4
        - 2 * a_0**2 * c3 * z1**3 * z2
        + 2 * a_0**2 * c3 * z1 * z2**3
        - 2 * a_0**2 * p2z1 * z2**3
        + 2 * a_0**2 * p2z2 * z1**3
        + 2 * a_0**2 * z1**4 * z2**3
        - 2 * a_0**2 * z1**3 * z2**4
        + 8 * a_0 * b_0**4 * c1 * z1**2 * z2
        - 8 * a_0 * b_0**4 * c1 * z1 * z2**2
        + 8 * a_0 * b_0**4 * z1**3 * z2
        - 8 * a_0 * b_0**4 * z1 * z2**3
        + 6 * a_0 * b_0**3 * c1**2 * z1**2 * z2
        - 6 * a_0 * b_0**3 * c1**2 * z1 * z2**2
        + 2 * a_0 * b_0**3 * c1 * z1**3 * z2
        - 2 * a_0 * b_0**3 * c1 * z1 * z2**3
        - 10 * a_0 * b_0**3 * c2 * z1**2 * z2
        + 10 * a_0 * b_0**3 * c2 * z1 * z2**2
        + 4 * a_0 * b_0**3 * p1z1 * z2
        - 4 * a_0 * b_0**3 * p1z2 * z1
        - 4 * a_0 * b_0**3 * z1**4 * z2
        + 6 * a_0 * b_0**3 * z1**3 * z2**2
        - 6 * a_0 * b_0**3 * z1**2 * z2**3
        + 4 * a_0 * b_0**3 * z1 * z2**4
        - 3 * a_0 * b_0**2 * c1**2 * z1**3 * z2
        + 3 * a_0 * b_0**2 * c1**2 * z1 * z2**3
        - 3 * a_0 * b_0**2 * c1 * c2 * z1**2 * z2
        + 3 * a_0 * b_0**2 * c1 * c2 * z1 * z2**2
        + 3 * a_0 * b_0**2 * c1 * p1z1 * z2
        - 3 * a_0 * b_0**2 * c1 * p1z2 * z1
        - 3 * a_0 * b_0**2 * c1 * z1**4 * z2
        - 3 * a_0 * b_0**2 * c1 * z1**3 * z2**2
        + 3 * a_0 * b_0**2 * c1 * z1**2 * z2**3
        + 3 * a_0 * b_0**2 * c1 * z1 * z2**4
        + 3 * a_0 * b_0**2 * c3 * z1**2 * z2
        - 3 * a_0 * b_0**2 * c3 * z1 * z2**2
        + 3 * a_0 * b_0**2 * p1z1 * z2**2
        - 3 * a_0 * b_0**2 * p1z2 * z1**2
        - 3 * a_0 * b_0**2 * z1**4 * z2**2
        + 3 * a_0 * b_0**2 * z1**2 * z2**4
        - 4 * a_0 * b_0 * c1**2 * z1**3 * z2**2
        + 4 * a_0 * b_0 * c1**2 * z1**2 * z2**3
        - 4 * a_0 * b_0 * c1 * c2 * z1**3 * z2
        + 4 * a_0 * b_0 * c1 * c2 * z1 * z2**3
        + 4 * a_0 * b_0 * c1 * c3 * z1**2 * z2
        - 4 * a_0 * b_0 * c1 * c3 * z1 * z2**2
        + 2 * a_0 * b_0 * c1 * p1z1 * z2**2
        - 2 * a_0 * b_0 * c1 * p1z2 * z1**2
        + 2 * a_0 * b_0 * c1 * p2z1 * z2**2
        - 2 * a_0 * b_0 * c1 * p2z2 * z1**2
        - 4 * a_0 * b_0 * c1 * z1**4 * z2**2
        + 4 * a_0 * b_0 * c1 * z1**2 * z2**4
        - 4 * a_0 * b_0 * c2**2 * z1**2 * z2
        + 4 * a_0 * b_0 * c2**2 * z1 * z2**2
        + 2 * a_0 * b_0 * c2 * p1z1 * z2
        - 2 * a_0 * b_0 * c2 * p1z2 * z1
        + 2 * a_0 * b_0 * c2 * p2z1 * z2
        - 2 * a_0 * b_0 * c2 * p2z2 * z1
        - 4 * a_0 * b_0 * c2 * z1**4 * z2
        + 4 * a_0 * b_0 * c2 * z1**3 * z2**2
        - 4 * a_0 * b_0 * c2 * z1**2 * z2**3
        + 4 * a_0 * b_0 * c2 * z1 * z2**4
        + 4 * a_0 * b_0 * c3 * z1**3 * z2
        - 4 * a_0 * b_0 * c3 * z1 * z2**3
        + 2 * a_0 * b_0 * p1z1 * z2**3
        - 2 * a_0 * b_0 * p1z2 * z1**3
        + 2 * a_0 * b_0 * p2z1 * z2**3
        - 2 * a_0 * b_0 * p2z2 * z1**3
        - 4 * a_0 * b_0 * z1**4 * z2**3
        + 4 * a_0 * b_0 * z1**3 * z2**4
        + a_0 * c1 * p1z1 * z2**3
        - a_0 * c1 * p1z2 * z1**3
        - a_0 * c1 * p2z1 * z2**3
        + a_0 * c1 * p2z2 * z1**3
        + a_0 * c2 * p1z1 * z2**2
        - a_0 * c2 * p1z2 * z1**2
        - a_0 * c2 * p2z1 * z2**2
        + a_0 * c2 * p2z2 * z1**2
        + a_0 * c3 * p1z1 * z2
        - a_0 * c3 * p1z2 * z1
        - a_0 * c3 * p2z1 * z2
        + a_0 * c3 * p2z2 * z1
        - a_0 * p1z1 * p2z2
        + a_0 * p1z1 * z2**4
        + a_0 * p1z2 * p2z1
        - a_0 * p1z2 * z1**4
        - a_0 * p2z1 * z2**4
        + a_0 * p2z2 * z1**4
        + 4 * b_0**4 * c1 * z1**3 * z2
        - 4 * b_0**4 * c1 * z1 * z2**3
        + 4 * b_0**4 * c2 * z1**2 * z2
        - 4 * b_0**4 * c2 * z1 * z2**2
        - 4 * b_0**4 * p1z1 * z2
        + 4 * b_0**4 * p1z2 * z1
        + 4 * b_0**4 * z1**4 * z2
        - 4 * b_0**4 * z1 * z2**4
        + 3 * b_0**3 * c1**2 * z1**3 * z2
        - 3 * b_0**3 * c1**2 * z1 * z2**3
        + 3 * b_0**3 * c1 * c2 * z1**2 * z2
        - 3 * b_0**3 * c1 * c2 * z1 * z2**2
        - 3 * b_0**3 * c1 * p1z1 * z2
        + 3 * b_0**3 * c1 * p1z2 * z1
        + 3 * b_0**3 * c1 * z1**4 * z2
        + 3 * b_0**3 * c1 * z1**3 * z2**2
        - 3 * b_0**3 * c1 * z1**2 * z2**3
        - 3 * b_0**3 * c1 * z1 * z2**4
        - 3 * b_0**3 * c3 * z1**2 * z2
        + 3 * b_0**3 * c3 * z1 * z2**2
        - 3 * b_0**3 * p1z1 * z2**2
        + 3 * b_0**3 * p1z2 * z1**2
        + 3 * b_0**3 * z1**4 * z2**2
        - 3 * b_0**3 * z1**2 * z2**4
        + 2 * b_0**2 * c1**2 * z1**3 * z2**2
        - 2 * b_0**2 * c1**2 * z1**2 * z2**3
        + 2 * b_0**2 * c1 * c2 * z1**3 * z2
        - 2 * b_0**2 * c1 * c2 * z1 * z2**3
        - 2 * b_0**2 * c1 * c3 * z1**2 * z2
        + 2 * b_0**2 * c1 * c3 * z1 * z2**2
        - 2 * b_0**2 * c1 * p1z1 * z2**2
        + 2 * b_0**2 * c1 * p1z2 * z1**2
        + 2 * b_0**2 * c1 * z1**4 * z2**2
        - 2 * b_0**2 * c1 * z1**2 * z2**4
        + 2 * b_0**2 * c2**2 * z1**2 * z2
        - 2 * b_0**2 * c2**2 * z1 * z2**2
        - 2 * b_0**2 * c2 * p1z1 * z2
        + 2 * b_0**2 * c2 * p1z2 * z1
        + 2 * b_0**2 * c2 * z1**4 * z2
        - 2 * b_0**2 * c2 * z1**3 * z2**2
        + 2 * b_0**2 * c2 * z1**2 * z2**3
        - 2 * b_0**2 * c2 * z1 * z2**4
        - 2 * b_0**2 * c3 * z1**3 * z2
        + 2 * b_0**2 * c3 * z1 * z2**3
        - 2 * b_0**2 * p1z1 * z2**3
        + 2 * b_0**2 * p1z2 * z1**3
        + 2 * b_0**2 * z1**4 * z2**3
        - 2 * b_0**2 * z1**3 * z2**4
        - b_0 * c1 * p1z1 * z2**3
        + b_0 * c1 * p1z2 * z1**3
        + b_0 * c1 * p2z1 * z2**3
        - b_0 * c1 * p2z2 * z1**3
        - b_0 * c2 * p1z1 * z2**2
        + b_0 * c2 * p1z2 * z1**2
        + b_0 * c2 * p2z1 * z2**2
        - b_0 * c2 * p2z2 * z1**2
        - b_0 * c3 * p1z1 * z2
        + b_0 * c3 * p1z2 * z1
        + b_0 * c3 * p2z1 * z2
        - b_0 * c3 * p2z2 * z1
        + b_0 * p1z1 * p2z2
        - b_0 * p1z1 * z2**4
        - b_0 * p1z2 * p2z1
        + b_0 * p1z2 * z1**4
        + b_0 * p2z1 * z2**4
        - b_0 * p2z2 * z1**4
    ) / (
        2 * Upsilon_b * g1z1
        - 2 * Upsilon_b * g1z2
        - 2 * Upsilon_b * g2z1
        + 2 * Upsilon_b * g2z2
        + 4 * a_0 * b_0**3 * z1
        - 4 * a_0 * b_0**3 * z2
        + 3 * a_0 * b_0**2 * c1 * z1
        - 3 * a_0 * b_0**2 * c1 * z2
        + 3 * a_0 * b_0**2 * z1**2
        - 3 * a_0 * b_0**2 * z2**2
        + 2 * a_0 * b_0 * c1 * z1**2
        - 2 * a_0 * b_0 * c1 * z2**2
        + 2 * a_0 * b_0 * c2 * z1
        - 2 * a_0 * b_0 * c2 * z2
        + 2 * a_0 * b_0 * z1**3
        - 2 * a_0 * b_0 * z2**3
        + a_0 * c1 * z1**3
        - a_0 * c1 * z2**3
        + a_0 * c2 * z1**2
        - a_0 * c2 * z2**2
        + a_0 * c3 * z1
        - a_0 * c3 * z2
        - a_0 * p2z1
        + a_0 * p2z2
        + a_0 * z1**4
        - a_0 * z2**4
        - 4 * b_0**4 * z1
        + 4 * b_0**4 * z2
        - 3 * b_0**3 * c1 * z1
        + 3 * b_0**3 * c1 * z2
        - 3 * b_0**3 * z1**2
        + 3 * b_0**3 * z2**2
        - 2 * b_0**2 * c1 * z1**2
        + 2 * b_0**2 * c1 * z2**2
        - 2 * b_0**2 * c2 * z1
        + 2 * b_0**2 * c2 * z2
        - 2 * b_0**2 * z1**3
        + 2 * b_0**2 * z2**3
        - b_0 * c1 * z1**3
        + b_0 * c1 * z2**3
        - b_0 * c2 * z1**2
        + b_0 * c2 * z2**2
        - b_0 * c3 * z1
        + b_0 * c3 * z2
        + b_0 * p2z1
        - b_0 * p2z2
        - b_0 * z1**4
        + b_0 * z2**4
    )

    return alph1, alph2, alph3, alph4, alph5, alph6, alph7, alph10
