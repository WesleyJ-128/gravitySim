import numpy as n

def RK4_predictors(x1, x2, y: n.ndarray, dydx: list[function]):
    n_eq = len(dydx)
    h = x2 - x1
    half_h = 0.5 * h
    k1 = n.zeros([1, n_eq])
    k2 = n.zeros([1, n_eq])
    k3 = n.zeros([1, n_eq])
    k4 = n.zeros([1, n_eq])
    for i in range(n_eq):
        k1[i] = dydx[i](x1, y)
    for i in range(n_eq):
        k2[i] = dydx[i](x1 + half_h, y + half_h * k1)
    for i in range(n_eq):
        k3[i] = dydx[i](x1 + half_h, y + half_h * k2)
    for i in range(n_eq):
        k3[i] = dydx[i](x2, y + k3 * h)
    return (k1 + 2 * k2 + 2 * k3 + k4) / 6