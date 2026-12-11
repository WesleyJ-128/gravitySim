import numpy as n

def RK4_predictors(x1, x2, y: n.ndarray, dydx):
    n_eq = len(dydx)
    h = x2 - x1
    half_h = 0.5 * h
    k1 = n.zeros([n_eq, 2])
    k2 = n.zeros([n_eq, 2])
    k3 = n.zeros([n_eq, 2])
    k4 = n.zeros([n_eq, 2])
    for i in range(n_eq):
        k1[i] = dydx[i](x1, y)
    for i in range(n_eq):
        k2[i] = dydx[i](x1 + half_h, y + half_h * k1)
    for i in range(n_eq):
        k3[i] = dydx[i](x1 + half_h, y + half_h * k2)
    for i in range(n_eq):
        k3[i] = dydx[i](x2, y + k3 * h)
    return (k1 + 2 * k2 + 2 * k3 + k4) / 6

def RK375_predictors(x1, x2, y: n.ndarray, dydx):
    n_eq = len(dydx)
    h = x2 - x1
    third_h = (1 / 3) * h
    two_third_h = (2 / 3) * h
    k1 = n.zeros([n_eq, 2])
    k2 = n.zeros([n_eq, 2])
    k3 = n.zeros([n_eq, 2])
    k4 = n.zeros([n_eq, 2])
    for i in range(n_eq):
        k1[i] = dydx[i](x1, y)
    for i in range(n_eq):
        k2[i] = dydx[i](x1 + third_h, y + third_h * k1)
    for i in range(n_eq):
        k3[i] = dydx[i](x1 + two_third_h, y + h * ((-1/3) * k1 + k2))
    for i in range(n_eq):
        k3[i] = dydx[i](x2, y + (k1 - k2 + k3) * h)
    return (k1 + 3 * k2 + 3 * k3 + k4) / 8