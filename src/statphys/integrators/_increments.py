"""Numerical increments on validated arrays, shared by scalar and vector solvers."""


def euler(drift, kick, dt):
    return dt * drift + kick


def heun(predictor_increment, drift_end, kick_end, dt):
    return 0.5 * (predictor_increment + dt * drift_end + kick_end)


def milstein(correction, dw, dt):
    return 0.5 * correction * (dw * dw - dt)
