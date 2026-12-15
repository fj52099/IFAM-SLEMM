"""Exact two-trait REML with six covariance parameters and two intercepts.

Caller supplies phenotype-standardized training responses and matched kernel
blocks. This module never reads phenotype files or accesses a test response.
Kernel cross blocks must be constructed from compatible features by the caller.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
from scipy import linalg, optimize, sparse
from scipy.linalg.blas import dsyrk
from scipy.linalg.lapack import dpotri


PARAMETER_NAMES = ["log_g1", "log_g2", "log_e1", "log_e2", "atanh_rg", "atanh_re"]


def _covariances(theta):
    """No variance floor or correlation penalty is imposed."""
    theta = np.asarray(theta, dtype=np.float64)
    if theta.shape != (6,) or not np.isfinite(theta).all():
        raise ValueError("Six finite unconstrained covariance parameters required")
    with np.errstate(over="raise", under="ignore", invalid="raise"):
        g1, g2, e1, e2 = np.exp(theta[:4])
        sg = float(np.exp(0.5 * (theta[0] + theta[1])))
        se = float(np.exp(0.5 * (theta[2] + theta[3])))
    if min(g1, g2, e1, e2) <= 0 or not np.isfinite([g1, g2, e1, e2, sg, se]).all():
        raise FloatingPointError("Log variance under/overflow; no artificial floor applied")
    rg, re = np.tanh(theta[4:])
    return dict(g1=float(g1), g2=float(g2), e1=float(e1), e2=float(e2),
                rg=float(rg), re=float(re), g12=float(rg * sg), e12=float(re * se),
                genetic_sd_product=sg, residual_sd_product=se)


class NumericalEvaluationError(RuntimeError):
    def __init__(self, message, history):
        super().__init__(message)
        self.history = history


class BivariateREML:
    def __init__(self, y1, y2, K11, K22, K12, E12, progress=None):
        self.y1 = np.asarray(y1, dtype=np.float64)
        self.y2 = np.asarray(y2, dtype=np.float64)
        if self.y1.ndim != 1 or self.y2.ndim != 1:
            raise ValueError("Training responses must be one-dimensional vectors")
        self.n1, self.n2 = len(self.y1), len(self.y2)
        self.n = self.n1 + self.n2
        if min(self.n1, self.n2) < 3 or not np.isfinite(np.r_[self.y1, self.y2]).all():
            raise ValueError("Both traits require at least three finite training observations")
        self.y = np.r_[self.y1, self.y2]
        self.K11 = np.asarray(K11, dtype=np.float64)
        self.K22 = np.asarray(K22, dtype=np.float64)
        self.K12 = np.asarray(K12, dtype=np.float64)
        for name, matrix, shape in [("K11", self.K11, (self.n1, self.n1)),
                                     ("K22", self.K22, (self.n2, self.n2)),
                                     ("K12", self.K12, (self.n1, self.n2))]:
            if matrix.shape != shape or not np.isfinite(matrix).all():
                raise ValueError(f"Invalid {name} shape/values")
        for name, matrix in [("K11", self.K11), ("K22", self.K22)]:
            difference = np.max(np.abs(matrix - matrix.T))
            if difference > 1e-8 * max(1.0, float(np.max(np.abs(matrix)))):
                raise ValueError(f"{name} is not symmetric")
        if sparse.issparse(E12):
            incidence = E12.tocoo()
            if incidence.shape != (self.n1, self.n2):
                raise ValueError("E12 shape mismatch")
            incidence.sum_duplicates()
            keep = incidence.data != 0
            self.erow, self.ecol = incidence.row[keep], incidence.col[keep]
            values = incidence.data[keep]
        else:
            E12 = np.asarray(E12)
            if E12.shape != (self.n1, self.n2) or not np.isfinite(E12).all():
                raise ValueError("E12 shape/values mismatch")
            self.erow, self.ecol = np.nonzero(E12)
            values = E12[self.erow, self.ecol]
        if not np.all(values == 1) or len(np.unique(self.erow)) != len(self.erow) or len(np.unique(self.ecol)) != len(self.ecol):
            raise ValueError("E12 must connect each shared individual at most once, with 0/1 entries")
        self.history = []
        self.iterations = []
        self.progress = progress
        self.started = time.monotonic()
        self.started_cpu = time.process_time()
        self._cache_theta = None
        self._cache_result = None

    def covariance(self, theta):
        c = _covariances(theta)
        V = np.empty((self.n, self.n), dtype=np.float64, order="F")
        V[:self.n1, :self.n1] = c["g1"] * self.K11
        V[self.n1:, self.n1:] = c["g2"] * self.K22
        V[:self.n1, self.n1:] = c["g12"] * self.K12
        V[self.erow, self.n1 + self.ecol] += c["e12"]
        V[self.n1:, :self.n1] = V[:self.n1, self.n1:].T
        d = np.arange(self.n)
        V[d[:self.n1], d[:self.n1]] += c["e1"]
        V[d[self.n1:], d[self.n1:]] += c["e2"]
        return V, c

    def evaluate(self, theta):
        theta = np.asarray(theta, dtype=np.float64)
        if self._cache_theta is not None and np.array_equal(theta, self._cache_theta):
            return self._cache_result
        started = time.monotonic()
        started_cpu = time.process_time()
        try:
            V, c = self.covariance(theta)
            factor, lower = linalg.cho_factor(V, lower=True, overwrite_a=True, check_finite=False)
            logdet_v = 2.0 * float(np.log(np.diag(factor)).sum())
            rhs = np.empty((self.n, 3), dtype=np.float64, order="F")
            rhs[:, 0] = self.y
            rhs[:, 1:] = 0
            rhs[:self.n1, 1] = 1
            rhs[self.n1:, 2] = 1
            solved = linalg.cho_solve((factor, lower), rhs, overwrite_b=True, check_finite=False)
            viy, vix = solved[:, 0], solved[:, 1:]
            xtvix = np.stack((vix[:self.n1].sum(0), vix[self.n1:].sum(0)))
            xtvix = 0.5 * (xtvix + xtvix.T)
            small_chol = linalg.cholesky(xtvix, lower=True, check_finite=False)
            xtviy = np.array([viy[:self.n1].sum(), viy[self.n1:].sum()])
            beta = linalg.cho_solve((small_chol, True), xtviy, check_finite=False)
            alpha = viy - vix @ beta
            logdet_x = 2.0 * float(np.log(np.diag(small_chol)).sum())
            ypy = float(self.y @ alpha)
            nll = 0.5 * ((self.n - 2) * math.log(2 * math.pi) + logdet_v + logdet_x + ypy)
            # Invert the Cholesky in place; dp otri only writes the lower half.
            # A rank-two BLAS update constructs P without an n*n temporary.
            P, info = dpotri(factor, lower=1, overwrite_c=1)
            if info:
                raise linalg.LinAlgError(f"dpotri info={info}")
            A = linalg.solve_triangular(small_chol, vix.T, lower=True, check_finite=False).T
            P = dsyrk(-1.0, np.asfortranarray(A), beta=1.0, c=P, lower=1, overwrite_c=1)
            for row in range(self.n):
                P[:row, row] = P[row, :row]
            a1, a2 = alpha[:self.n1], alpha[self.n1:]
            P11, P22, P12 = P[:self.n1, :self.n1], P[self.n1:, self.n1:], P[:self.n1, self.n1:]
            score_g1 = 0.5 * (float(np.einsum("ij,ij->", P11, self.K11)) - float(a1 @ (self.K11 @ a1)))
            score_g2 = 0.5 * (float(np.einsum("ij,ij->", P22, self.K22)) - float(a2 @ (self.K22 @ a2)))
            score_g12 = float(np.einsum("ij,ij->", P12, self.K12)) - float(a1 @ (self.K12 @ a2))
            score_e1 = 0.5 * (float(np.trace(P11)) - float(a1 @ a1))
            score_e2 = 0.5 * (float(np.trace(P22)) - float(a2 @ a2))
            score_e12 = float(P12[self.erow, self.ecol].sum()) - float(a1[self.erow] @ a2[self.ecol])
            gradient = np.array([
                c["g1"] * score_g1 + 0.5 * c["g12"] * score_g12,
                c["g2"] * score_g2 + 0.5 * c["g12"] * score_g12,
                c["e1"] * score_e1 + 0.5 * c["e12"] * score_e12,
                c["e2"] * score_e2 + 0.5 * c["e12"] * score_e12,
                c["genetic_sd_product"] * (1 - c["rg"] ** 2) * score_g12,
                c["residual_sd_product"] * (1 - c["re"] ** 2) * score_e12])
            if not np.isfinite(nll) or not np.isfinite(gradient).all():
                raise FloatingPointError("Nonfinite exact REML objective/gradient")
        except (linalg.LinAlgError, FloatingPointError, OverflowError) as exc:
            row = dict(evaluation=len(self.history) + 1, status="NUMERICAL_FAILURE",
                       theta=theta.tolist(), error=str(exc), seconds=time.monotonic() - started,
                       cpu_seconds=time.process_time() - started_cpu)
            self.history.append(row)
            if self.progress:
                self.progress(row)
            raise NumericalEvaluationError(str(exc), self.history) from exc
        row = dict(evaluation=len(self.history) + 1, status="EVALUATED", negative_reml=nll,
                   theta=theta.tolist(), covariances=c, gradient=gradient.tolist(),
                   gradient_max=float(np.abs(gradient).max()), seconds=time.monotonic() - started,
                   cpu_seconds=time.process_time() - started_cpu,
                   cumulative_seconds=time.monotonic() - self.started)
        self.history.append(row)
        if self.progress:
            self.progress(row)
        value = dict(nll=nll, gradient=gradient, beta=beta.copy(), alpha=alpha.copy(), covariances=c)
        self._cache_theta, self._cache_result = theta.copy(), value
        return value

    def objective(self, theta):
        value = self.evaluate(theta)
        return value["nll"], value["gradient"]

    def callback(self, theta):
        value = self.evaluate(theta)
        self.iterations.append(dict(iteration=len(self.iterations) + 1,
                                    evaluation=len(self.history), negative_reml=value["nll"],
                                    gradient_max=float(np.abs(value["gradient"]).max()),
                                    theta=np.asarray(theta).tolist()))


def fit(y1, y2, K11, K22, K12, E12, initial_variances=None,
        maxiter=100, maxfun=150, gtol=1e-5, ftol=1e-10, progress=None):
    """Fit one deterministic start; rg=re=0 initially. No extra starts/floors.

    initial_variances: dict g1,g2,e1,e2 on the caller's standardized-y scale.
    Returned alpha is split into alpha1/alpha2 for target-trait prediction.
    Native optimizer success, objective changes and gradient are all reported.
    """
    model = BivariateREML(y1, y2, K11, K22, K12, E12, progress=progress)
    variances = dict(g1=0.5, g2=0.5, e1=0.5, e2=0.5)
    if initial_variances is not None:
        unknown = set(initial_variances) - set(variances)
        if unknown:
            raise ValueError("Unknown initial variance keys: " + repr(unknown))
        variances.update({k: float(v) for k, v in initial_variances.items()})
    if min(variances.values()) <= 0 or not np.isfinite(list(variances.values())).all():
        raise ValueError("Log parameterization requires positive finite initial variances; no floor is added")
    initial = np.r_[np.log([variances[k] for k in ("g1", "g2", "e1", "e2")]), 0.0, 0.0]
    first = model.evaluate(initial)
    optimum = optimize.minimize(model.objective, initial, method="L-BFGS-B", jac=True,
                                callback=model.callback,
                                options=dict(maxiter=int(maxiter), maxfun=int(maxfun),
                                             gtol=float(gtol), ftol=float(ftol), maxls=20))
    last = model.evaluate(optimum.x)
    c = last["covariances"]
    return dict(alpha1=last["alpha"][:model.n1], alpha2=last["alpha"][model.n1:],
                beta=last["beta"], covariances=c, theta=optimum.x.copy(),
                status=dict(optimizer="SCIPY_L_BFGS_B_EXACT_REML_ANALYTIC_GRADIENT",
                            success=bool(optimum.success), status=int(optimum.status),
                            message=str(optimum.message), nit=int(optimum.nit),
                            nfev=int(optimum.nfev), recorded_evaluations=len(model.history),
                            negative_reml=last["nll"], initial_negative_reml=first["nll"],
                            objective_improvement=first["nll"] - last["nll"],
                            gradient=last["gradient"].tolist(),
                            gradient_max=float(np.abs(last["gradient"]).max()),
                            gradient_tolerance=float(gtol), objective_tolerance=float(ftol),
                            gradient_converged=bool(np.abs(last["gradient"]).max() <= gtol),
                            n_trait1=model.n1, n_trait2=model.n2,
                            n_overlapping_individuals=len(model.erow),
                            residual_correlation_identifiable=len(model.erow) > 0,
                            correlation_parameterization="tanh; no artificial clipping",
                            variance_parameterization="exp; no variance floor; zeros only approached as limits",
                            genetic_fraction_trait1=c["g1"] / (c["g1"] + c["e1"]),
                            genetic_fraction_trait2=c["g2"] / (c["g2"] + c["e2"]),
                            runtime_sec=time.monotonic() - model.started,
                            cpu_seconds=time.process_time() - model.started_cpu,
                            first_evaluation_sec=model.history[0]["seconds"],
                            approximate_single_dense_matrix_bytes=model.n ** 2 * 8,
                            maxiter=int(maxiter), maxfun=int(maxfun), starts=1),
                history=model.history, iteration_history=model.iterations)


def predict(result, C11test, C12test):
    """Target-trait mean for new individuals, with no test residual sharing.

    C11test is target test x target training kernel; C12test is target test x
    auxiliary training cross kernel. Neither includes fitted covariance scales.
    Caller converts the returned standardized values to target phenotype units.
    """
    C11test, C12test = np.asarray(C11test, dtype=float), np.asarray(C12test, dtype=float)
    a1, a2 = result["alpha1"], result["alpha2"]
    if (C11test.ndim != 2 or C12test.ndim != 2 or C11test.shape[1] != len(a1)
            or C12test.shape[1] != len(a2) or C11test.shape[0] != C12test.shape[0]
            or not np.isfinite(C11test).all() or not np.isfinite(C12test).all()):
        raise ValueError("Prediction cross-kernel dimensions/values mismatch")
    c = result["covariances"]
    return result["beta"][0] + c["g1"] * (C11test @ a1) + c["g12"] * (C12test @ a2)


def selfcheck():
    rng = np.random.default_rng(20261118)
    n1, n2, m = 17, 22, 12
    Z = rng.normal(size=(26, m)) / np.sqrt(m)
    ix1, ix2 = np.arange(n1), np.arange(4, 4 + n2)
    a = Z[ix1] * np.sqrt(np.linspace(0.4, 1.6, m))
    b = Z[ix2] * np.sqrt(np.linspace(1.7, 0.3, m))
    K11, K22, K12 = a @ a.T, b @ b.T, a @ b.T
    E = (ix1[:, None] == ix2[None, :]).astype(float)
    y1, y2 = rng.normal(size=n1), rng.normal(size=n2)
    model = BivariateREML(y1, y2, K11, K22, K12, E)
    theta = np.r_[np.log([0.4, 0.7, 0.5, 0.6]), np.arctanh([0.3, -0.2])]
    actual = model.evaluate(theta)
    numeric = np.zeros(6)
    step = 1e-5
    for j in range(6):
        plus, minus = theta.copy(), theta.copy()
        plus[j] += step
        minus[j] -= step
        numeric[j] = (model.evaluate(plus)["nll"] - model.evaluate(minus)["nll"]) / (2 * step)
    difference = float(np.max(np.abs(numeric - actual["gradient"])))
    if difference > 1e-6:
        raise AssertionError(f"Analytic gradient mismatch {difference}: {actual['gradient']} vs {numeric}")
    V, c = model.covariance(theta)
    X = np.zeros((n1 + n2, 2))
    X[:n1, 0], X[n1:, 1] = 1, 1
    Vi = np.linalg.inv(V)
    P = Vi - Vi @ X @ np.linalg.solve(X.T @ Vi @ X, X.T @ Vi)
    direct = 0.5 * ((n1 + n2 - 2) * np.log(2 * np.pi) + np.linalg.slogdet(V)[1]
                    + np.linalg.slogdet(X.T @ Vi @ X)[1] + model.y @ P @ model.y)
    if abs(direct - actual["nll"]) > 1e-9 or np.max(np.abs(P @ model.y - actual["alpha"])) > 1e-9:
        raise AssertionError("REML objective/alpha disagrees with direct inverse formula")
    fitted = fit(y1, y2, K11, K22, K12, E, maxiter=100, maxfun=150)
    c = fitted["covariances"]
    test = Z[24:26]
    C11, C12 = test @ a.T, test @ b.T
    prediction = predict(fitted, C11, C12)
    direct_prediction = fitted["beta"][0] + np.column_stack((c["g1"] * C11, c["g12"] * C12)) @ np.r_[fitted["alpha1"], fitted["alpha2"]]
    if not np.allclose(prediction, direct_prediction, atol=1e-10, rtol=1e-10):
        raise AssertionError("Prediction mismatch")
    if fitted["status"]["objective_improvement"] < -1e-8:
        raise AssertionError("REML optimization worsened objective")
    print(json.dumps({"status": "SELFCHECK_PASS", "max_gradient_absolute_error": difference,
                      "direct_reml_difference": abs(direct - actual["nll"]),
                      "optimizer_status": fitted["status"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["selfcheck"])
    args = parser.parse_args()
    selfcheck()
