"""One outer fold, input set and kernel: objective, bounds, starts and held-out predictions.

The mathematics is that of fit_fold.py (grouped_gp.grouped_loss and p1d_objective.nonlinear_objective, unchanged,
so that laptop checkpoints stay valid). Only the 29 training boxes of the outer fold enter the objective; held-out
rows are used for their inputs alone, in ``predict``.
"""
import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import qmc

from grouped_gp import grouped_loss, kernel
from nested_pressure import COMMON, INPUTS, SETS, projection, transform_target
from p1d_objective import nonlinear_objective

LOG_LENGTH = tuple(np.log([0.02, 1000.0]))
LOG_NUGGET = tuple(np.log([1e-9, 1e-3]))
JITTER = 1e-8


@dataclass(frozen=True)
class Spec:
    """Candidate definition. Architecture IDs follow optimization_plan.md section 4."""

    fold: str
    model: str
    stage: str = "E"
    family: str = "matern52"
    mixture: bool = False
    ratio: bool = False

    @property
    def architecture(self):
        return self.family + (".mixture" if self.mixture else "") + (".ratio" if self.ratio else "")

    @property
    def tag(self):
        return f"{self.model}.{self.stage}.{self.architecture}"

    def matches(self, manifest):
        return all(manifest.get(key) == value for key, value in asdict(self).items())


def math_hashes():
    """Digest of every module that defines the objective (part of a checkpoint's identity)."""
    import grouped_gp
    import nested_pressure
    import p1d_objective

    return {Path(m.__file__).name: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
            for m in (grouped_gp, nested_pressure, p1d_objective)}


class Problem:
    def __init__(self, data, spec):
        self.data, self.spec = data, spec
        groups = data["group"]
        cube = np.arange(len(groups)) < data["n"]
        if spec.fold != "full" and spec.fold not in groups[cube]:
            raise ValueError(f"unknown outer fold {spec.fold}")
        self.rows = rows = np.flatnonzero(cube & (groups != spec.fold))
        self.held = np.flatnonzero(~cube if spec.fold == "full" else groups == spec.fold)
        assert not set(groups[rows]) & set(groups[self.held])
        self.boxes = np.unique(groups[rows])
        self.blocks = np.stack([np.flatnonzero(groups[rows] == g) for g in self.boxes])
        self.labels = labels = COMMON + SETS[spec.model]
        x = data["raw"][:, [INPUTS.index(key) for key in labels]].copy()
        x[:, 0] = np.log(x[:, 0])
        if spec.model == "kF_kFfilt":
            x[:, -1] = np.log(x[:, -1] / x[:, -2] if spec.ratio else x[:, -1])
        self.center, self.spread = x[rows].mean(0), x[rows].std(0)
        self.x = (x - self.center) / self.spread
        self.truth = transform_target(data["y"][rows])
        self.scale, self.mean = self.truth.std(0), self.truth.mean(0)
        self.y = (self.truth - self.mean) / self.scale
        self.dim = len(labels)
        self.fit_mean = spec.stage != "A"
        self.tune_nugget = spec.stage in "DE"
        if spec.stage in "CDE":
            self.loss = nonlinear_objective(data, rows, self.truth, self.scale, spec.stage == "E")
        else:
            jac = data["jac"][rows] * self.scale

            def linear_loss(residual):
                dp = 100 * np.einsum("nka,na->nk", jac, residual)
                return np.mean(dp**2), (200 / dp.size) * np.einsum("nka,nk->na", jac, dp)

            self.loss = linear_loss
        bounds = [LOG_LENGTH] * self.dim + [LOG_NUGGET] * self.tune_nugget + [(0.0, 1.0)] * spec.mixture
        self.low, self.high = np.array(bounds).T

    def raw_evaluate(self, point):
        """log MSE and its gradient; raises LinAlgError on a failed factorization."""
        value, gradient = grouped_loss(
            np.asarray(point), self.x[self.rows], self.y, self.blocks, self.loss, family=self.spec.family,
            fit_mean=self.fit_mean, tune_nugget=self.tune_nugget, mixture=self.spec.mixture)
        return np.log(value), gradient / value

    def evaluate(self, point):
        """As ``raw_evaluate``; (inf, 0) where the likelihood is undefined."""
        point = np.asarray(point, dtype=float)
        bad = np.inf, np.zeros_like(point)
        if not np.all(np.isfinite(point)) or np.any(point < self.low - 1e-12) or np.any(point > self.high + 1e-12):
            return bad
        try:
            with np.errstate(all="ignore"):
                value, gradient = self.raw_evaluate(point)
        except np.linalg.LinAlgError:
            return bad
        return (float(value), gradient) if np.isfinite(value) and np.all(np.isfinite(gradient)) else bad

    def start(self, length, nugget=1e-7, weight=0.5):
        return np.r_[np.broadcast_to(np.log(length), self.dim), [np.log(nugget)] if self.tune_nugget else [],
                     [weight] if self.spec.mixture else []].astype(float)

    def designed_starts(self):
        """The eight starts of the plan; ``sobol_starts(5)`` onwards are the spares."""
        fixed = {"length1": self.start(1), "length3": self.start(3),
                 "inactive": self.start([3] * (self.dim - 1) + [300])}
        return fixed | {f"sobol{i}": p for i, p in enumerate(self.sobol_starts()[:5])}

    def sobol_starts(self):
        # The prefix of a scrambled sequence does not depend on its length: the first five are the laptop's.
        unit = qmc.Sobol(len(self.low), scramble=True, seed=982).random_base2(5)
        low, high = self.low.copy(), self.high.copy()
        low[: self.dim], high[: self.dim] = np.log([0.3, 30])
        return qmc.scale(unit, low, high)

    def wide_starts(self):
        """Independent starts over long lengths and the full nugget range, outside the box of ``sobol_starts``."""
        unit = qmc.Sobol(len(self.low), scramble=True, seed=983).random_base2(7)
        low, high = self.low.copy(), self.high.copy()
        low[: self.dim], high[: self.dim] = np.log([1.0, 600.0])
        return qmc.scale(unit, low, high)

    def transfer(self, point, source):
        """Start from the optimum of another candidate of the same fold and inputs (previous stage or kernel)."""
        other = Problem.layout(source)
        new = self.start(np.exp(point[: self.dim]))
        if self.tune_nugget and other["nugget"]:
            new[self.dim] = point[self.dim]
        if self.spec.mixture:
            new[-1] = point[-1] if source.mixture else 1.0
        return new

    def from_control(self, point, source):
        """Start at the kF-only optimum with the added input switched off (exactly for the mixture)."""
        lengths = np.r_[point[: self.dim - 1], np.log(3.0) if self.spec.mixture else LOG_LENGTH[1]]
        new = self.start(np.exp(lengths), weight=0.0)
        new[: self.dim] = np.clip(lengths, self.low[: self.dim], self.high[: self.dim])
        if self.tune_nugget and Problem.layout(source)["nugget"]:
            new[self.dim] = point[self.dim - 1]
        return new

    @staticmethod
    def layout(spec):
        return {"nugget": spec.stage in "DE"}

    def predict(self, point, rows=None):
        """Final GP on every training row: transformed targets at ``rows`` (held-out by default) and its state."""
        rows = self.held if rows is None else rows
        point = np.asarray(point)
        nugget = np.exp(point[self.dim]) if self.tune_nugget else 1e-7
        weight = point[-1] if self.spec.mixture else None
        train = self.x[self.rows]
        covariance = kernel(train, train, point[: self.dim], self.spec.family, weight)
        covariance.flat[:: len(train) + 1] += nugget + JITTER
        factor = cho_factor(covariance)
        if self.fit_mean:
            q1 = cho_solve(factor, np.ones(len(train)))
            intercept = q1 @ self.y / q1.sum()
        else:
            intercept = np.zeros(self.y.shape[1])
        alpha = cho_solve(factor, self.y - intercept)
        target = self.mean + self.scale * (intercept + kernel(
            self.x[rows], train, point[: self.dim], self.spec.family, weight) @ alpha)
        return target, dict(alpha=alpha, intercept=intercept)

    def spectra(self, target, rows=None):
        rows = self.held if rows is None else rows
        project, _ = projection(self.data["kk"], self.data["mu"], self.data["weights"])
        return np.asarray(project(target, self.data["lin"][rows], self.data["growth"][rows]))

    def box_scores(self, point):
        """Inner leave-one-simulation-out loss E (percent squared) of every training box, by band."""
        weight = point[-1] if self.spec.mixture else None
        nugget = np.exp(point[self.dim]) if self.tune_nugget else 1e-7
        train = self.x[self.rows]
        covariance = kernel(train, train, np.asarray(point)[: self.dim], self.spec.family, weight)
        covariance.flat[:: len(train) + 1] += nugget + JITTER
        precision = cho_solve(cho_factor(covariance), np.eye(len(train)))
        if self.fit_mean:
            q1 = precision.sum(1)
            precision -= np.outer(q1, q1) / q1.sum()
        alpha = precision @ self.y
        residual = np.empty_like(alpha)
        residual[self.blocks] = np.linalg.solve(
            precision[self.blocks[:, :, None], self.blocks[:, None, :]], alpha[self.blocks])
        spectra = self.spectra(self.truth - residual * self.scale, self.rows)
        error = (100 * np.log(spectra / self.data["reference"][self.rows]))**2
        k = self.data["k"]
        bands = [k < 1, (k >= 1) & (k < 3), k >= 3]
        return np.array([[error[b][:, m].mean() for m in bands] for b in self.blocks])
