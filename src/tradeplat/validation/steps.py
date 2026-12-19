"""The validation protocol, one plug-in per step (Section 6 of the spec).

Each step gets the shared ValidationContext and returns a StepResult with
PASS / FAIL / SKIP / INFO / PENDING and a plain-language reason. Add your own
step with ``@register_validation_step("name")`` and list it under
``validation.steps`` in config.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from datetime import date
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from tradeplat.core.registry import register_validation_step
from tradeplat.validation.context import Status, StepResult, ValidationContext, daily_returns, slice_returns
from tradeplat.validation.stats import deflated_sharpe, max_drawdown, sharpe


class ValidationStep(ABC):
    name: ClassVar[str] = "unnamed"
    title: ClassVar[str] = ""

    @abstractmethod
    def run(self, ctx: ValidationContext) -> StepResult: ...

    def result(self, status: Status, reason: str, **details: Any) -> StepResult:
        return StepResult(self.name, self.title, status, reason, details)


def _f(x: float) -> str:
    return f"{x:.2f}" if math.isfinite(x) else "n/a"


def _full_grid_returns(ctx: ValidationContext) -> dict[tuple[Any, ...], tuple[dict[str, Any], pd.Series]]:
    """Run every grid combination once over IS+validation; windows are slices of these."""
    out = {}
    for params in ctx.grid():
        res = ctx.run(ctx.is_start, ctx.oos_end, params, kind="grid")
        out[tuple(sorted(params.items()))] = (params, daily_returns(res))
    return out


def _years(start: date, end: date) -> list[int]:
    return list(range(start.year, end.year + 1))


# --------------------------------------------------------------------------- 1
@register_validation_step("splits")
class Splits(ValidationStep):
    title = "Three-way split (in-sample / validation / lockbox)"

    def run(self, ctx: ValidationContext) -> StepResult:
        is_res = ctx.run(ctx.is_start, ctx.is_end, kind="in_sample")
        oos_res = ctx.run(ctx.oos_start, ctx.oos_end, kind="validation")
        lb = ctx.trials.lockbox_result(ctx.spec.name, ctx.version)
        lock = f"lockbox opened {lb['opened_at'][:10]}" if lb else "lockbox still sealed"
        return self.result(
            Status.INFO,
            f"IS Sharpe {_f(is_res.metrics.get('sharpe', 0))} ({ctx.is_start.year}-{ctx.is_end.year}), "
            f"validation Sharpe {_f(oos_res.metrics.get('sharpe', 0))} "
            f"({ctx.oos_start.year}-{ctx.oos_end.year}); {lock}",
            in_sample=is_res.metrics,
            validation=oos_res.metrics,
        )


# --------------------------------------------------------------------------- 2
@register_validation_step("walk_forward")
class WalkForward(ValidationStep):
    title = "Walk-forward optimization (rolling + anchored)"

    def run(self, ctx: ValidationContext) -> StepResult:
        grid = _full_grid_returns(ctx)
        if len(grid) < 2:
            return self.result(Status.SKIP, "strategy has no parameter grid to optimize")
        v = ctx.cfg.validation
        out: dict[str, Any] = {}
        ok = True
        reasons = []
        for mode in ("rolling", "anchored"):
            oos_parts, is_best, picks = [], [], []
            for y in _years(ctx.is_start, ctx.oos_end):
                test_start, test_end = date(y, 1, 1), date(y + v.wf_test_years - 1, 12, 31)
                if test_end > ctx.oos_end or y - v.wf_train_years < ctx.is_start.year:
                    continue
                if (y - ctx.is_start.year - v.wf_train_years) % v.wf_test_years:
                    continue
                tr_start = date(y - v.wf_train_years, 1, 1) if mode == "rolling" else ctx.is_start
                tr_end = date(y - 1, 12, 31)
                scored = [(sharpe(slice_returns(r, tr_start, tr_end)), p, r) for p, r in grid.values()]
                best_s, best_p, best_r = max(scored, key=lambda t: t[0])
                is_best.append(best_s)
                picks.append({"test": f"{test_start.year}", **{k: best_p[k] for k in ctx.grid_axes()}})
                oos_parts.append(slice_returns(best_r, test_start, test_end))
            if not oos_parts:
                return self.result(Status.SKIP, "not enough history for one train+test window")
            oos = pd.concat(oos_parts)
            oos_s, is_s = sharpe(oos), float(np.mean(is_best))
            eff = oos_s / is_s if is_s > 0 else float("nan")
            passed = oos_s > 0 and is_s > 0 and eff >= v.wf_min_efficiency
            ok &= passed
            reasons.append(f"{mode}: OOS Sharpe {_f(oos_s)} vs IS {_f(is_s)} (efficiency {_f(eff)})")
            out[mode] = {"oos_sharpe": oos_s, "is_sharpe": is_s, "efficiency": eff, "windows": picks}
        need = f"needs OOS > 0 and efficiency >= {v.wf_min_efficiency}"
        return self.result(Status.PASS if ok else Status.FAIL, "; ".join(reasons) + f" ({need})", **out)


# --------------------------------------------------------------------------- 3
@register_validation_step("purged_cv")
class PurgedCV(ValidationStep):
    title = "Purged + embargoed k-fold cross-validation"

    def run(self, ctx: ValidationContext) -> StepResult:
        grid = _full_grid_returns(ctx)
        if len(grid) < 2:
            return self.result(Status.SKIP, "strategy has no parameter grid to select from")
        v = ctx.cfg.validation
        idx = next(iter(grid.values()))[1].index
        n = len(idx)
        folds = np.array_split(np.arange(n), v.cv_folds)
        embargo = int(math.ceil(n * v.embargo_pct / 100))
        test_s, train_s = [], []
        for f in folds:
            lo, hi = f[0], f[-1]
            mask = np.ones(n, dtype=bool)
            mask[max(0, lo - v.purge_days) : min(n, hi + 1 + v.purge_days + embargo)] = False
            scored = [(sharpe(r.iloc[np.where(mask)[0]]), r) for _, r in grid.values()]
            best_s, best_r = max(scored, key=lambda t: t[0])
            train_s.append(best_s)
            test_s.append(sharpe(best_r.iloc[lo : hi + 1]))
        mt, mtr = float(np.mean(test_s)), float(np.mean(train_s))
        passed = mt > 0 and mtr > 0 and mt >= v.min_oos_is_sharpe_ratio * mtr
        return self.result(
            Status.PASS if passed else Status.FAIL,
            f"mean test-fold Sharpe {_f(mt)} vs train {_f(mtr)} over {v.cv_folds} folds "
            f"(purge {v.purge_days}d, embargo {v.embargo_pct}%); needs test > 0 and >= "
            f"{v.min_oos_is_sharpe_ratio:.0%} of train",
            fold_test_sharpes=test_s,
            fold_train_sharpes=train_s,
        )


# --------------------------------------------------------------------------- 4
@register_validation_step("param_stability")
class ParamStability(ValidationStep):
    title = "Parameter stability (plateau, not spike)"

    def run(self, ctx: ValidationContext) -> StepResult:
        axes = ctx.grid_axes()
        if not axes:
            return self.result(Status.SKIP, "strategy has no parameter grid")
        grid = _full_grid_returns(ctx)
        names = list(axes)[:2]
        # In-sample Sharpe for every combination (extra axes: best over them).
        table: dict[tuple[Any, ...], float] = {}
        for params, r in grid.values():
            k = tuple(params[n] for n in names)
            table[k] = max(table.get(k, -math.inf), sharpe(slice_returns(r, ctx.is_start, ctx.is_end)))
        shape = [len(axes[n]) for n in names]
        z = np.full(shape, np.nan)
        for k, s in table.items():
            z[tuple(axes[n].index(v) for n, v in zip(names, k, strict=True))] = s
        best_idx = np.unravel_index(np.nanargmax(z), z.shape)
        best = float(z[best_idx])
        neigh = []
        for d in range(len(shape)):
            for step in (-1, 1):
                j = list(best_idx)
                j[d] += step
                if 0 <= j[d] < shape[d]:
                    neigh.append(float(z[tuple(j)]))
        nmean = float(np.mean(neigh)) if neigh else float("nan")
        ratio = nmean / best if best > 0 else float("nan")
        passed = best > 0 and bool(neigh) and ratio >= ctx.cfg.validation.plateau_ratio
        art = _heatmap(ctx, names, axes, z)
        best_at = {n: axes[n][int(j)] for n, j in zip(names, best_idx, strict=True)}
        res = self.result(
            Status.PASS if passed else Status.FAIL,
            f"best IS Sharpe {_f(best)} at {best_at}; "
            f"neighbours average {_f(nmean)} ({_f(ratio)} of best, needs >= {ctx.cfg.validation.plateau_ratio})",
            axes={n: axes[n] for n in names},
            sharpe=z.tolist(),
        )
        res.artifacts.append(art)
        return res


def _heatmap(ctx: ValidationContext, names: list[str], axes: dict[str, list[Any]], z: np.ndarray) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 4))
    zz = z if z.ndim == 2 else z.reshape(1, -1)
    im = ax.imshow(zz, cmap="RdYlGn", aspect="auto", origin="lower")
    ax.set_xticks(range(zz.shape[1]))
    ax.set_xticklabels([str(v) for v in axes[names[-1]]])
    ax.set_xlabel(names[-1])
    if z.ndim == 2:
        ax.set_yticks(range(zz.shape[0]))
        ax.set_yticklabels([str(v) for v in axes[names[0]]])
        ax.set_ylabel(names[0])
    else:
        ax.set_yticks([])
    for (i, j), v in np.ndenumerate(zz):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="in-sample Sharpe")
    ax.set_title(f"{ctx.spec.name}: parameter stability")
    fig.tight_layout()
    path = ctx.out_dir / "param_stability.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path.name


# --------------------------------------------------------------------------- 5
@register_validation_step("deflated_sharpe")
class DeflatedSharpe(ValidationStep):
    title = "Deflated Sharpe ratio (multiple-testing correction)"

    def run(self, ctx: ValidationContext) -> StepResult:
        _full_grid_returns(ctx)  # make sure the grid trials are registered
        r = slice_returns(daily_returns(ctx.run(ctx.is_start, ctx.is_end, kind="in_sample")), ctx.is_start, ctx.is_end)
        n = max(1, ctx.trials.distinct_trials(ctx.spec.name))
        dsr, sr0 = deflated_sharpe(r, n, ctx.trials.trial_sharpes(ctx.spec.name, "grid"))
        need = ctx.cfg.validation.dsr_min
        return self.result(
            Status.PASS if dsr >= need else Status.FAIL,
            f"DSR {dsr:.3f} after {n} recorded variants (had to beat Sharpe {sr0 * math.sqrt(252):.2f} "
            f"annualized by luck alone); needs >= {need}",
            dsr=dsr,
            n_trials=n,
            sr0_annual=sr0 * math.sqrt(252),
        )


# --------------------------------------------------------------------------- 6
@register_validation_step("cross_market")
class CrossMarket(ValidationStep):
    title = "Cross-market out-of-sample"

    def run(self, ctx: ValidationContext) -> StepResult:
        markets = ctx.cross_markets()
        if not markets:
            return self.result(Status.SKIP, "no alternative markets defined for this strategy")
        rows: list[dict[str, Any]] = []
        wins = tested = 0
        for uni in markets:
            have = list(ctx.load(uni, ctx.is_start, ctx.oos_end))
            if not have:
                rows.append({"universe": ",".join(uni), "sharpe": None, "note": "no data"})
                continue
            res = ctx.run(ctx.is_start, ctx.oos_end, universe=have, kind="cross_market")
            s = res.metrics.get("sharpe", 0.0)
            tested += 1
            wins += s > 0
            rows.append({"universe": ",".join(have), "sharpe": s, "cagr": res.metrics.get("cagr")})
        if not tested:
            return self.result(Status.SKIP, "no data for any alternative market")
        pct = 100 * wins / tested
        need = ctx.cfg.validation.cross_market_min_pass_pct
        txt = ", ".join(f"{r['universe']} {_f(r['sharpe']) if r['sharpe'] is not None else 'n/a'}" for r in rows)
        return self.result(
            Status.PASS if pct >= need and wins > 0 else Status.FAIL,
            f"positive Sharpe on {wins}/{tested} other markets ({txt}); needs >= {need:.0f}%",
            markets=rows,
        )


# --------------------------------------------------------------------------- 7
@register_validation_step("monte_carlo")
class MonteCarlo(ValidationStep):
    title = "Monte Carlo (trade bootstrap + reshuffle)"

    def run(self, ctx: ValidationContext) -> StepResult:
        res = ctx.run(ctx.is_start, ctx.oos_end, kind="full")
        pnl = np.array([t.pnl for t in res.trades])
        if len(pnl) < 10:
            return self.result(Status.FAIL, f"only {len(pnl)} trades; too few to resample")
        start_eq = float(res.equity.iloc[0])
        rng = np.random.default_rng(12345)
        n = ctx.cfg.validation.mc_runs
        boot_tot, boot_dd, shuf_dd = [], [], []
        for _ in range(n):
            b = rng.choice(pnl, size=len(pnl), replace=True)
            path = start_eq + np.concatenate([[0.0], np.cumsum(b)])
            boot_tot.append(path[-1] / start_eq - 1)
            boot_dd.append(max_drawdown(np.maximum(path, 1e-9)))
            s = rng.permutation(pnl)
            shuf_dd.append(max_drawdown(np.maximum(start_eq + np.concatenate([[0.0], np.cumsum(s)]), 1e-9)))
        p5 = float(np.percentile(boot_tot, 5))
        med = float(np.median(boot_tot))
        dd95 = float(np.percentile(shuf_dd, 5))  # 5th pct of (negative) drawdowns = 95% worst case
        return self.result(
            Status.PASS if p5 > 0 else Status.FAIL,
            f"bootstrap total return: median {med:.1%}, 5th percentile {p5:.1%} (needs > 0); "
            f"95% worst reshuffled drawdown {dd95:.1%} vs actual {res.metrics.get('max_drawdown', 0):.1%}",
            runs=n,
            trades=len(pnl),
            total_return_p5=p5,
            total_return_median=med,
            drawdown_p95=dd95,
            bootstrap_drawdown_median=float(np.median(boot_dd)),
        )


# --------------------------------------------------------------------------- 8
@register_validation_step("stress")
class Stress(ValidationStep):
    title = "Stress: 2x costs and +1 bar execution delay"

    def run(self, ctx: ValidationContext) -> StepResult:
        v = ctx.cfg.validation
        cost = ctx.run(ctx.is_start, ctx.oos_end, cost_multiplier=v.stress_cost_multiplier, kind="stress_cost")
        delay = ctx.run(ctx.is_start, ctx.oos_end, delay=v.stress_delay_bars, kind="stress_delay")
        c, d = cost.metrics.get("total_return", -1.0), delay.metrics.get("total_return", -1.0)
        return self.result(
            Status.PASS if c > 0 and d > 0 else Status.FAIL,
            f"total return with {v.stress_cost_multiplier:g}x costs {c:.1%}, with +{v.stress_delay_bars} bar "
            f"delay {d:.1%} (both must stay > 0)",
            cost=cost.metrics,
            delay=delay.metrics,
        )


# --------------------------------------------------------------------------- 9
@register_validation_step("gates")
class Gates(ValidationStep):
    title = "Gates: trade count and OOS/IS Sharpe"

    def run(self, ctx: ValidationContext) -> StepResult:
        v = ctx.cfg.validation
        full = ctx.run(ctx.is_start, ctx.oos_end, kind="full")
        is_s = ctx.run(ctx.is_start, ctx.is_end, kind="in_sample").metrics.get("sharpe", 0.0)
        oos_s = ctx.run(ctx.oos_start, ctx.oos_end, kind="validation").metrics.get("sharpe", 0.0)
        trades = int(full.metrics.get("trades", 0))
        ratio = oos_s / is_s if is_s > 0 else float("nan")
        horizon = str(ctx.strategy_cls.meta.horizon)  # type: ignore[attr-defined]
        min_trades = v.min_trades_by_horizon.get(horizon, v.min_trades)
        ok_trades = trades >= min_trades
        ok_ratio = is_s > 0 and oos_s > 0 and ratio >= v.min_oos_is_sharpe_ratio
        return self.result(
            Status.PASS if ok_trades and ok_ratio else Status.FAIL,
            f"{trades} trades {ctx.is_start.year}-{ctx.oos_end.year} (needs >= {min_trades} for [{horizon}] "
            "strategies); "
            f"validation/IS Sharpe {_f(oos_s)}/{_f(is_s)} = {_f(ratio)} (needs >= {v.min_oos_is_sharpe_ratio})",
            trades=trades,
            oos_is_ratio=ratio,
        )


# --------------------------------------------------------------------------- 10
@register_validation_step("paper")
class Paper(ValidationStep):
    title = "Paper trading track record"

    def run(self, ctx: ValidationContext) -> StepResult:
        return self.result(
            Status.PENDING,
            f"needs {ctx.cfg.validation.paper_days} days of paper trading before live (tracked from Phase 5)",
        )
