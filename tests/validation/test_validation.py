from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from tradeplat.core.config import StrategySpecFull
from tradeplat.core.registry import register_validation_step
from tradeplat.validation.context import Status, StepResult
from tradeplat.validation.engine import LockboxError, Scorecard, make_context, open_lockbox, validate, write_scorecard
from tradeplat.validation.stats import deflated_sharpe, expected_max_sharpe, probabilistic_sharpe, sharpe
from tradeplat.validation.steps import ValidationStep
from tradeplat.validation.trials import strategy_version


@pytest.fixture
def vcfg(cfg):
    """Short periods + light settings so the full protocol runs in seconds."""
    cfg.backtest.in_sample.start, cfg.backtest.in_sample.end = date(2004, 1, 1), date(2009, 12, 31)
    cfg.backtest.validation.start, cfg.backtest.validation.end = date(2010, 1, 1), date(2011, 12, 31)
    cfg.backtest.lockbox.start, cfg.backtest.lockbox.end = date(2012, 1, 1), date(2012, 12, 31)
    v = cfg.validation
    v.wf_train_years, v.cv_folds, v.mc_runs = 2, 3, 100
    return cfg


# ---------------------------------------------------------------- stats
def test_sharpe_matches_definition():
    r = pd.Series(np.random.default_rng(1).normal(0.001, 0.01, 500))
    assert sharpe(r) == pytest.approx(r.mean() / r.std() * math.sqrt(252))
    assert sharpe(pd.Series([0.0, 0.0, 0.0])) == 0.0


def test_expected_max_sharpe_grows_with_trials():
    assert expected_max_sharpe(1, 0.01) == 0
    assert 0 < expected_max_sharpe(10, 0.01) < expected_max_sharpe(1000, 0.01)


def test_psr_is_half_at_benchmark_and_dsr_penalizes_trials():
    rng = np.random.default_rng(2)
    r = pd.Series(rng.normal(0.0005, 0.01, 2000))
    sr = sharpe(r, annualize=False)
    assert probabilistic_sharpe(r, sr) == pytest.approx(0.5, abs=1e-9)
    few, _ = deflated_sharpe(r, 2, [0.0, 0.02])
    many, sr0 = deflated_sharpe(r, 500, list(rng.normal(0, 0.02, 500)))
    assert many < few and sr0 > 0


# ---------------------------------------------------------------- registry / lockbox
def test_version_changes_with_params_and_universe():
    from tradeplat.strategies.mean_reversion.rsi2_pullback import RSI2Pullback

    a = strategy_version(RSI2Pullback, {"entry": 10}, ["SPY"])
    assert a == strategy_version(RSI2Pullback, {"entry": 10}, ["SPY"])
    assert a != strategy_version(RSI2Pullback, {"entry": 11}, ["SPY"])
    assert a != strategy_version(RSI2Pullback, {"entry": 10}, ["QQQ"])


def _passing_card(ctx) -> Scorecard:
    return Scorecard(ctx.spec.name, "t", ctx.version, {}, [], True, [StepResult("x", "x", Status.PASS, "ok")], "", 0.0)


def test_lockbox_needs_pass_and_opens_once(vcfg, tmp_path):
    ctx = make_context(vcfg, StrategySpecFull(name="buy_and_hold"), out_root=tmp_path)
    failing = Scorecard(
        "buy_and_hold", "t", ctx.version, {}, [], True, [StepResult("x", "x", Status.FAIL, "no")], "", 0.0
    )
    with pytest.raises(LockboxError, match="sealed"):
        open_lockbox(ctx, failing)
    res = open_lockbox(ctx, _passing_card(ctx), end=date(2012, 12, 31))
    assert res["start"] == "2012-01-01" and "sharpe" in res["metrics"]
    with pytest.raises(LockboxError, match="already opened"):
        open_lockbox(ctx, _passing_card(ctx))
    # a different version (new params) gets its own lockbox
    ctx2 = make_context(vcfg, StrategySpecFull(name="buy_and_hold", params={"rebalance": "never"}), out_root=tmp_path)
    assert ctx2.trials.lockbox_result("buy_and_hold", ctx2.version) is None


def test_trials_are_counted(vcfg, tmp_path):
    ctx = make_context(vcfg, StrategySpecFull(name="sixty_forty"), out_root=tmp_path)
    vcfg.validation.steps = ["deflated_sharpe"]
    validate(ctx)
    assert ctx.trials.distinct_trials("sixty_forty") == 5  # the 5-point grid


# ---------------------------------------------------------------- full protocol
def test_full_protocol_writes_scorecard(vcfg, tmp_path):
    ctx = make_context(vcfg, StrategySpecFull(name="ma_crossover", universe=["SPY", "QQQ", "XLK"]), out_root=tmp_path)
    sc = validate(ctx)
    names = [s.step for s in sc.steps]
    assert names == vcfg.validation.steps
    assert all(s.status in set(Status) and s.reason for s in sc.steps)
    assert sc.steps[-1].status == Status.PENDING  # paper
    wf = next(s for s in sc.steps if s.step == "walk_forward")
    assert {"rolling", "anchored"} <= set(wf.details)
    # windows: test years 2006..2011 with 2y train from 2004
    assert [w["test"] for w in wf.details["rolling"]["windows"]] == [str(y) for y in range(2006, 2012)]
    path = write_scorecard(sc, ctx.out_dir)
    text = path.read_text(encoding="utf-8")
    assert "Verdict" in text and "param_stability.png" in text
    assert (ctx.out_dir / "param_stability.png").exists()
    assert (tmp_path / "SUMMARY.md").exists()


def test_validation_period_uses_its_own_data(vcfg, tmp_path):
    ctx = make_context(vcfg, StrategySpecFull(name="buy_and_hold"), out_root=tmp_path)
    is_res = ctx.run(ctx.is_start, ctx.is_end)
    oos = ctx.run(ctx.oos_start, ctx.oos_end)
    assert oos.equity.index[0] >= pd.Timestamp("2010-01-01")
    assert oos.equity.std() > 0 and is_res.equity.std() > 0  # data actually covers both periods


@register_validation_step("_boom")
class Boom(ValidationStep):
    title = "crashes"

    def run(self, ctx):
        raise RuntimeError("bug")


def test_crashing_step_fails_not_passes(vcfg, tmp_path):
    vcfg.validation.steps = ["_boom"]
    ctx = make_context(vcfg, StrategySpecFull(name="buy_and_hold"), out_root=tmp_path)
    sc = validate(ctx)
    assert sc.verdict == "FAIL" and "crashed" in sc.steps[0].reason


def test_no_edge_strategy_fails_on_random_walk(vcfg, tmp_path):
    """Synthetic data is a random walk: a mean-reversion edge must not show up as a PASS."""
    ctx = make_context(vcfg, StrategySpecFull(name="rsi2_pullback"), out_root=tmp_path)
    assert validate(ctx).verdict == "FAIL"


def test_stress_cost_multiplier_changes_costs(vcfg, tmp_path):
    ctx = make_context(vcfg, StrategySpecFull(name="rsi2_pullback"), out_root=tmp_path)
    base = ctx.run(ctx.is_start, ctx.is_end)
    stressed = ctx.run(ctx.is_start, ctx.is_end, cost_multiplier=2.0)
    assert stressed.metrics["costs"] >= base.metrics["costs"]
    assert stressed.equity.iloc[-1] < base.equity.iloc[-1]


def test_cli_backtest_refuses_lockbox_dates(capsys):
    from tradeplat.cli import main

    assert main(["backtest", "buy_and_hold", "--start", "2019-01-01", "--end", "2022-01-01"]) == 1
    assert "lockbox" in capsys.readouterr().err


def test_trade_minimum_depends_on_horizon(vcfg, tmp_path):
    vcfg.validation.steps = ["gates"]
    vcfg.validation.min_trades = 10_000
    vcfg.validation.min_trades_by_horizon = {"P": 0}
    p = validate(make_context(vcfg, StrategySpecFull(name="faber_gtaa"), out_root=tmp_path))
    assert "needs >= 0 for [P]" in p.steps[0].reason
    s = validate(make_context(vcfg, StrategySpecFull(name="rsi2_pullback"), out_root=tmp_path))
    assert "needs >= 10000 for [S]" in s.steps[0].reason and s.verdict == "FAIL"
