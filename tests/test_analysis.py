from datetime import date

import numpy as np
import pandas as pd
import pytest

from market_radar.analysis import backtest as bt
from market_radar.analysis import volatility as vol
from market_radar.analysis import zones as zn
from market_radar.analysis.elliott import (
    abc_rules_ok,
    analyze,
    count_waves,
    impulse_rules_ok,
    needs_log,
)
from market_radar.analysis.levels import historical_levels, round_levels, yearly_levels
from market_radar.analysis.zigzag import Pivot, zigzag
from market_radar.data.prices import to_weekly


def frame_from(closes, start="2024-01-01"):
    idx = pd.date_range(start, periods=len(closes), freq="D", tz="UTC")
    closes = np.asarray(closes, dtype=float)
    return pd.DataFrame(
        {"open": closes, "high": closes, "low": closes, "close": closes, "volume": 0.0}, index=idx
    )


def pivots_from(prices, step_days=10):
    """Alternating pivots at the given prices, ``step_days`` apart."""
    base = pd.Timestamp("2025-01-01")
    out = []
    for i, price in enumerate(prices):
        kind = "H" if (i > 0 and price > prices[i - 1]) or (i == 0 and price > prices[1]) else "L"
        day = (base + pd.Timedelta(days=i * step_days)).date().isoformat()
        out.append(Pivot(idx=i * step_days, date=day, price=price, kind=kind))
    out[-1].confirmed = False
    return out


# ------------------------------------------------------------------ zigzag
def test_zigzag_finds_swings_on_real_prices():
    closes = [100, 110, 125, 118, 100, 95, 104, 120, 131, 127]
    pivots = zigzag(frame_from(closes), 15)
    assert [(p.price, p.kind) for p in pivots] == [(100, "L"), (125, "H"), (95, "L"), (131, "H")]
    assert [p.confirmed for p in pivots] == [True, True, True, False]


def test_zigzag_threshold_must_not_be_applied_to_log_values():
    closes = np.array([100, 150, 90, 160, 80, 170.0])
    real = zigzag(frame_from(closes), 20)
    assert len(real) == 6
    # The classic mistake: a 20 % threshold on log values finds (almost) nothing.
    assert len(zigzag(frame_from(np.log(closes)), 20)) < len(real)
    with pytest.raises(ValueError):
        zigzag(frame_from(np.log([0.5, 0.9, 0.4])), 20)  # negative "prices"


def test_zigzag_btc_cycle_pivots(btc):
    weekly = zigzag(to_weekly(btc), 30)
    by_month = {p.date[:7]: p for p in weekly}
    assert by_month["2021-11"].kind == "H" and 58000 < by_month["2021-11"].price < 61000
    assert by_month["2022-11"].kind == "L" and 14500 < by_month["2022-11"].price < 16500
    assert by_month["2025-10"].kind == "H" and by_month["2025-10"].price > 100000
    assert all(a.kind != b.kind for a, b in zip(weekly, weekly[1:], strict=False))
    assert len(zigzag(btc, 20)) > len(weekly)


# ----------------------------------------------------------------- elliott
def test_impulse_hard_rules():
    assert impulse_rules_ok([0, 10, 5, 25, 15, 30])
    assert not impulse_rules_ok([0, 10, -1, 25])  # wave 2 below start of wave 1
    assert not impulse_rules_ok([0, 10, 5, 25, 9, 30])  # wave 4 overlaps wave 1
    assert not impulse_rules_ok([0, 10, 5, 14, 11, 22])  # wave 3 is the shortest
    assert impulse_rules_ok([0, 10, 5, 25, 15, 30, 20])
    assert not impulse_rules_ok([0, 10, 5, 25, 15, 30, -5])


def test_abc_rules_and_expanded_flat():
    assert abc_rules_ok([0, 10, 4])
    assert not abc_rules_ok([0, 10, -1])  # B beyond the start: not valid without wave C
    assert abc_rules_ok([0, 10, -2, 12])  # expanded flat, B = 120 % of A
    assert not abc_rules_ok([0, 10, -6, 12])  # B = 160 % of A: too much


def test_needs_log():
    assert needs_log([100, 140]) and not needs_log([100, 120, 100])


def test_complete_impulse_gives_correction_levels():
    # 100 -> 120 (W1), 110 (W2, 50 %), 140 (W3 = 1.5 x W1), 132 (W4), 152 (W5 = W1), now 140
    counts = count_waves(pivots_from([100, 120, 110, 140, 132, 152, 140]))
    main = counts[0]
    assert main.pattern == "impulse" and main.direction == "up"
    assert main.running_wave == "Korrektur" and main.quality == "gut"
    assert not main.log_scale
    levels = {lv.name: lv.price for lv in main.retracements}
    assert levels["Korrektur 0,382 des Impulses"] == pytest.approx(152 - 0.382 * 52)
    assert levels["Korrektur 0,618 des Impulses"] == pytest.approx(152 - 0.618 * 52)
    assert main.invalidation == pytest.approx(152)


def test_wave5_targets_and_invalidation():
    main = count_waves(pivots_from([100, 120, 110, 140, 132, 137]))[0]
    assert main.pattern == "impulse" and main.running_wave == "5"
    targets = {lv.name: lv.price for lv in main.targets}
    assert targets["Welle 5 = W1"] == pytest.approx(152)
    assert targets["Welle 5 = 0,618 × (W1+W3)"] == pytest.approx(132 + 0.618 * 40)
    assert main.invalidation == pytest.approx(132)


def test_abc_c_running_targets_time_windows_and_log():
    # A: 100 -> 60 (-40 %, so log scale), B: back to 80, C running at 55
    pivots = pivots_from([100, 60, 80, 55], step_days=20)
    main = count_waves(pivots)[0]
    assert main.pattern == "abc" and main.direction == "down" and main.log_scale
    assert main.summary.startswith("Welle C läuft, C = ")
    targets = {lv.name: lv for lv in main.targets}
    # C = 1.0 x A in log space keeps the same percentage drop: 80 * 0.6 = 48
    assert targets["C = 1,000 × A"].price == pytest.approx(48.0)
    assert targets["C = 0,618 × A"].reached and not targets["C = 1,000 × A"].reached
    assert [lv.name[:8] for lv in main.targets] == [
        "C = 0,61",
        "C = 0,78",
        "C = 1,00",
        "C = 1,27",
        "C = 1,61",
    ]
    assert main.invalidation == pytest.approx(80)
    # Time windows: 0.618 / 1.0 / 1.618 x duration of A (20 days) from the end of B
    assert [w.date for w in main.time_windows] == ["2025-02-22", "2025-03-02", "2025-03-14"]


def test_weak_quality_when_b_retraces_less_than_25_percent():
    main = count_waves(pivots_from([100, 80, 83, 70]))[0]
    assert main.pattern == "abc" and main.quality == "schwach"
    assert any("weniger als 25 %" in note for note in main.notes)


def test_falls_back_to_abc_and_limits_to_three_counts():
    # The last leg breaks the wave-4 low and overlaps wave 1, so no impulse count
    # that includes the earlier pivots survives the hard rules.
    counts = count_waves(pivots_from([100, 120, 110, 118, 104, 112, 106]))
    assert counts and len(counts) <= 3
    assert counts[0].pattern == "abc"
    for count in counts:
        assert count.invalidation > 0 and 0 <= count.score <= 100


def test_three_point_impulse_is_not_preferred_over_abc_until_wave3_exceeds_wave1():
    short_third = count_waves(pivots_from([100, 120, 110, 118]))
    assert short_third[0].pattern == "abc"
    long_third = count_waves(pivots_from([100, 120, 110, 140]))
    assert long_third[0].pattern == "impulse" and long_third[0].running_wave == "3"


def test_btc_2021_2026_counts_are_consistent(btc):
    for timeframe, frame, pct in (("weekly", to_weekly(btc), 30), ("daily", btc, 20)):
        result = analyze(zigzag(frame, pct), timeframe, pct)
        assert result.counts, timeframe
        main = result.primary
        assert main.log_scale  # BTC legs are far beyond 30 %
        assert main.points[-1].date >= "2026-11"
        assert all(lv.price > 0 for lv in main.targets + main.retracements)
    weekly_main = analyze(zigzag(to_weekly(btc), 30), "weekly", 30).primary
    assert weekly_main.pattern == "abc" and weekly_main.direction == "down"
    assert weekly_main.invalidation == pytest.approx(77584.12, rel=1e-3)


# ------------------------------------------------------------------ levels
def test_historical_levels_btc(btc):
    weekly = to_weekly(btc)
    levels = historical_levels(btc, weekly, zigzag(weekly, 30), zigzag(btc, 20), 2.5)
    by_name = {lv.name: lv for lv in levels}
    ath = by_name["Allzeithoch"]
    assert ath.date == "2025-10-06" and ath.price == pytest.approx(107744.5, rel=1e-3)
    assert ath.close_price < ath.price  # close-based extreme is tracked separately
    assert by_name["Jahrestief 2022"].date.startswith("2022-11")
    assert "Jahreshoch 2026 (laufend)" in by_name and "200-Wochen-Linie" in by_name
    assert any(lv.kind == "cycle_low" and lv.date.startswith("2022-11") for lv in levels)
    assert any(lv.kind == "role_reversal" for lv in levels)
    price = btc["close"].iloc[-1]
    assert ath.distance_pct == pytest.approx((ath.price / price - 1) * 100)
    assert levels == sorted(levels, key=lambda lv: lv.price, reverse=True)


def test_yearly_and_round_levels(btc):
    years = {lv.name for lv in yearly_levels(btc, 5)}
    assert {"Jahreshoch 2022", "Jahrestief 2025", "Jahrestief 2026 (laufend)"} <= years
    rounds = [lv.price for lv in round_levels(48000)]
    assert 40000 in rounds and 50000 in rounds and all(lv % 5000 == 0 for lv in rounds)
    assert all(lv.weight < 1 for lv in round_levels(48000))


# ------------------------------------------------------------------- zones
def _cand(price, weight=2.0, name=None, source="hist"):
    return zn.Candidate(name=name or f"L{price}", price=price, weight=weight, source=source)


def test_build_zones_clusters_and_scores():
    cands = [
        _cand(100, 3), _cand(101, 2), _cand(102, 2, source="fib_weekly"),  # one zone, score 7
        _cand(120, 2), _cand(150, 0.5),  # single level; a lone round number is dropped
        _cand(80, 3), _cand(80.5, 3),
    ]  # fmt: skip
    zones = zn.build_zones(cands, price=110, tolerance_pct=2.5)
    assert [round(z.mid, 1) for z in zones] == [120.0, 101.0, 80.2]
    cluster = zones[1]
    assert cluster.score == 7 and cluster.strength == "stark" and len(cluster.levels) == 3
    assert cluster.side == "below" and cluster.distance_pct == pytest.approx((102 / 110 - 1) * 100)
    assert zones[0].side == "above" and zones[0].low < 120 < zones[0].high


def test_pick_buy_and_target_zones():
    cands = [
        _cand(p, w) for p, w in [(95, 3), (93, 8), (85, 4), (60, 9), (58, 3), (115, 3), (130, 3)]
    ]
    zones = zn.build_zones(cands, price=100, tolerance_pct=1.0)
    buys = zn.pick_buy_zones(zones, tolerance_pct=1.0)
    assert [z.label for z in buys] == ["1. Zone", "2. Zone", "Extremzone"]
    assert [round(z.mid) for z in buys] == [95, 93, 60]
    assert all(z.role == "buy" for z in buys)
    targets = zn.pick_target_zones(zones)
    assert [z.label for z in targets] == ["Ziel 1", "Ziel 2"] and round(targets[0].mid) == 115


def test_mark_changes():
    zones = zn.build_zones([_cand(100, 3), _cand(200, 3), _cand(300, 3)], 150, 1.0)
    previous = [{"mid": 300.0, "score": 3.0}, {"mid": 201.0, "score": 3.0}]
    zn.mark_changes(zones, previous, tolerance_pct=1.0)
    assert [z.change for z in zones] == ["unverändert", "angepasst", "neu"]


def test_btc_zone_report(cfg, btc, eurusd):
    cfg.positions["BTC-EUR"] = 0.5
    report = zn.analyze_instrument(cfg, cfg.instrument("BTC-EUR"), btc, fx=eurusd)
    assert report.currency == "EUR" and report.other_currency == "USD"
    assert report.price_other == pytest.approx(report.price * eurusd["close"].iloc[-1])
    assert set(report.elliott) == {"weekly", "daily"}
    assert [z.label for z in report.buy_zones] == ["1. Zone", "2. Zone", "Extremzone"]
    assert all(z.high <= report.price * 1.001 for z in report.buy_zones)
    assert report.buy_zones[0].mid > report.buy_zones[1].mid > report.buy_zones[2].mid
    assert report.target_zones and all(z.low > report.price for z in report.target_zones)
    first = report.buy_zones[0]
    assert first.position_value == pytest.approx(0.5 * first.mid)
    assert first.mid_other == pytest.approx(first.mid * report.fx_rate)
    assert report.invalidation == pytest.approx(report.buy_zones[-1].low)
    assert report.confirmation > report.price
    assert report.time_window and report.time_window[0] <= report.time_window[1]
    assert "Welle" in report.reading and report.entry_hint
    text = zn.format_report(report)
    assert "Kaufzonen" in text and "Keine Anlageberatung" in text and "Extremzone" in text
    # The stored JSON can be loaded again.
    assert zn.ZoneReport.model_validate(report.model_dump(mode="json")).price == report.price


def test_usd_base_currency_converts_series(cfg, btc, eurusd):
    cfg.base_currency = "USD"
    report = zn.analyze_instrument(cfg, cfg.instrument("BTC-EUR"), btc, fx=eurusd)
    assert report.currency == "USD" and report.other_currency == "EUR"
    assert report.price == pytest.approx(btc["close"].iloc[-1] * eurusd["close"].iloc[-1])
    assert report.price_other == pytest.approx(btc["close"].iloc[-1])


def test_index_report_has_trade_plan(cfg, gspc):
    report = zn.analyze_instrument(cfg, cfg.instrument("^GSPC"), gspc)
    plan = report.trade_plan
    assert plan is not None and plan.bias in ("long", "short", "abwarten")
    assert plan.zone_low < plan.zone_high
    assert report.currency == "USD" and report.corr_btc_30 is None
    assert "Tendenz" in zn.format_report(report)


def test_trade_plan_logic():
    # Correction 120 -> 100, rebound into the 61.8-78.6 % zone (112.4-115.7), then rejection.
    pivots = [
        Pivot(idx=0, date="2026-01-01", price=120, kind="H"),
        Pivot(idx=5, date="2026-01-06", price=100, kind="L"),
        Pivot(idx=8, date="2026-01-09", price=114, kind="H", confirmed=False),
    ]
    days = pd.date_range("2026-01-08", periods=3, freq="D", tz="UTC")
    rejected = pd.DataFrame(
        {"open": [108, 112, 113], "high": [111, 114, 113.5], "low": [107, 110.5, 108],
         "close": [110, 113, 109], "volume": 0.0}, index=days,
    )  # fmt: skip
    plan = zn.build_trade_plan(rejected, pivots)
    assert plan.bias == "short" and plan.stop_short == 120
    assert plan.zone_low == pytest.approx(112.36) and plan.zone_high == pytest.approx(115.72)
    waiting = rejected.copy()
    waiting.iloc[-1, waiting.columns.get_loc("close")] = 112
    assert zn.build_trade_plan(waiting, pivots).bias == "abwarten"
    breakout = rejected.copy()
    breakout.iloc[-1, breakout.columns.get_loc("close")] = 121
    assert zn.build_trade_plan(breakout, pivots).bias == "long"


def test_manual_zone_is_included(cfg, gspc):
    from market_radar.config import ManualZone

    cfg.manual_zones.append(ManualZone(symbol="^GSPC", low=7000, high=7050, note="my level"))
    report = zn.analyze_instrument(cfg, cfg.instrument("^GSPC"), gspc)
    manual = [z for z in report.zones if z.manual]
    assert len(manual) == 1 and manual[0].side == "below" and "my level" in manual[0].description


# -------------------------------------------------------------- volatility
def test_vix_rule_of_thumb_and_atr(gspc, vix):
    assert vol.expected_daily_move_pct(16) == pytest.approx(1.0)
    assert vol.expected_daily_move_pct(vix["close"].iloc[-1]) == pytest.approx(20.9 / 16, rel=0.01)
    flat = frame_from([100] * 30)
    flat["high"], flat["low"] = 102.0, 98.0
    assert vol.latest_atr(flat)[0] == pytest.approx(4.0)
    value, percent = vol.latest_atr(gspc)
    assert 0.3 < percent < 5 and value > 0
    assert vol.latest_atr(flat.head(5)) is None


def test_correlation(btc, gspc):
    assert vol.correlation(btc, btc, 30) == pytest.approx(1.0)
    value = vol.correlation(btc, gspc, 90)
    assert value is not None and -1 <= value <= 1


# ---------------------------------------------------------------- backtest
def test_day_moves_same_and_next_day():
    days = pd.date_range("2026-01-05", periods=5, freq="D", tz="UTC")  # Mon..Fri
    frame = pd.DataFrame(
        {"open": 100.0, "high": [101, 103, 106, 104, 105], "low": [99, 100, 101, 100, 102],
         "close": [100, 102, 104, 101, 104], "volume": 0.0}, index=days,
    )  # fmt: skip
    same = bt.day_moves(frame, [date(2026, 1, 6)], next_day=False)[0]
    assert same.date == "2026-01-06"
    assert same.range_pct == pytest.approx(3.0) and same.change_pct == pytest.approx(2.0)
    nxt = bt.day_moves(frame, [date(2026, 1, 6)], next_day=True)[0]
    assert nxt.date == "2026-01-07" and nxt.range_pct == pytest.approx(5 / 102 * 100)
    assert bt.day_moves(frame, [date(2026, 1, 5)], next_day=False) == []  # no previous close


def test_backtest_fomc_uses_next_day_for_europe(cfg, store, gspc, gdaxi, btc):
    store.save_prices("^GSPC", "1d", gspc)
    store.save_prices("^GDAXI", "1d", gdaxi)
    store.save_prices("BTC-EUR", "1d", btc)
    today = date(2026, 12, 3)
    result = bt.run_backtest(cfg, store, "fomc", today=today)
    rows = {r.symbol: r for r in result.rows}
    assert result.n_events == 16 and rows["^GSPC"].n == 16
    assert rows["^GDAXI"].next_day and not rows["^GSPC"].next_day and not rows["BTC-EUR"].next_day
    assert rows["^GDAXI"].recent[-1].date == "2026-10-29"  # day after the 28 Oct decision
    assert rows["^GSPC"].recent[-1].date == "2026-10-28"
    spx = rows["^GSPC"]
    assert spx.max_range_pct >= spx.median_range_pct > 0
    assert spx.normal_median_range_pct > 0 and spx.range_ratio == pytest.approx(
        spx.median_range_pct / spx.normal_median_range_pct
    )
    assert rows["ETH-EUR"].n == 0  # no prices stored: reported, not fatal
    # Cached for the day: a second call returns the stored result without recomputing.
    store.save_prices("^GSPC", "1d", gspc.head(10))
    assert bt.run_backtest(cfg, store, "fomc", today=today).rows[1].n == 16
    assert "Fed-Zinsentscheid" in bt.format_backtest(result)
    with pytest.raises(ValueError):
        bt.run_backtest(cfg, store, "nope")


def test_pipeline_compute_zones_and_change_markers(cfg, store, btc, gspc, eurusd):
    from market_radar import pipeline

    store.save_prices("EURUSD=X", "1d", eurusd)
    store.save_prices("BTC-EUR", "1d", btc.iloc[:-1])
    store.save_prices("^GSPC", "1d", gspc)
    first = pipeline.compute_zones(cfg, store)
    assert {"BTC-EUR", "^GSPC", "EURUSD=X"} == set(first)
    assert all(z.change == "" for z in first["BTC-EUR"].buy_zones)  # no previous day yet
    store.save_prices("BTC-EUR", "1d", btc)
    second = pipeline.compute_zones(cfg, store, symbols=["BTC-EUR"])["BTC-EUR"]
    assert second.date == "2026-12-03"
    assert all(z.change in ("neu", "angepasst", "unverändert") for z in second.buy_zones)
    assert pipeline.load_zone_reports(cfg, store)["BTC-EUR"].date == "2026-12-03"
