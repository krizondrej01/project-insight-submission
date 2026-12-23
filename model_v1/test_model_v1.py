"""
=============================================================================
AUTOMATICKÁ VERIFIKAČNÍ SADA TESTŮ — model_v1 (14 kontrol + benchmark rychlosti)
=============================================================================
Bakalářská práce: Analýza citlivosti SCR – Ondřej Kříž, IES FSV UK 2026/27
Spuštění:
    python model_v1/test_model_v1.py

Co všech 14 testů automaticky ověřuje:
   1. Smith–Wilson křivka: přesné proložení likvidních bodů (< 1e-12), konvergence
      k UFR = 3,45 % v 80Y, fixní VA před extrapolací a přefitování twist šoku.
   2. Úrokové šoky EU 2015/35 (čl. 166/167): min. +100 bps UP a nulové dno DOWN.
   3. Spreadové tabulky (čl. 176(3) a 180(1)–(2)): přesné hodnoty a spojitost pásem.
   4. Pojistná matematika: Thieleho rovnice a analytická vs. numerická ModD.
   5. Dynamická CoC Risk Margin (2015 vs. 2027 vs. nízké sazby), fixní RM dle
      čl. 83(1)(a) a bezesstavovost (nulová mutace vstupních objektů).
   6. Spojitá durace aktiv [1, 30] let, přesná DV01 imunizace a Paradox imunizace.
   7. Fixní VA při šoku (čl. 77d), oficiální CZK LLP = 15 let a Barbell kalibrace.
   8. ECB PCA (ortonormalita, 99,23 % rozptylu), předřešená Smith–Wilson matice
      proti přesnému výpočtu (< 1e-10) a běh všech 4 krizových scénářů.
   9. Strukturní kalibrace: shoda okrajových šoků 10Y sazby a 5Y spreadů na EU 2015/35.
  10. Revize 2027: posunutý úrokový přístup v nízkých sazbách (0,25 %) -> záporné sazby.
  11. Integrita `surface_3d_data.json` (5 250 bodů, žádné NaN/Inf).
  12. Integrita 6vrstvého balíčku `surface_3d_bundle.json` a validace 600 mikro-portfolií.
  13. 20letá data ECB+FRED (240 měsíců), MLE Student-t (PD matice, konečné nu)
      a shoda s neparametrickým Block Bootstrapem.
  14. Offline 3D webová aplikace (`plotly.min.js` + 6 živých HTTP 200 endpointů).
  + Benchmark rychlosti (1 000 volání `evaluate_portfolio()`).
=============================================================================
"""

import copy
import json
import os
import time
import numpy as np

from m1_portfolio import LIABILITIES, ASSETS, Bond, make_baseline_liability
from m2_valuation import (
    FlatYieldCurve,
    SmithWilsonCurve,
    czk_rfr_curve,
    LiabilityValuation,
    AssetValuation,
    compute_tariff_premium,
    compute_technical_reserve,
    compute_risk_margin,
    build_composite_portfolio,
    _qx,
)
from m3_scr import (
    spread_stress_factor,
    scr_interest_rate,
    scr_spread,
    evaluate_portfolio,
    SPREAD_CORP_TABLE,
    RATING_TO_CQS,
)
from m4_economic_benchmark import (
    BenchmarkConfig,
    EconomicBenchmark,
    compute_yield_curve_pca,
    fetch_ecb_fred_joint_data,
    fit_multivariate_student_t_mle,
    run_crisis_replays,
)
from export_3d_surface import (
    DEFAULT_SURFACE_PATH,
    DEFAULT_BUNDLE_PATH,
    SLICE_SPECS,
)
from validate_composite_abstraction import DEFAULT_VALIDATION_PATH


def test_smith_wilson():
    sw = SmithWilsonCurve()

    # Přesné proložení na všech likvidních splatnostech
    r_fit = sw.spot_rate(sw.liquid_tenors)
    max_err = float(np.max(np.abs(r_fit - sw.liquid_rates)))
    assert max_err < 1e-12, f"Smith-Wilson fit error too large: {max_err}"

    # Shoda skalárního a vektorového vyhodnocení
    for t in [0.5, 1.0, 7.5, 15.0, 20.0, 45.0, 80.0]:
        assert abs(sw.discount_factor(t) - float(sw.discount_factor(np.array([t]))[0])) < 1e-15
        assert abs(sw.spot_rate(t) - float(sw.spot_rate(np.array([t]))[0])) < 1e-15

    # Konvergence forwardové sazby k UFR = 3,45 % v čase t = 80 let
    fwd_80 = sw.forward_rate(80.0, 1.0)
    assert abs(fwd_80 - sw.ufr) < 5e-5, f"80Y forward {fwd_80:.6f} did not converge to UFR {sw.ufr}"

    # Přičtení Volatility Adjustment (VA) před extrapolací Smith–Wilson
    sw_va = SmithWilsonCurve(va_bps=25.0)
    r_va_fit = sw_va.spot_rate(sw_va.liquid_tenors)
    assert np.max(np.abs(r_va_fit - (sw.liquid_rates + 0.0025))) < 1e-12
    assert abs(sw_va.forward_rate(80.0, 1.0) - sw.ufr) < 5e-5  # nadále konverguje k UFR

    # Přefitování likvidních sazeb (skalární i vektorový Twist šok)
    twist = np.array([-50, -40, -30, -10, 0, +15, +30, +45], dtype=float)
    sw_tw = sw.shift_liquid_rates(twist)
    assert np.max(np.abs(sw_tw.spot_rate(sw.liquid_tenors) - (sw.liquid_rates + twist / 10_000.0))) < 1e-12
    assert abs(sw_tw.forward_rate(80.0, 1.0) - sw.ufr) < 1e-4

    print(f"[PASS] Smith-Wilson: max liquid err={max_err:.2e}, fwd(80Y)={fwd_80:.6%} (UFR={sw.ufr:.4%})")


def test_eiopa_ir_shocks():
    # Kladné úrokové sazby
    sw = SmithWilsonCurve()
    up = sw.shock_eiopa_up()
    dn = sw.shock_eiopa_down()

    # Kontrola čl. 166(1)/(2) v bodech 1Y (70 %), 10Y (42 %), 20Y (26 %), 55Y (interpolace 23 %), 95Y (20 %)
    r10 = sw.spot_rate(10.0)
    assert abs(up.spot_rate(10.0) - (r10 + max(r10 * 0.42, 0.01))) < 1e-14
    assert abs(dn.spot_rate(10.0) - (r10 * (1.0 - 0.31))) < 1e-14
    r55 = sw.spot_rate(55.0)
    s_up_55 = 0.26 + (0.20 - 0.26) * (55.0 - 20.0) / (90.0 - 20.0)  # 0.23
    assert abs(up.spot_rate(55.0) - (r55 + max(r55 * s_up_55, 0.01))) < 1e-14

    # Nízká kladná sazba -> zabere minimální +100 bps pojistka UP dle čl. 166(2)
    low = FlatYieldCurve(rate=0.005)
    assert abs(low.shock_eiopa_up().spot_rate(10.0) - 0.015) < 1e-14  # 0,5 % * 42 % = 21 bps < 100 bps -> +100 bps
    assert abs(low.shock_eiopa_down().spot_rate(10.0) - 0.005 * (1.0 - 0.31)) < 1e-14

    # Záporná sazba -> +100 bps UP dle čl. 166(2), ale NULOVÝ pokles DOWN dle čl. 167(2)
    neg = FlatYieldCurve(rate=-0.004)
    assert abs(neg.shock_eiopa_up().spot_rate(10.0) - 0.006) < 1e-14
    assert abs(neg.shock_eiopa_down().spot_rate(10.0) - (-0.004)) < 1e-14

    print("[PASS] EU 2015/35 Art. 166/167 shocks (+100 bps UP floor & negative-rate DOWN floor)")


def test_spread_tables_continuity():
    # Minimální durace 1,0 rok dle čl. 176(2)
    assert abs(spread_stress_factor("CORP", "A", 0.3) - 0.014) < 1e-14
    assert abs(spread_stress_factor("GOVT", "AA", 15.0) - 0.0) < 1e-14

    # Kryté dluhopisy dle čl. 180(1)
    assert abs(spread_stress_factor("COVERED", "AAA", 5.0) - 0.035) < 1e-14
    assert abs(spread_stress_factor("COVERED", "AAA", 5.0 + 1e-9) - 0.035) < 1e-8
    assert abs(spread_stress_factor("COVERED", "AA", 5.0) - 0.045) < 1e-14
    assert abs(spread_stress_factor("COVERED", "AA", 10.0) - 0.070) < 1e-14
    # Kryté dluhopisy s CQS >= 2 padají do běžné korporátní tabulky čl. 176(3)
    assert abs(spread_stress_factor("COVERED", "A", 8.0) - spread_stress_factor("CORP", "A", 8.0)) < 1e-14

    # Kontrola spojitosti na hranicích pásem 5, 10, 15, 20 let pro všechny CQS 0..6
    eps = 1e-9
    for rating, cqs in RATING_TO_CQS.items():
        for bnd in (5.0, 10.0, 15.0, 20.0):
            left = spread_stress_factor("CORP", rating, bnd)
            right = spread_stress_factor("CORP", rating, bnd + eps)
            diff = right - left
            if cqs == 1 and bnd == 10.0:
                # Zdokumentovaná drobnost Úředního věstníku EU: CQS 1 má 8,5 % zleva vs. a_{10-15} = 8,4 % zprava
                assert abs(left - 0.085) < 1e-12 and abs(right - 0.084) < 1e-8
            else:
                assert abs(diff) < 1e-7, f"Discontinuity for {rating} (CQS {cqs}) at dur={bnd}: {left} vs {right}"

    # Ověření konkrétních zákonných hodnot přímo proti CELEX 32015R0035
    assert abs(spread_stress_factor("CORP", "A", 5.0) - 0.070) < 1e-14
    assert abs(spread_stress_factor("CORP", "A", 10.0) - 0.105) < 1e-14
    assert abs(spread_stress_factor("CORP", "AA", 15.0) - 0.109) < 1e-14
    assert abs(spread_stress_factor("CORP", "AA", 20.0) - 0.134) < 1e-14
    assert abs(spread_stress_factor("CORP", "BB", 20.0) - 0.465) < 1e-14
    assert abs(spread_stress_factor("CORP", "BB", 20.0 + eps) - 0.465) < 1e-8

    print("[PASS] EU 2015/35 Art. 176(3) & Art. 180(1)-(2) spread tables & boundary continuity")


def test_thiele_and_duration():
    L = LIABILITIES[0]
    x0 = L.age - L.elapsed_years
    N = L.elapsed_years + L.remaining_term
    p_net = compute_tariff_premium(L)["net_premium"]
    V = [compute_technical_reserve(L, s) for s in range(N + 1)]
    err = max(
        abs((V[s - 1] + p_net) * (1.0 + L.tmr) - (_qx(x0 + s - 1) * L.sum_assured + (1.0 - _qx(x0 + s - 1)) * V[s]))
        for s in range(1, N + 1)
    )
    assert err < 1e-9 and abs(V[0]) < 1e-12 and abs(V[N] - L.sum_assured) < 1e-12

    # Analytická modifikovaná durace pasiv vs. numerický paralelní posun +/- 1 bp na Smith–Wilson
    sw = SmithWilsonCurve()
    res_base = LiabilityValuation(sw).value(L)
    bel_up = LiabilityValuation(sw.shift_parallel(+1.0)).value(L, include_schedule=False)["bel"]
    bel_dn = LiabilityValuation(sw.shift_parallel(-1.0)).value(L, include_schedule=False)["bel"]
    num_mod_dur = -(bel_up - bel_dn) / (2.0 * res_base["bel"] * 1e-4)
    diff = abs(num_mod_dur - res_base["mod_duration"])
    assert diff < 0.01, f"Liability ModD mismatch: analytic={res_base['mod_duration']:.4f}, numeric={num_mod_dur:.4f}"

    # Analytická modifikovaná durace aktiv vs. numerický posun +/- 1 bp (celé, necelé i zero dluhopisy)
    av = AssetValuation(sw)
    for b in [ASSETS[3], Bond("Frac 7.4Y", "CORP", "A", 10_000.0, 0.04, 7.4, 100.0, 0.0065),
              Bond("Zero 16.3Y", "GOVT", "AA", 10_000.0, 0.0, 16.3, 55.0, 0.0)]:
        m = av.bond_metrics(b)
        p_up = AssetValuation(sw.shift_parallel(+1.0)).price_bond(b)
        p_dn = AssetValuation(sw.shift_parallel(-1.0)).price_bond(b)
        num_d = -(p_up - p_dn) / (2.0 * m["mv"] * 1e-4)
        assert abs(num_d - m["mod_duration"]) < 1e-3, f"Bond {b.name}: {num_d} vs {m['mod_duration']}"

    print(f"[PASS] Thiele (max err={err:.2e}) & exact Smith-Wilson ModD (diff={diff:.5f} yr)")


def test_risk_margin_and_statelessness():
    sw = SmithWilsonCurve()
    sw_low = sw.shift_liquid_rates(-250.0)  # prostředí nízkých sazeb

    res_base = LiabilityValuation(sw).value(LIABILITIES[0], include_schedule=False)
    res_low = LiabilityValuation(sw_low).value(LIABILITIES[0], include_schedule=False)

    rm_cur = compute_risk_margin(res_base["bel_runoff"], sw, rm_regime="sii_current")
    rm_rev = compute_risk_margin(res_base["bel_runoff"], sw, rm_regime="sii_review")
    rm_low = compute_risk_margin(res_low["bel_runoff"], sw_low, rm_regime="sii_current")

    assert rm_rev < rm_cur, "SII Review (4.75%, lam=0.975) must release RM vs Current (6%, lam=1.0)"
    assert rm_low > rm_cur, "Dynamic CoC RM must rise procyclically in a lower-rate regime"

    # Kontrola čl. 83(1)(a): změna fixní Risk Margin posune OF_base, OF_up, OF_down stejně -> SCR_ir se nemění
    ir_rm1 = scr_interest_rate(sw, LIABILITIES, ASSETS, risk_margin=rm_cur)
    ir_rm2 = scr_interest_rate(sw, LIABILITIES, ASSETS, risk_margin=rm_rev)
    assert abs(ir_rm1["scr_ir"] - ir_rm2["scr_ir"]) < 1e-10

    # Kontrola nulové mutace vstupních objektů ASSETS a LIABILITIES
    assets_copy = copy.deepcopy(ASSETS)
    liabs_copy = copy.deepcopy(LIABILITIES)
    _ = scr_spread(assets_copy, sw)
    _ = scr_interest_rate(sw, liabs_copy, assets_copy)
    for orig, after in zip(ASSETS, assets_copy):
        assert orig == after, f"Bond mutated: {orig} != {after}"
    for orig, after in zip(LIABILITIES, liabs_copy):
        assert orig == after, f"Liability mutated: {orig} != {after}"

    print(f"[PASS] CoC RM (cur={rm_cur:,.1f}, rev={rm_rev:,.1f}, low-rate={rm_low:,.1f}) & Art. 83 + statelessness")


def test_continuous_assets_dv01_and_paradox():
    sw = SmithWilsonCurve()

    # Monotonie a přesné zacílení MV i ModD v celém rozsahu [1,0; 30,0] let
    targets = np.linspace(1.0, 30.0, 30)
    achieved = []
    av = AssetValuation(sw)
    for d in targets:
        bonds = build_composite_portfolio(float(d), 0.40, 120_000.0, sw, corp_rating="A")
        pm = av.portfolio_metrics(bonds)
        assert abs(pm["mv"] - 120_000.0) < 1e-8
        assert abs(pm["mod_duration"] - d) < 1e-9
        achieved.append(pm["mod_duration"])
    assert np.all(np.diff(achieved) > 0.0), "Asset ModD must be strictly monotonic"

    # Kontrola DV01 imunizace: při dv01_gap = 0 dá paralelní posun +/- 1 bp změnu OF ~ 0
    probe = evaluate_portfolio(10.0, 0.50, 0.040, sw, corp_rating="BBB")
    d_imm = (probe["bel"] / probe["asset_mv"]) * probe["mod_dur_l"]
    e_imm = evaluate_portfolio(d_imm, 0.50, 0.040, sw, corp_rating="BBB")
    assert abs(e_imm["dv01_gap"]) < 1e-7
    assert abs(e_imm["leverage_adjusted_dgap"]) < 1e-9

    liab = make_baseline_liability(tmr=0.040)
    bonds_imm = build_composite_portfolio(d_imm, 0.50, e_imm["asset_mv"], sw, corp_rating="BBB")
    for bps in (-1.0, +1.0):
        c_sh = sw.shift_parallel(bps)
        bel_sh = LiabilityValuation(c_sh).value(liab, include_schedule=False)["bel"]
        a_sh = AssetValuation(c_sh).portfolio_value(bonds_imm)
        d_of = (a_sh - (bel_sh + e_imm["risk_margin"])) - e_imm["own_funds"]
        assert abs(d_of) < 0.05, f"At DV01=0, {bps:+.1f}bp shift produced large dOF={d_of:.4f}"

    # Paradox imunizace (H1): při corp_weight > 0 je SCR_market nižší při záporném nesouladu než při imunizaci
    e_neg_bbb = evaluate_portfolio(d_imm - 2.0, 0.50, 0.040, sw, corp_rating="BBB")
    assert e_neg_bbb["leverage_adjusted_dgap"] < 0.0
    assert e_neg_bbb["scr_market"] < e_imm["scr_market"], (
        f"Expected Immunization Paradox (BBB): {e_neg_bbb['scr_market']} < {e_imm['scr_market']}"
    )

    e_imm_a = evaluate_portfolio(d_imm, 0.50, 0.040, sw, corp_rating="A")
    e_neg_a = evaluate_portfolio(d_imm - 0.8, 0.50, 0.040, sw, corp_rating="A")
    assert e_neg_a["scr_market"] < e_imm_a["scr_market"], (
        f"Expected Immunization Paradox (A): {e_neg_a['scr_market']} < {e_imm_a['scr_market']}"
    )

    print(
        f"[PASS] DV01 Immunization (D_A*={d_imm:.2f}Y) & Immunization Paradox "
        f"(BBB SCR_mkt: {e_imm['scr_market']:,.1f} at gap=0 -> {e_neg_bbb['scr_market']:,.1f} at gap=-2Y)"
    )


def test_va_after_shock_and_czk_llp15():
    # 1. Čl. 77d + čl. 166/167: přirážka VA se na likvidních splatnostech NESMÍ šokovat
    c_no = SmithWilsonCurve(va_bps=0.0)
    c_va = SmithWilsonCurve(va_bps=25.0)
    up_no, dn_no = c_no.shock_eiopa_up(), c_no.shock_eiopa_down()
    up_va, dn_va = c_va.shock_eiopa_up(), c_va.shock_eiopa_down()

    for t in c_no.liquid_tenors:
        diff_base = (c_va.spot_rate(t) - c_no.spot_rate(t)) * 10_000.0
        diff_up = (up_va.spot_rate(t) - up_no.spot_rate(t)) * 10_000.0
        diff_dn = (dn_va.spot_rate(t) - dn_no.spot_rate(t)) * 10_000.0
        assert abs(diff_base - 25.0) < 1e-8, f"Base VA mismatch at {t}Y: {diff_base}"
        assert abs(diff_up - 25.0) < 1e-8, f"UP shock altered VA at {t}Y: {diff_up}"
        assert abs(diff_dn - 25.0) < 1e-8, f"DOWN shock altered VA at {t}Y: {diff_dn}"

    # 2. Oficiální CZK křivka (LLP = 15 let): přesný fit a konvergence k UFR
    c15 = czk_rfr_curve(llp=15)
    assert c15.llp == 15.0 and len(c15.liquid_tenors) == 8
    err15 = float(np.max(np.abs(c15.spot_rate(c15.liquid_tenors) - c15.liquid_rates)))
    fwd80 = c15.forward_rate(80.0, 1.0)
    assert err15 < 1e-12, f"CZK LLP=15 fit error {err15}"
    assert abs(fwd80 - c15.ufr) < 5e-5, f"CZK LLP=15 80Y fwd {fwd80} vs UFR {c15.ufr}"

    # 3. Struktura Barbell: přesná MV a cílová durace v celém rozsahu [2,0; 24,0] let
    av = AssetValuation(c_no)
    for d in (2.0, 6.0, 15.28, 24.0):
        bb = build_composite_portfolio(d, 0.50, 120_000.0, c_no, corp_rating="BBB", structure="barbell")
        pm = av.portfolio_metrics(bb)
        assert len(bb) == 4
        assert abs(pm["mv"] - 120_000.0) < 1e-8
        assert abs(pm["mod_duration"] - d) < 1e-9

    print(f"[PASS] Art. 77d fixed-VA shock, CZK LLP=15 (err={err15:.2e}, fwd80={fwd80:.5%}), & Barbell")


def test_pca_and_presolved_sw_matrix():
    sw = SmithWilsonCurve()
    pca = compute_yield_curve_pca()
    L = np.asarray(pca["loadings"], dtype=float)

    # Ortonormalita vlastních vektorů PCA: L.T @ L == I_3
    ortho_err = float(np.max(np.abs(L.T @ L - np.eye(3))))
    assert ortho_err < 1e-12, f"PCA loadings not orthonormal: max err={ortho_err}"
    assert pca["explained_variance_cum3"] > 0.98, f"Top 3 PCs explain only {pca['explained_variance_cum3']:.4%}"
    assert L[:, 0].mean() > 0.0 and (L[-1, 1] - L[0, 1]) > 0.0

    # Ověření, že předřešená Smith–Wilson matice sedí na přesný jednotlivý výpočet (< 1e-10)
    bench = EconomicBenchmark(sw, pca=pca)
    rng = np.random.default_rng(123)
    check_ids = rng.choice(bench.config.n_sim, size=10, replace=False)
    eval_tenors = np.array([1.0, 4.5, 10.0, 15.0, 20.0, 32.7], dtype=float)
    P_mat = bench.sw_full.discount_factors(eval_tenors)  # (K, N_sim)

    liab = make_baseline_liability(tmr=0.040)
    bel_vec = bench.sw_full.liability_bel_vector(liab)

    max_df_err = 0.0
    max_bel_err = 0.0
    for idx in check_ids:
        # Přesná replika likvidního šoku použitého uvnitř _PreSolvedSmithWilsonScenarios
        r_scen = np.maximum(sw.liquid_rates + sw.va + bench.dR_liq_full[idx], -0.025)
        c_single = SmithWilsonCurve(
            liquid_tenors=sw.liquid_tenors,
            liquid_rates=r_scen - sw.va,
            ufr=sw.ufr,
            alpha=sw.alpha,
            va_bps=sw.va_bps,
        )
        df_single = c_single.discount_factor(eval_tenors)
        max_df_err = max(max_df_err, float(np.max(np.abs(P_mat[:, idx] - df_single))))

        bel_single = LiabilityValuation(c_single).value(liab, include_schedule=False)["bel"]
        max_bel_err = max(max_bel_err, abs(float(bel_vec[idx]) - bel_single))

    assert max_df_err < 1e-10, f"Pre-solved SW df mismatch: {max_df_err}"
    assert max_bel_err < 1e-7, f"Pre-solved SW BEL mismatch: {max_bel_err}"

    # Ověření bezchybného běhu všech 4 krizových scénářů
    cr = run_crisis_replays(15.28, 0.50, 0.040, sw, pca=pca, corp_rating="BBB")
    for k in ("GFC_2008_FlightToQuality", "Inflation_2022_Stagflation",
              "PCA_Bear_Steepener_Twist", "Low_Rate_Trap_2020"):
        assert k in cr and np.isfinite(cr[k]["loss_kczk"])

    print(
        f"[PASS] ECB PCA (ortho={ortho_err:.1e}, cum3={pca['explained_variance_cum3']:.2%}) & "
        f"Pre-solved SW matrix (df_err={max_df_err:.2e}, bel_err={max_bel_err:.2e})"
    )


def test_surface_json_integrity():
    assert os.path.exists(DEFAULT_SURFACE_PATH), f"Missing {DEFAULT_SURFACE_PATH}; run export_3d_surface.py first"
    size_mb = os.path.getsize(DEFAULT_SURFACE_PATH) / (1024 * 1024)
    assert size_mb < 5.0, f"surface_3d_data.json too large: {size_mb:.2f} MB"

    with open(DEFAULT_SURFACE_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    meta = data["metadata"]
    n_pts = meta["n_points"]
    shape = meta["shape"]
    assert shape[0] * shape[1] * shape[2] == n_pts == 5250

    req_numeric = (
        "scr_ir", "scr_spread", "scr_market", "economic_var_995", "economic_es_995",
        "var_parallel_only", "var_with_nonparallel", "failure_ratio",
        "solvency_ratio_sf", "solvency_ratio_econ", "dv01_gap", "leverage_adj_dgap",
    )
    for k in req_numeric:
        arr = np.asarray(data["metrics"][k], dtype=float)
        assert arr.size == n_pts, f"Metric {k} length {arr.size} != {n_pts}"
        assert np.all(np.isfinite(arr)), f"Non-finite values in metric {k}"

    for k in ("dominant_scenario", "dominant_failure_driver"):
        assert len(data["metrics"][k]) == n_pts

    assert len(data["bullet_vs_barbell_check"]) >= 5
    assert len(data["crisis_replays"]) == 4
    print(f"[PASS] surface_3d_data.json integrity (N={n_pts}, size={size_mb:.2f} MB, zero NaNs/Infs)")


def test_structural_marginals_matching():
    c15 = czk_rfr_curve(llp=15)
    pca = compute_yield_curve_pca()
    bench = EconomicBenchmark(c15, pca=pca, config=BenchmarkConfig(calibration_mode="structural"))
    diag = bench.calibration_diagnostics()

    # 10Y pokles sazby v 99,5% kvantilu přesně odpovídá čl. 167(1)
    err_10y = abs(diag["r10y_q005_down_bps"] - diag["statutory_10y_down_bps"])
    assert err_10y < 0.1, f"10Y structural DOWN mismatch: {diag['r10y_q005_down_bps']} vs {diag['statutory_10y_down_bps']}"

    # Samostatná 99,5% ztráta 5Y korporátního dluhopisu sedí na čl. 176(3) v toleranci +/- 0,1 %
    for rtg in ("AAA", "AA", "A", "BBB", "BB"):
        sp = diag["spread_standalone"][rtg]
        diff_pct = abs(sp["standalone_5y_loss_pct"] - sp["statutory_5y_loss_pct"])
        assert diff_pct < 0.1, f"{rtg} 5Y spread loss mismatch: {sp['standalone_5y_loss_pct']}% vs {sp['statutory_5y_loss_pct']}%"

    print(
        f"[PASS] Structural marginals matched: 10Y DN={diag['r10y_q005_down_bps']:.2f}bps "
        f"(k_rates={diag['k_rates']:.4f}), 5Y A={diag['spread_standalone']['A']['standalone_5y_loss_pct']:.2f}%, "
        f"BBB={diag['spread_standalone']['BBB']['standalone_5y_loss_pct']:.2f}%"
    )


def test_sii_review_shifted_ir_low_rate():
    # Prostředí extrémně nízkých sazeb (0,25 % na likvidní části křivky)
    low_rates = [0.0025] * 8
    c_low = czk_rfr_curve(llp=15, liquid_rates=low_rates)

    r10 = c_low.spot_rate(10.0)
    dn_cur = c_low.shock_eiopa_down(ir_regime="sii_current").spot_rate(10.0)
    dn_rev = c_low.shock_eiopa_down(ir_regime="sii_review").spot_rate(10.0)
    up_rev = c_low.shock_eiopa_up(ir_regime="sii_review").spot_rate(10.0)

    drop_cur_bps = (r10 - dn_cur) * 10_000.0
    drop_rev_bps = (r10 - dn_rev) * 10_000.0
    rise_rev_bps = (up_rev - r10) * 10_000.0

    assert drop_cur_bps < 10.0, f"Expected sii_current collapse at 0.25%, got {drop_cur_bps:.2f} bps"
    assert drop_rev_bps > 25.0, f"Expected sii_review shift > 25 bps at 0.25%, got {drop_rev_bps:.2f} bps"
    assert dn_rev < 0.0, f"Expected sii_review stressed rate to go negative at 0.25%, got {dn_rev:.4%}"
    assert rise_rev_bps >= 99.99, f"Expected sii_review UP shock >= 100 bps floor, got {rise_rev_bps:.2f} bps"

    # V režimu Revize 2027 musí být SCR_ir u krátkého portfolia výrazně vyšší než ve starém režimu 2015
    e_cur = evaluate_portfolio(6.0, 0.50, 0.040, c_low, corp_rating="BBB", ir_regime="sii_current")
    e_rev = evaluate_portfolio(6.0, 0.50, 0.040, c_low, corp_rating="BBB", ir_regime="sii_review")
    assert e_rev["scr_ir"] > 3.0 * e_cur["scr_ir"]

    print(
        f"[PASS] SII Review 2027 shifted IR at 0.25%: 10Y DN drop {drop_cur_bps:.1f}bps (2015) -> "
        f"{drop_rev_bps:.1f}bps (2027, stressed={dn_rev:.2%}); SCR_ir {e_cur['scr_ir']:,.0f} -> {e_rev['scr_ir']:,.0f}"
    )


def test_bundle_and_validation_json():
    # 1. Kontrola 6vrstvého balíčku JSON (`surface_3d_bundle.json`)
    assert os.path.exists(DEFAULT_BUNDLE_PATH), f"Missing {DEFAULT_BUNDLE_PATH}"
    size_mb = os.path.getsize(DEFAULT_BUNDLE_PATH) / (1024 * 1024)
    assert size_mb < 4.5, f"surface_3d_bundle.json too large: {size_mb:.2f} MB"

    with open(DEFAULT_BUNDLE_PATH, "r", encoding="utf-8") as f:
        bundle = json.load(f)

    expected_ids = [s["id"] for s in SLICE_SPECS]
    assert list(bundle["slices"].keys()) == expected_ids
    n_pts = bundle["metadata"]["n_points_per_slice"]
    assert n_pts == 5250

    for sid in expected_ids:
        m = bundle["slices"][sid]["metrics"]
        for k in (
            "scr_ir", "scr_spread", "scr_market", "economic_var_995",
            "failure_ratio", "capital_shortfall_pct_bel", "dv01_gap",
        ):
            arr = np.asarray(m[k], dtype=float)
            assert arr.size == n_pts and np.all(np.isfinite(arr)), f"Bad metric {sid}.{k}"
        drv = np.asarray(m["dominant_failure_driver"], dtype=int)
        assert drv.size == n_pts and np.all((drv >= 0) & (drv <= 3))

    sens = bundle["metadata"].get("model_sensitivity", [])
    assert len(sens) == 6, f"Expected 6 dependence sensitivity rows, got {len(sens)}"
    assert sens[0]["dependence_model"] == "mle_student_t"
    assert sens[1]["dependence_model"] == "block_bootstrap"

    # 2. Kontrola validačního JSONu (600 mikro-portfolií)
    assert os.path.exists(DEFAULT_VALIDATION_PATH), f"Missing {DEFAULT_VALIDATION_PATH}"
    with open(DEFAULT_VALIDATION_PATH, "r", encoding="utf-8") as f:
        val = json.load(f)

    assert val["metadata"]["n_trials_per_anchor"] == 200
    for anchor in ("Legacy_Short", "Immunized", "Over_Immunized"):
        a = val["anchors"][anchor]
        assert a["anchor_matching_max_err"]["mod_dur_a_yr"] < 0.01
        assert a["anchor_matching_max_err"]["asset_mv_kczk"] < 1e-4
        assert np.isfinite(a["failure_ratio"]["micro_median"])
        assert a["failure_ratio"]["mape_pct"] < 35.0

    print(
        f"[PASS] 6-slice bundle ({size_mb:.2f} MB, 6×{n_pts} pts, 6-row model sensitivity) & "
        f"composite validation (200 micro-portfolios × 3 anchors)"
    )


def test_20y_mle_bootstrap_and_llp15_consistency():
    # 1. Kontrola 20leté spárované řady ECB + FRED (>= 200 měsíců)
    joint = fetch_ecb_fred_joint_data()
    assert joint["n_months"] >= 200, f"Expected >= 200 aligned months, got {joint['n_months']}"
    assert len(joint["ecb_rates"]) == len(joint["fred_baa10y"]) == len(joint["fred_aaa10y"])

    # 2. Kontrola jednotné výchozí křivky CZK LLP = 15 let
    c_def = SmithWilsonCurve()
    c_czk = czk_rfr_curve(llp=15)
    c_eur = czk_rfr_curve(llp=20)
    assert c_def.llp == 15.0 and c_czk.llp == 15.0 and c_eur.llp == 20.0
    assert np.allclose(c_def.liquid_tenors, c_czk.liquid_tenors)
    assert np.allclose(c_def.liquid_rates, c_czk.liquid_rates)
    assert "EUR" in c_eur.label

    # 3. Kontrola 4D MLE Studentova t-rozdělení: pozitivní definitnost Sigma a konečné nu
    pca = compute_yield_curve_pca()
    bm_mle = EconomicBenchmark(
        c_czk, pca=pca,
        config=BenchmarkConfig(dependence_model="mle_student_t", calibration_mode="structural"),
    )
    assert bm_mle.mle_fit is not None and bm_mle.mle_fit["converged"]
    nu_hat = bm_mle.mle_fit["nu"]
    assert 2.5 < nu_hat < 50.0, f"Unexpected MLE nu_hat={nu_hat}"
    eigvals = np.linalg.eigvalsh(bm_mle.mle_fit["sigma"])
    assert np.all(eigvals > 0.0), f"MLE Sigma not positive definite: {eigvals}"

    # 4. Kontrola shody neparametrického Block Bootstrapu s MLE ve strukturním režimu
    bm_boot = EconomicBenchmark(
        c_czk, pca=pca,
        config=BenchmarkConfig(dependence_model="block_bootstrap", calibration_mode="structural"),
    )
    e_mle = bm_mle.evaluate_economic_benchmark(15.2796, 0.50, 0.040, corp_rating="BBB")
    e_boot = bm_boot.evaluate_economic_benchmark(15.2796, 0.50, 0.040, corp_rating="BBB")
    assert abs(e_mle["failure_ratio"] - e_boot["failure_ratio"]) < 0.10
    assert np.isfinite(e_mle["capital_shortfall_pct_bel"]) and np.isfinite(e_boot["capital_shortfall_pct_bel"])

    # Kontrola hladké metriky capital_shortfall_pct_bel i při nulovém SCR (100 % státní dluhopisy)
    e_zero = bm_mle.evaluate_economic_benchmark(15.2796, 0.00, 0.040, corp_rating="BBB")
    assert e_zero["scr_market"] <= 1e-6
    assert np.isfinite(e_zero["capital_shortfall_pct_bel"]) and e_zero["capital_shortfall_pct_bel"] > 0.0

    # Shoda s hlavním řezem v `surface_3d_bundle.json`
    with open(DEFAULT_BUNDLE_PATH, "r", encoding="utf-8") as f:
        bundle = json.load(f)
    fl_s = bundle["slices"]["bbb_structural_bullet"]["summary"]
    assert abs(fl_s["immunized_failure_ratio_4pct_50corp"] - e_mle["failure_ratio"]) < 1e-3

    print(
        f"[PASS] 20Y ECB+FRED ({joint['n_months']}m) MLE Student-t (ν̂={nu_hat:.2f}, PD Σ) & "
        f"Block Bootstrap agree (ImmFR {e_mle['failure_ratio']:.2f}x vs {e_boot['failure_ratio']:.2f}x); "
        f"CZK LLP=15 unified"
    )


def test_webapp_assets_and_server():
    """Ověří lokální offline soubory 3D webové aplikace a živé HTTP 200 odpovědi přes serve.py."""
    import threading
    import urllib.request
    from webapp.serve import create_server

    webapp_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "webapp")
    plotly_path = os.path.join(webapp_dir, "vendor", "plotly.min.js")
    assert os.path.exists(plotly_path), f"Missing offline Plotly bundle: {plotly_path}"
    plotly_mb = os.path.getsize(plotly_path) / (1024 * 1024)
    assert plotly_mb > 1.0, f"Offline plotly.min.js unexpectedly small: {plotly_mb:.2f} MB"

    # Spuštění na dočasném volném portu (port=0), aby test nikdy nekolidoval s jiným serverem
    srv = create_server(host="127.0.0.1", port=0, quiet=True)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()

    try:
        base = f"http://127.0.0.1:{port}"
        checks = [
            ("/webapp/", "text/html", "3D Market Risk Failure Explorer"),
            ("/webapp/styles.css", "text/css", "--bg-canvas"),
            ("/webapp/app.js", "javascript", "Plotly.react"),
            ("/webapp/vendor/plotly.min.js", "javascript", "plotly.js"),
            ("/outputs/surface_3d_bundle.json", "application/json", None),
            ("/outputs/composite_validation.json", "application/json", None),
        ]
        for path, expected_ct, expected_substr in checks:
            with urllib.request.urlopen(base + path, timeout=10) as resp:
                assert resp.status == 200, f"HTTP {resp.status} on {path}"
                ctype = resp.headers.get("Content-Type", "")
                assert expected_ct in ctype, f"Unexpected Content-Type '{ctype}' on {path}"
                body = resp.read()
                assert len(body) > 100, f"Empty body on {path}"
                if path.endswith(".json"):
                    parsed = json.loads(body.decode("utf-8"))
                    assert isinstance(parsed, dict) and len(parsed) > 0
                elif expected_substr is not None:
                    assert expected_substr in body.decode("utf-8", errors="ignore"), (
                        f"Missing expected marker '{expected_substr}' in {path}"
                    )
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=3.0)

    print(
        f"[PASS] Offline 3D Web App (plotly.min.js={plotly_mb:.2f} MB) & 6 live HTTP 200 endpoints verified"
    )


def benchmark_speed():
    sw = SmithWilsonCurve()
    durs = np.linspace(2.0, 26.0, 25)
    ws = np.linspace(0.0, 1.0, 20)
    tmrs = (0.030, 0.040)

    t0 = time.perf_counter()
    count = 0
    for tmr in tmrs:
        for w in ws:
            for d in durs:
                evaluate_portfolio(float(d), float(w), tmr, sw)
                count += 1
    dt = time.perf_counter() - t0
    proj_18k = dt * (18_000 / count)
    print(f"[BENCH] {count} calls to evaluate_portfolio in {dt:.4f}s "
          f"({dt / count * 1e3:.3f} ms/call -> {proj_18k:.2f}s projected for 30x30x20 grid)")


if __name__ == "__main__":
    test_smith_wilson()
    test_eiopa_ir_shocks()
    test_spread_tables_continuity()
    test_thiele_and_duration()
    test_risk_margin_and_statelessness()
    test_continuous_assets_dv01_and_paradox()
    test_va_after_shock_and_czk_llp15()
    test_pca_and_presolved_sw_matrix()
    test_structural_marginals_matching()
    test_sii_review_shifted_ir_low_rate()
    test_surface_json_integrity()
    test_bundle_and_validation_json()
    test_20y_mle_bootstrap_and_llp15_consistency()
    test_webapp_assets_and_server()
    benchmark_speed()
    print("\nVŠECH 14 VERIFIKAČNÍCH TESTŮ MODELU model_v1 ÚSPĚŠNĚ PROŠLO.")
