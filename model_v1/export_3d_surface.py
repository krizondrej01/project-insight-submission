"""
=============================================================================
EXPORTÉR 6VRSTVÉ 3D PLOCHY SELHÁNÍ PRO WEBOVOU APLIKACI — model_v1
=============================================================================
Bakalářská práce: Analýza citlivosti SCR – Ondřej Kříž, IES FSV UK 2026/27

Nahrazuje původní 2parametrovou tabulku z pilotu `project_insight` plnou
3D mřížkou ALM (25 durací D_A × 21 podílů korporátů w_corp × 10 hodnot TMR
= 5 250 portfolií), vyhodnocenou napříč 6 režimy
(31 500 portfolií × 10 000 Monte Carlo scénářů = 315 milionů přecenění):
  1. bbb_structural_bullet  : Hlavní režim (BBB, strukturní kalibrace, Bullet, CZK LLP=15, SII 2015)
  2. bbb_empirical_bullet   : Plná 20letá data ECB+FRED (BBB, Bullet, CZK LLP=15)
  3. bbb_structural_barbell : Citlivost na tvar aktiv (BBB, strukturní, Barbell, CZK LLP=15)
  4. a_structural_bullet    : Citlivost na rating (A, strukturní, Bullet, CZK LLP=15)
  5. bbb_structural_llp20   : Citlivost na extrapolaci k UFR (BBB, strukturní, Bullet, EUR LLP=20)
  6. bbb_sii_review_2027    : Dopad Revize 2027 (BBB, strukturní, Bullet, CZK LLP=15, SII 2027)

Navíc připojuje 6řádkovou tabulku citlivosti na model závislosti
(MLE Student-t vs. neparametrický Block Bootstrap vs. 3režimový stresový model).

Exportované soubory:
  - model_v1/outputs/surface_3d_bundle.json  (kompaktní 6vrstvý balíček pro webovku, < 4 MB)
  - model_v1/outputs/surface_3d_data.json    (zpětně kompatibilní samostatný hlavní řez)

Spuštění:
    python model_v1/export_3d_surface.py
=============================================================================
"""

import argparse
from datetime import datetime, timezone
import json
import os
import time
from typing import Dict, List, Optional
import numpy as np

from m2_valuation import SmithWilsonCurve, czk_rfr_curve
from m3_scr import evaluate_portfolio
from m4_economic_benchmark import (
    BenchmarkConfig,
    EconomicBenchmark,
    compute_yield_curve_pca,
    run_crisis_replays,
)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
DEFAULT_SURFACE_PATH = os.path.join(OUTPUT_DIR, "surface_3d_data.json")
DEFAULT_BUNDLE_PATH = os.path.join(OUTPUT_DIR, "surface_3d_bundle.json")

DRIVER_LEGEND = [
    "Compliant / Conservative",
    "Non-Parallel Twist/Butterfly",
    "Crisis Correlation Breakdown",
    "Combined Twist + Correlation",
]
DRIVER_TO_CODE = {label: idx for idx, label in enumerate(DRIVER_LEGEND)}

SCENARIO_LEGEND = ["UP", "DOWN"]
SCENARIO_TO_CODE = {"UP": 0, "DOWN": 1}

SLICE_SPECS = [
    {
        "id": "bbb_structural_bullet",
        "title": "Flagship: BBB Structural Bullet (CZK LLP=15, 20Y MLE Student-t)",
        "corp_rating": "BBB",
        "calibration_mode": "structural",
        "structure": "bullet",
        "llp": 15,
        "rm_regime": "sii_current",
        "ir_regime": "sii_current",
    },
    {
        "id": "bbb_empirical_bullet",
        "title": "20Y Empirical (2005–2024): BBB MLE Student-t Bullet (CZK LLP=15)",
        "corp_rating": "BBB",
        "calibration_mode": "empirical",
        "structure": "bullet",
        "llp": 15,
        "rm_regime": "sii_current",
        "ir_regime": "sii_current",
    },
    {
        "id": "bbb_structural_barbell",
        "title": "Asset Shape: BBB Structural Barbell (CZK LLP=15)",
        "corp_rating": "BBB",
        "calibration_mode": "structural",
        "structure": "barbell",
        "llp": 15,
        "rm_regime": "sii_current",
        "ir_regime": "sii_current",
    },
    {
        "id": "a_structural_bullet",
        "title": "Credit Quality: A-Rated Structural Bullet (CZK LLP=15)",
        "corp_rating": "A",
        "calibration_mode": "structural",
        "structure": "bullet",
        "llp": 15,
        "rm_regime": "sii_current",
        "ir_regime": "sii_current",
    },
    {
        "id": "bbb_structural_llp20",
        "title": "UFR Anchor: BBB Structural Bullet (EUR LLP=20)",
        "corp_rating": "BBB",
        "calibration_mode": "structural",
        "structure": "bullet",
        "llp": 20,
        "rm_regime": "sii_current",
        "ir_regime": "sii_current",
    },
    {
        "id": "bbb_sii_review_2027",
        "title": "2027 Reform: BBB Structural Bullet (SII Review CoC + Shifted IR)",
        "corp_rating": "BBB",
        "calibration_mode": "structural",
        "structure": "bullet",
        "llp": 15,
        "rm_regime": "sii_review",
        "ir_regime": "sii_review",
    },
]


def _safe_round(val: float, ndigits: int, cap: float = 10.0) -> float:
    """Zaokrouhlí konečná čísla; nekonečna (např. při SCR_market = 0) ořízne pro platný JSON."""
    if not np.isfinite(val):
        return round(cap if val > 0 else -cap, ndigits)
    return round(float(val), ndigits)


def build_3d_surface(
    corp_rating: str = "BBB",
    structure: str = "bullet",
    funding_ratio: float = 1.15,
    rm_regime: str = "sii_current",
    ir_regime: str = "sii_current",
    calibration_mode: str = "structural",
    llp: int = 15,
    va_bps: float = 0.0,
    n_da: int = 25,
    n_w: int = 21,
    n_tmr: int = 10,
    output_path: Optional[str] = DEFAULT_SURFACE_PATH,
    config: Optional[BenchmarkConfig] = None,
    pca: Optional[dict] = None,
    bench: Optional[EconomicBenchmark] = None,
    compact: bool = False,
    include_extras: bool = True,
) -> dict:
    """Spočítá jednu 3D krychli (5 250 portfolií) plochy selhání s volitelným kompaktním kódováním."""
    t_start = time.perf_counter()

    curve = czk_rfr_curve(llp=llp, va_bps=va_bps) if llp in (15, 20) else SmithWilsonCurve(va_bps=va_bps)
    if config is None:
        config = BenchmarkConfig(calibration_mode=calibration_mode)
    if pca is None:
        pca = compute_yield_curve_pca(horizon_scaling=config.horizon_scaling)
    if bench is None:
        bench = EconomicBenchmark(curve, pca=pca, config=config)

    da_axis = np.linspace(2.0, 24.0, n_da)
    w_axis = np.linspace(0.0, 1.0, n_w)
    tmr_axis = np.linspace(0.000, 0.045, n_tmr)
    n_points = int(n_da * n_w * n_tmr)

    kczk_dec = 1 if compact else 2
    rat_dec = 3 if compact else 4
    sf_dec = 2 if compact else 3

    metrics: Dict[str, list] = {
        "scr_ir": [],
        "scr_spread": [],
        "scr_market": [],
        "economic_var_995": [],
        "economic_es_995": [],
        "var_parallel_only": [],
        "var_with_nonparallel": [],
        "failure_ratio": [],
        "capital_shortfall_pct_bel": [],
        "solvency_ratio_sf": [],
        "solvency_ratio_econ": [],
        "dv01_gap": [],
        "leverage_adj_dgap": [],
        "dominant_scenario": [],
        "dominant_failure_driver": [],
    }

    max_fr_well_cond = -1.0
    max_fr_info = None
    max_fr_interior = -1.0
    max_fr_interior_info = None
    max_shortfall_pct = -float("inf")
    max_shortfall_info = None
    zero_scr_points = 0
    near_zero_scr_points = 0
    min_scr = float("inf")
    min_scr_info = None
    fail_count = 0
    driver_counts: Dict[str, int] = {}
    well_cond_frs: List[float] = []
    all_shortfalls: List[float] = []

    # Řádkové uspořádání (row-major): [i_da, i_w, i_tmr] -> index = (i_da * n_w + i_w) * n_tmr + i_tmr
    for d_a in da_axis:
        for w_c in w_axis:
            for tmr in tmr_axis:
                res = bench.evaluate_economic_benchmark(
                    target_mod_dur_a=float(d_a),
                    corp_weight=float(w_c),
                    tmr=float(tmr),
                    funding_ratio=funding_ratio,
                    rm_regime=rm_regime,
                    ir_regime=ir_regime,
                    corp_rating=corp_rating,
                    structure=structure,
                )

                fr = res["failure_ratio"]
                sf_pct = float(res["capital_shortfall_pct_bel"])
                bel_0 = float(res["bel"])
                fr_safe = _safe_round(min(fr, 10.0) if np.isfinite(fr) else 10.0, rat_dec, cap=10.0)
                sr_sf_safe = _safe_round(res["solvency_ratio_sf"], rat_dec, cap=99.999)
                sr_ec_safe = _safe_round(res["solvency_ratio_econ"], rat_dec, cap=99.999)
                scr_m = res["scr_market"]
                drv = res["dominant_failure_driver"]
                dom = res["dominant_scenario"]
                is_well_cond = scr_m >= 0.005 * abs(bel_0)

                metrics["scr_ir"].append(_safe_round(res["scr_ir"], kczk_dec))
                metrics["scr_spread"].append(_safe_round(res["scr_spread"], kczk_dec))
                metrics["scr_market"].append(_safe_round(scr_m, kczk_dec))
                metrics["economic_var_995"].append(_safe_round(res["economic_var_995"], kczk_dec))
                metrics["economic_es_995"].append(_safe_round(res["economic_es_995"], kczk_dec))
                metrics["var_parallel_only"].append(_safe_round(res["var_parallel_only"], kczk_dec))
                metrics["var_with_nonparallel"].append(_safe_round(res["var_with_nonparallel"], kczk_dec))
                metrics["failure_ratio"].append(fr_safe)
                metrics["capital_shortfall_pct_bel"].append(round(sf_pct, sf_dec))
                metrics["solvency_ratio_sf"].append(sr_sf_safe)
                metrics["solvency_ratio_econ"].append(sr_ec_safe)
                metrics["dv01_gap"].append(_safe_round(res["dv01_gap"], kczk_dec))
                metrics["leverage_adj_dgap"].append(_safe_round(res["leverage_adjusted_dgap"], rat_dec))
                metrics["dominant_scenario"].append(SCENARIO_TO_CODE[dom] if compact else dom)
                metrics["dominant_failure_driver"].append(DRIVER_TO_CODE[drv] if compact else drv)

                all_shortfalls.append(sf_pct)
                if fr > 1.0:
                    fail_count += 1
                if scr_m <= 1e-6:
                    zero_scr_points += 1
                if not is_well_cond:
                    near_zero_scr_points += 1
                elif np.isfinite(fr):
                    well_cond_frs.append(fr)
                driver_counts[drv] = driver_counts.get(drv, 0) + 1

                # Maximální poměr selhání jen na dobře podmíněných bodech (SCR_market >= 0,5 % BEL, bez dělení nulou)
                if is_well_cond and np.isfinite(fr) and fr > max_fr_well_cond:
                    max_fr_well_cond = fr
                    max_fr_info = {
                        "target_mod_dur_a": round(float(d_a), 4),
                        "corp_weight": round(float(w_c), 4),
                        "tmr": round(float(tmr), 4),
                        "failure_ratio": round(fr, 4),
                        "capital_shortfall_pct_bel": round(sf_pct, 2),
                        "scr_market": round(scr_m, 2),
                        "economic_var_995": round(res["economic_var_995"], 2),
                        "solvency_ratio_sf": sr_sf_safe,
                        "solvency_ratio_econ": sr_ec_safe,
                        "dominant_failure_driver": drv,
                    }

                if w_c > 0.0 and is_well_cond and np.isfinite(fr) and fr > max_fr_interior:
                    max_fr_interior = fr
                    max_fr_interior_info = {
                        "target_mod_dur_a": round(float(d_a), 4),
                        "corp_weight": round(float(w_c), 4),
                        "tmr": round(float(tmr), 4),
                        "failure_ratio": round(fr, 4),
                        "capital_shortfall_pct_bel": round(sf_pct, 2),
                        "scr_market": round(scr_m, 2),
                        "economic_var_995": round(res["economic_var_995"], 2),
                        "solvency_ratio_sf": sr_sf_safe,
                        "solvency_ratio_econ": sr_ec_safe,
                        "dominant_failure_driver": drv,
                    }

                if sf_pct > max_shortfall_pct:
                    max_shortfall_pct = sf_pct
                    max_shortfall_info = {
                        "target_mod_dur_a": round(float(d_a), 4),
                        "corp_weight": round(float(w_c), 4),
                        "tmr": round(float(tmr), 4),
                        "capital_shortfall_pct_bel": round(sf_pct, 2),
                        "failure_ratio": fr_safe,
                        "scr_market": round(scr_m, 2),
                        "economic_var_995": round(res["economic_var_995"], 2),
                        "dominant_failure_driver": drv,
                    }

                if scr_m < min_scr:
                    min_scr = scr_m
                    min_scr_info = {
                        "target_mod_dur_a": round(float(d_a), 4),
                        "corp_weight": round(float(w_c), 4),
                        "tmr": round(float(tmr), 4),
                        "scr_market": round(scr_m, 2),
                        "economic_var_995": round(res["economic_var_995"], 2),
                        "failure_ratio": fr_safe,
                        "solvency_ratio_sf": sr_sf_safe,
                    }

    # Přesná imunizační durace DV01 a velikost Paradoxu imunizace při TMR = 4,0 %, w_corp = 50 %
    probe = evaluate_portfolio(
        10.0, 0.50, 0.040, curve, funding_ratio=funding_ratio,
        rm_regime=rm_regime, ir_regime=ir_regime, corp_rating=corp_rating, structure=structure,
    )
    d_imm = float((probe["bel"] / probe["asset_mv"]) * probe["mod_dur_l"])
    e_imm_slice = bench.evaluate_economic_benchmark(
        d_imm, 0.50, 0.040, funding_ratio=funding_ratio, rm_regime=rm_regime,
        ir_regime=ir_regime, corp_rating=corp_rating, structure=structure,
    )
    slice_check_durs = [4.0, 6.0, 8.0, 10.0, 12.0, 13.5, d_imm, 17.0, 20.0, 24.0]
    slice_scrs = [
        (
            d_v,
            evaluate_portfolio(
                d_v, 0.50, 0.040, curve, funding_ratio=funding_ratio,
                rm_regime=rm_regime, ir_regime=ir_regime, corp_rating=corp_rating, structure=structure,
            )["scr_market"],
        )
        for d_v in slice_check_durs
    ]
    min_slice_da, min_slice_scr = min(slice_scrs, key=lambda x: x[1])
    paradox_penalty_pct = (
        (e_imm_slice["scr_market"] / min_slice_scr - 1.0) * 100.0 if min_slice_scr > 1e-6 else 0.0
    )

    bullet_vs_barbell = []
    crisis_replays = {}
    if include_extras:
        for d_val in slice_check_durs:
            eb = bench.evaluate_economic_benchmark(
                d_val, 0.50, 0.040, funding_ratio=funding_ratio,
                rm_regime=rm_regime, ir_regime=ir_regime, corp_rating=corp_rating, structure="bullet",
            )
            ebb = bench.evaluate_economic_benchmark(
                d_val, 0.50, 0.040, funding_ratio=funding_ratio,
                rm_regime=rm_regime, ir_regime=ir_regime, corp_rating=corp_rating, structure="barbell",
            )
            bullet_vs_barbell.append({
                "target_mod_dur_a": round(float(d_val), 4),
                "leverage_adj_dgap": round(eb["leverage_adjusted_dgap"], 4),
                "is_immunized": bool(abs(d_val - d_imm) < 1e-6),
                "bullet": {
                    "scr_ir": round(eb["scr_ir"], 2),
                    "scr_spread": round(eb["scr_spread"], 2),
                    "scr_market": round(eb["scr_market"], 2),
                    "economic_var_995": round(eb["economic_var_995"], 2),
                    "failure_ratio": round(eb["failure_ratio"], 4),
                    "solvency_ratio_sf": round(eb["solvency_ratio_sf"], 4),
                    "dominant_scenario": eb["dominant_scenario"],
                },
                "barbell": {
                    "scr_ir": round(ebb["scr_ir"], 2),
                    "scr_spread": round(ebb["scr_spread"], 2),
                    "scr_market": round(ebb["scr_market"], 2),
                    "economic_var_995": round(ebb["economic_var_995"], 2),
                    "failure_ratio": round(ebb["failure_ratio"], 4),
                    "solvency_ratio_sf": round(ebb["solvency_ratio_sf"], 4),
                    "dominant_scenario": ebb["dominant_scenario"],
                },
            })

        crisis_replays = {
            "short_duration_legacy_6Y_50pct": run_crisis_replays(
                6.0, 0.50, 0.040, curve, pca=pca, funding_ratio=funding_ratio,
                corp_rating=corp_rating, structure="bullet",
            ),
            "immunized_bullet_50pct": run_crisis_replays(
                d_imm, 0.50, 0.040, curve, pca=pca, funding_ratio=funding_ratio,
                corp_rating=corp_rating, structure="bullet",
            ),
            "immunized_barbell_50pct": run_crisis_replays(
                d_imm, 0.50, 0.040, curve, pca=pca, funding_ratio=funding_ratio,
                corp_rating=corp_rating, structure="barbell",
            ),
            "immunized_govt_only_0pct": run_crisis_replays(
                d_imm, 0.00, 0.040, curve, pca=pca, funding_ratio=funding_ratio,
                corp_rating=corp_rating, structure="bullet",
            ),
        }

    runtime_sec = time.perf_counter() - t_start

    payload = {
        "metadata": {
            "model_version": "model_v1_step6",
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "runtime_seconds": round(runtime_sec, 3),
            "n_points": n_points,
            "shape": [n_da, n_w, n_tmr],
            "index_order": "row_major: (i_da * n_w + i_w) * n_tmr + i_tmr",
            "axes": {
                "target_mod_dur_a": [round(float(x), 4) for x in da_axis],
                "corp_weight": [round(float(x), 4) for x in w_axis],
                "tmr": [round(float(x), 4) for x in tmr_axis],
            },
            "portfolio_config": {
                "corp_rating": corp_rating,
                "dependence_model": bench.config.dependence_model,
                "calibration_mode": calibration_mode,
                "structure": structure,
                "funding_ratio": funding_ratio,
                "rm_regime": rm_regime,
                "ir_regime": ir_regime,
                "llp": llp,
                "immunized_d_a_at_tmr_4pct": round(d_imm, 4),
            },
            "curve": {
                "label": curve.label,
                "llp": curve.llp,
                "ufr": curve.ufr,
                "alpha": curve.alpha,
                "va_bps": curve.va_bps,
                "liquid_tenors": [float(x) for x in curve.liquid_tenors],
                "liquid_rates": [round(float(x), 6) for x in curve.liquid_rates],
            },
            "benchmark_config": bench.config.to_dict(),
            "calibration_diagnostics": bench.calibration_diagnostics(),
            "pca": {
                "source": pca["source"],
                "date_start": pca["date_start"],
                "date_end": pca["date_end"],
                "n_months": pca["n_months"],
                "tenors": [float(x) for x in pca["tenors"]],
                "explained_variance_ratio": [round(float(x), 6) for x in pca["explained_variance_ratio"]],
                "explained_variance_cum3": round(float(pca["explained_variance_cum3"]), 6),
                "loadings": [[round(float(v), 5) for v in row] for row in pca["loadings"]],
                "std_1y_sqrt12": [round(float(x), 6) for x in pca["std_1y_sqrt12"]],
                "std_1y_empirical_12m": [round(float(x), 6) for x in pca["std_1y_empirical_12m"]],
                "active_scaling": pca["active_scaling"],
            },
        },
        "summary": {
            "failure_zone_points": fail_count,
            "failure_zone_share_pct": round(fail_count / n_points * 100.0, 2),
            "median_failure_ratio": round(float(np.median(well_cond_frs)), 4) if well_cond_frs else 0.0,
            "median_capital_shortfall_pct_bel": round(float(np.median(all_shortfalls)), 2) if all_shortfalls else 0.0,
            "max_capital_shortfall_pct_bel": round(float(max_shortfall_pct), 2) if np.isfinite(max_shortfall_pct) else 0.0,
            "max_capital_shortfall_point": max_shortfall_info,
            "zero_scr_singularity_points": zero_scr_points,
            "near_zero_scr_points": near_zero_scr_points,
            "well_conditioned_threshold_pct_bel": 0.5,
            "driver_counts": driver_counts,
            "max_failure_point": max_fr_info,
            "max_failure_point_corp_positive": max_fr_interior_info,
            "global_min_scr_market_point": min_scr_info,
            "immunization_paradox_min_scr_da": round(float(min_slice_da), 2),
            "immunization_paradox_penalty_pct": round(float(paradox_penalty_pct), 2),
            "immunized_failure_ratio_4pct_50corp": round(float(e_imm_slice["failure_ratio"]), 4),
            "immunized_capital_shortfall_pct_bel": round(float(e_imm_slice["capital_shortfall_pct_bel"]), 2),
        },
        "metrics": metrics,
        "bullet_vs_barbell_check": bullet_vs_barbell,
        "crisis_replays": crisis_replays,
    }

    if output_path is not None:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"), allow_nan=False)

    return payload


def compute_model_sensitivity_table(
    curve: SmithWilsonCurve,
    pca: dict,
    flagship_slice: dict,
    funding_ratio: float = 1.15,
    n_da: int = 25,
    n_w: int = 21,
    n_tmr: int = 10,
) -> List[dict]:
    """
    Vyhodnotí citlivost na volbu modelu závislosti na přesně téže 5 250bodové mřížce
    (BBB, Bullet, CZK LLP = 15 let, strukturní kalibrace na EU 2015/35):
      1. 4D MLE Student-t (ECB+FRED 2005–2024)       [Hlavní — nulové ruční parametry]
      2. Neparametrický Block Bootstrap (2005–2024)  [Bez distribučních předpokladů]
      3–6. Citlivost 3režimového stresového modelu (p_ftq v {4%, 8%, 12%}, rho_ftq v {-0,50, -0,75})
    """
    fl_s = flagship_slice["summary"]
    fl_cd = flagship_slice["calibration_diagnostics"]
    rows: List[dict] = [
        {
            "id": "mle_student_t_structural",
            "label": "MLE Student-t (ECB+FRED 2005–2024)",
            "category": "Data-Estimated (Primary)",
            "dependence_model": "mle_student_t",
            "nu_hat": fl_cd.get("mle_nu"),
            "rho_spec": f"ρ̂={fl_cd.get('empirical_pc1_spread_corr'):+.3f}, ν̂={fl_cd.get('mle_nu'):.2f}",
            "fail_share_pct": fl_s["failure_zone_share_pct"],
            "median_failure_ratio": fl_s["median_failure_ratio"],
            "immunized_failure_ratio": fl_s["immunized_failure_ratio_4pct_50corp"],
            "max_failure_ratio": fl_s["max_failure_point"]["failure_ratio"],
            "median_shortfall_pct_bel": fl_s["median_capital_shortfall_pct_bel"],
            "max_shortfall_pct_bel": fl_s["max_capital_shortfall_pct_bel"],
            "immunized_shortfall_pct_bel": fl_s["immunized_capital_shortfall_pct_bel"],
        }
    ]

    sensitivity_specs = [
        (
            "block_bootstrap_structural",
            "Block Bootstrap (ECB+FRED 2005–2024)",
            "Data-Estimated (Non-Parametric)",
            "Circular 12m empirical blocks",
            BenchmarkConfig(dependence_model="block_bootstrap", calibration_mode="structural"),
        ),
        (
            "regime_ftq4_rho50",
            "3-Regime Stress (p_ftq=4%, ρ=-0.50)",
            "Regime Sensitivity",
            "p_ftq=4%, ρ_ftq=-0.50",
            BenchmarkConfig(
                dependence_model="regime_mixture", calibration_mode="structural",
                w_normal=0.88, w_ftq_crisis=0.04, w_stagflation=0.08, rho_ftq_crisis=-0.50,
            ),
        ),
        (
            "regime_ftq8_rho50",
            "3-Regime Stress (p_ftq=8%, ρ=-0.50)",
            "Regime Sensitivity",
            "p_ftq=8%, ρ_ftq=-0.50",
            BenchmarkConfig(
                dependence_model="regime_mixture", calibration_mode="structural",
                w_normal=0.84, w_ftq_crisis=0.08, w_stagflation=0.08, rho_ftq_crisis=-0.50,
            ),
        ),
        (
            "regime_ftq8_rho75",
            "3-Regime Stress (p_ftq=8%, ρ=-0.75)",
            "Regime Sensitivity",
            "p_ftq=8%, ρ_ftq=-0.75",
            BenchmarkConfig(
                dependence_model="regime_mixture", calibration_mode="structural",
                w_normal=0.84, w_ftq_crisis=0.08, w_stagflation=0.08, rho_ftq_crisis=-0.75,
            ),
        ),
        (
            "regime_ftq12_rho75",
            "3-Regime Stress (p_ftq=12%, ρ=-0.75)",
            "Regime Sensitivity",
            "p_ftq=12%, ρ_ftq=-0.75",
            BenchmarkConfig(
                dependence_model="regime_mixture", calibration_mode="structural",
                w_normal=0.80, w_ftq_crisis=0.12, w_stagflation=0.08, rho_ftq_crisis=-0.75,
            ),
        ),
    ]

    for sid, label, cat, rho_spec, cfg in sensitivity_specs:
        bm = EconomicBenchmark(curve, pca=pca, config=cfg)
        res = build_3d_surface(
            corp_rating="BBB",
            structure="bullet",
            funding_ratio=funding_ratio,
            rm_regime="sii_current",
            ir_regime="sii_current",
            calibration_mode="structural",
            llp=15,
            n_da=n_da,
            n_w=n_w,
            n_tmr=n_tmr,
            output_path=None,
            config=cfg,
            pca=pca,
            bench=bm,
            compact=True,
            include_extras=False,
        )
        s = res["summary"]
        rows.append({
            "id": sid,
            "label": label,
            "category": cat,
            "dependence_model": cfg.dependence_model,
            "nu_hat": None,
            "rho_spec": rho_spec,
            "fail_share_pct": s["failure_zone_share_pct"],
            "median_failure_ratio": s["median_failure_ratio"],
            "immunized_failure_ratio": s["immunized_failure_ratio_4pct_50corp"],
            "max_failure_ratio": s["max_failure_point"]["failure_ratio"],
            "median_shortfall_pct_bel": s["median_capital_shortfall_pct_bel"],
            "max_shortfall_pct_bel": s["max_capital_shortfall_pct_bel"],
            "immunized_shortfall_pct_bel": s["immunized_capital_shortfall_pct_bel"],
        })

    return rows


def build_multi_slice_bundle(
    bundle_path: Optional[str] = DEFAULT_BUNDLE_PATH,
    single_slice_path: Optional[str] = DEFAULT_SURFACE_PATH,
    funding_ratio: float = 1.15,
    n_da: int = 25,
    n_w: int = 21,
    n_tmr: int = 10,
) -> dict:
    """
    Sestaví kompaktní 6vrstvý balíček pro webovou aplikaci (`surface_3d_bundle.json`)
    z 20letého modelu 4D MLE Student-t (ECB + FRED), připojí tabulku citlivosti
    modelů závislosti (`metadata.model_sensitivity`) a zpětně kompatibilní
    samostatný JSON pro hlavní režim (`surface_3d_data.json`).
    """
    t0 = time.perf_counter()
    pca = compute_yield_curve_pca(horizon_scaling="sqrt12")

    # Cache enginů benchmarku pro každou dvojici (llp, calibration_mode)
    bench_cache: Dict[tuple, EconomicBenchmark] = {}
    curve_cache: Dict[int, SmithWilsonCurve] = {}

    def _get_bench(llp: int, cal_mode: str) -> EconomicBenchmark:
        if llp not in curve_cache:
            curve_cache[llp] = czk_rfr_curve(llp=llp)
        key = (llp, cal_mode)
        if key not in bench_cache:
            bench_cache[key] = EconomicBenchmark(
                curve_cache[llp],
                pca=pca,
                config=BenchmarkConfig(dependence_model="mle_student_t", calibration_mode=cal_mode),
            )
        return bench_cache[key]

    slices_out: Dict[str, dict] = {}
    shared_meta = None

    for idx, spec in enumerate(SLICE_SPECS):
        sid = spec["id"]
        b_eng = _get_bench(spec["llp"], spec["calibration_mode"])
        is_flagship = (sid == "bbb_structural_bullet")

        res = build_3d_surface(
            corp_rating=spec["corp_rating"],
            structure=spec["structure"],
            funding_ratio=funding_ratio,
            rm_regime=spec["rm_regime"],
            ir_regime=spec["ir_regime"],
            calibration_mode=spec["calibration_mode"],
            llp=spec["llp"],
            n_da=n_da,
            n_w=n_w,
            n_tmr=n_tmr,
            output_path=None,
            config=b_eng.config,
            pca=pca,
            bench=b_eng,
            compact=True,
            include_extras=is_flagship,
        )

        if shared_meta is None:
            shared_meta = {
                "model_version": "model_v1_step6_bundle",
                "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "n_slices": len(SLICE_SPECS),
                "slice_order": [s["id"] for s in SLICE_SPECS],
                "default_slice": "bbb_structural_bullet",
                "n_points_per_slice": res["metadata"]["n_points"],
                "shape": res["metadata"]["shape"],
                "index_order": res["metadata"]["index_order"],
                "axes": res["metadata"]["axes"],
                "driver_legend": DRIVER_LEGEND,
                "scenario_legend": SCENARIO_LEGEND,
                "pca": res["metadata"]["pca"],
            }

        slices_out[sid] = {
            "id": sid,
            "title": spec["title"],
            "config": res["metadata"]["portfolio_config"],
            "curve": res["metadata"]["curve"],
            "calibration_diagnostics": res["metadata"]["calibration_diagnostics"],
            "runtime_seconds": res["metadata"]["runtime_seconds"],
            "summary": res["summary"],
            "metrics": res["metrics"],
        }
        if is_flagship:
            slices_out[sid]["bullet_vs_barbell_check"] = res["bullet_vs_barbell_check"]
            slices_out[sid]["crisis_replays"] = res["crisis_replays"]

            if single_slice_path is not None:
                build_3d_surface(
                    corp_rating=spec["corp_rating"],
                    structure=spec["structure"],
                    funding_ratio=funding_ratio,
                    rm_regime=spec["rm_regime"],
                    ir_regime=spec["ir_regime"],
                    calibration_mode=spec["calibration_mode"],
                    llp=spec["llp"],
                    n_da=n_da,
                    n_w=n_w,
                    n_tmr=n_tmr,
                    output_path=single_slice_path,
                    config=b_eng.config,
                    pca=pca,
                    bench=b_eng,
                    compact=False,
                    include_extras=True,
                )

    # Výpočet tabulky citlivosti na model závislosti (MLE Student-t vs. Block Bootstrap vs. 3režimový stres)
    shared_meta["model_sensitivity"] = compute_model_sensitivity_table(
        curve=curve_cache[15],
        pca=pca,
        flagship_slice=slices_out["bbb_structural_bullet"],
        funding_ratio=funding_ratio,
        n_da=n_da,
        n_w=n_w,
        n_tmr=n_tmr,
    )

    total_rt = time.perf_counter() - t0
    shared_meta["total_runtime_seconds"] = round(total_rt, 3)

    bundle = {
        "metadata": shared_meta,
        "slices": slices_out,
    }

    if bundle_path is not None:
        os.makedirs(os.path.dirname(bundle_path), exist_ok=True)
        with open(bundle_path, "w", encoding="utf-8") as f:
            json.dump(bundle, f, separators=(",", ":"), allow_nan=False)

    return bundle


def print_bundle_summary(bundle: dict, bundle_path: Optional[str] = None) -> None:
    meta = bundle["metadata"]
    sz_mb = (
        os.path.getsize(bundle_path) / (1024 * 1024)
        if bundle_path and os.path.exists(bundle_path)
        else 0.0
    )

    print("═" * 106)
    print("  MODEL_V1 — PŘEHLED 6VRSTVÉ 3D PLOCHY SELHÁNÍ (20Y ECB+FRED MLE STUDENT-t)")
    print("═" * 106)
    fl_cd = bundle["slices"]["bbb_structural_bullet"]["calibration_diagnostics"]
    print(f"  Data: {fl_cd['sample_period']} ({fl_cd['n_months']}m, {fl_cd['n_1y_windows']} rolling 1Y windows)  |  "
          f"MLE ν̂ = {fl_cd['mle_nu']:.2f}, ρ̂(PC1,Δs) = {fl_cd['empirical_pc1_spread_corr']:+.4f}")
    print(f"  Slices: {meta['n_slices']} × {meta['n_points_per_slice']:,} pts  |  "
          f"Total Runtime: {meta['total_runtime_seconds']:.2f} s  |  Bundle Size: {sz_mb:.2f} MB\n")

    print(f"  {'Slice ID':<24} {'Fail%':>6} {'MedFR':>6} {'MaxFR*':>7} {'ImmFR':>6} {'MaxSF%':>7} "
          f"{'Paradox':>8} {'Comp%':>6} {'Twist%':>6} {'Corr%':>6} {'Comb%':>6}")
    print("  " + "-" * 102)

    n_pts = meta["n_points_per_slice"]
    for sid in meta["slice_order"]:
        sl = bundle["slices"][sid]
        s = sl["summary"]
        dc = s["driver_counts"]
        c_pct = dc.get("Compliant / Conservative", 0) / n_pts * 100.0
        t_pct = dc.get("Non-Parallel Twist/Butterfly", 0) / n_pts * 100.0
        r_pct = dc.get("Crisis Correlation Breakdown", 0) / n_pts * 100.0
        b_pct = dc.get("Combined Twist + Correlation", 0) / n_pts * 100.0
        max_wc = s["max_failure_point"]["failure_ratio"]
        print(
            f"  {sid:<24} {s['failure_zone_share_pct']:>5.1f}% "
            f"{s['median_failure_ratio']:>5.2f}x {max_wc:>6.2f}x "
            f"{s['immunized_failure_ratio_4pct_50corp']:>5.2f}x "
            f"{s['max_capital_shortfall_pct_bel']:>+6.1f}% "
            f"{s['immunization_paradox_penalty_pct']:>+7.1f}% "
            f"{c_pct:>5.1f}% {t_pct:>5.1f}% {r_pct:>5.1f}% {b_pct:>5.1f}%"
        )
    print("  * MaxFR restricted to well-conditioned points (SCR_market >= 0.5% BEL); MaxSF% is max (VaR-SCR)/BEL across ALL points.\n")

    print("  --- Dependence-Model Sensitivity Table (Flagship Grid: BBB Bullet, CZK LLP=15, Structural) ---")
    print(f"  {'Model':<42} {'Fail%':>6} {'MedFR':>6} {'ImmFR':>6} {'MaxFR*':>7} {'MedSF%':>7} {'MaxSF%':>7}")
    print("  " + "-" * 90)
    for row in meta.get("model_sensitivity", []):
        print(
            f"  {row['label']:<42} {row['fail_share_pct']:>5.1f}% "
            f"{row['median_failure_ratio']:>5.2f}x {row['immunized_failure_ratio']:>5.2f}x "
            f"{row['max_failure_ratio']:>6.2f}x {row['median_shortfall_pct_bel']:>+6.2f}% "
            f"{row['max_shortfall_pct_bel']:>+6.1f}%"
        )

    fl = bundle["slices"]["bbb_structural_bullet"]
    print("\n  --- Flagship (CZK LLP=15) Low-Rate Trap 2020: SII Current (2015) vs SII Review (2027) ---")
    low = fl["crisis_replays"]["short_duration_legacy_6Y_50pct"]["Low_Rate_Trap_2020"]
    print(f"    6Y Legacy (50% BBB): SCR_ir base={low['scr_ir_base']:,.1f} → "
          f"Current={low['scr_ir_low_current']:,.1f} (collapse!) vs Review={low['scr_ir_low_review']:,.1f} (fixed!)")
    print(f"    Risk Margin: base={low['rm_base_current']:,.1f} → "
          f"Current={low['rm_low_current']:,.1f} (+{low['rm_surge_pct']:.1f}%) vs "
          f"Review={low['rm_low_review']:,.1f} (relief {low['rm_review_relief_kczk']:,.1f} KCZK)")
    print("═" * 106)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export 6-slice 3D Failure Surface bundle for model_v1.")
    parser.add_argument("--bundle-out", default=DEFAULT_BUNDLE_PATH)
    parser.add_argument("--single-out", default=DEFAULT_SURFACE_PATH)
    parser.add_argument("--funding-ratio", type=float, default=1.15)
    args = parser.parse_args()

    bundle_data = build_multi_slice_bundle(
        bundle_path=args.bundle_out,
        single_slice_path=args.single_out,
        funding_ratio=args.funding_ratio,
    )
    print_bundle_summary(bundle_data, bundle_path=args.bundle_out)
