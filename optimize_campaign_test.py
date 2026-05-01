import argparse
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd

from recommend_campaign_plan import (
    build_scenario_data,
    compute_feature_contributions,
    scenario_summary,
    scenario_templates,
    score_scenario,
)
from train_xgboost_campaign_success import (
    OUTPUT_DIR,
    TARGET_COL,
    assert_no_leakage,
    build_campaign_dataset,
    clean_feature_columns,
    fit_xgboost,
    load_data,
    optimization_split,
    optimize_model_for_f1,
)


DEFAULT_INPUT_FILE = Path("Campain_test.csv")
DEFAULT_OUTPUT_PREFIX = OUTPUT_DIR / "Campaing_test_result"
CAMPAIGN_NUMBER_GLOBAL = 91
MARKET_NAME_BY_ID = {
    "Norte": "Norte",
    "Centro": "Centro",
    "Occidente": "Occidente",
    "Sur": "Sur",
    "Bajio": "Bajio",
    "Sureste": "Sureste",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Busca la mejor campana candidata usando Campain_test.csv, "
            "los features del modelo XGBoost y escenarios de promocion/catalogo."
        )
    )
    parser.add_argument(
        "--input-file",
        default=str(DEFAULT_INPUT_FILE),
        help="CSV con product_id de productos candidatos. Default: Campain_test.csv",
    )
    parser.add_argument(
        "--output-prefix",
        default=str(DEFAULT_OUTPUT_PREFIX),
        help="Prefijo de salida. Default: model_outputs_clientco/Campaing_test_result",
    )
    parser.add_argument(
        "--max-products",
        type=int,
        default=1000,
        help="Maximo de productos a incluir desde Campain_test. Default: 1000.",
    )
    parser.add_argument(
        "--campaign-id",
        default="CAMPAING_TEST",
        help="ID sintetico para la campana candidata.",
    )
    parser.add_argument(
        "--campaign-number-year",
        type=int,
        default=18,
        help="Numero de campana del ano simulado para construir features. Default: 18.",
    )
    parser.add_argument(
        "--top-local-features",
        type=int,
        default=20,
        help="Numero de contribuciones XGBoost/TreeSHAP del mejor escenario.",
    )
    parser.add_argument(
        "--include-inactive",
        action="store_true",
        help="Incluye productos inactivos o discontinuados. Por defecto se excluyen.",
    )
    return parser.parse_args()


def load_campaign_test_pool(input_file, products, include_inactive=False):
    input_path = Path(input_file)
    if not input_path.exists():
        raise FileNotFoundError(f"No existe el archivo de candidatos: {input_path}")

    candidates = pd.read_csv(input_path)
    if "product_id" not in candidates.columns:
        raise ValueError("El archivo Campain_test debe tener una columna product_id.")

    candidates = candidates.drop_duplicates("product_id").copy()
    metadata_cols = ["product_id"] + [
        col
        for col in candidates.columns
        if col != "product_id" and col not in products.columns
    ]
    candidate_metadata = candidates[metadata_cols].copy()
    valid_ids = set(products["product_id"])
    invalid_ids = sorted(set(candidate_metadata["product_id"]) - valid_ids)
    if invalid_ids:
        raise ValueError(f"product_id no encontrados en maestro_productos.csv: {invalid_ids[:20]}")

    product_pool = products.merge(candidate_metadata, on="product_id", how="inner")
    excluded = product_pool[
        (product_pool["active_flag"] != 1) | (product_pool["discontinued_flag"] != 0)
    ].copy()
    if not include_inactive:
        product_pool = product_pool[
            (product_pool["active_flag"] == 1) & (product_pool["discontinued_flag"] == 0)
        ].copy()

    if product_pool.empty:
        raise ValueError("No hay productos activos disponibles en Campain_test.")

    if "selection_rank" in product_pool.columns:
        product_pool = product_pool.sort_values("selection_rank").reset_index(drop=True)
    else:
        product_pool = product_pool.sort_values("product_id").reset_index(drop=True)

    return product_pool, excluded


def prepare_trained_model(promotions, financials, products, catalog):
    historical_dataset = build_campaign_dataset(promotions, financials, products, catalog)
    feature_cols = [
        col
        for col in historical_dataset.columns
        if col not in {"campaign_id", TARGET_COL}
    ]
    assert_no_leakage(feature_cols)
    feature_cols, removed_cols = clean_feature_columns(historical_dataset, feature_cols)

    train_opt, validation, train_final, test = optimization_split(historical_dataset)
    best_params, best_threshold, optimization_results = optimize_model_for_f1(
        train_opt,
        validation,
        feature_cols,
    )
    model = fit_xgboost(train_final, feature_cols, best_params)
    model_context = {
        "feature_cols": feature_cols,
        "removed_cols": removed_cols,
        "best_params": best_params,
        "best_threshold": best_threshold,
        "optimization_results": optimization_results,
        "train_campaigns": len(train_final),
        "test_campaigns": len(test),
    }
    return model, model_context


def build_report_text(best_scenario, scenarios, contributions, product_pool, excluded, model_context, args):
    positive = contributions[contributions["contribution_log_odds"] > 0].head(8)
    negative = contributions[contributions["contribution_log_odds"] < 0].head(8)

    def contribution_lines(frame):
        if frame.empty:
            return ["- ninguna"]
        return [
            f"- {row.feature}: {row.contribution_log_odds:.4f}"
            for row in frame.itertuples(index=False)
        ]

    return "\n".join(
        [
            "CAMPAING TEST RESULT",
            "====================",
            "",
            "Objective:",
            "- Buscar la mejor campana candidata desde Campain_test.csv usando el modelo XGBoost y features pre-campana.",
            "",
            "Inputs:",
            f"- input_file: {args.input_file}",
            f"- productos candidatos activos usados: {len(product_pool)}",
            f"- productos excluidos por inactivos/discontinuados: {len(excluded) if not args.include_inactive else 0}",
            f"- max_products solicitado: {args.max_products}",
            f"- campaign_number_year simulado: {args.campaign_number_year}",
            f"- features del modelo: {len(model_context['feature_cols'])}",
            f"- features constantes removidas: {len(model_context['removed_cols'])}",
            "",
            "Model:",
            f"- train final historico: {model_context['train_campaigns']} campanas",
            f"- test historico reservado: {model_context['test_campaigns']} campanas",
            f"- threshold F1 seleccionado en validacion: {model_context['best_threshold']:.4f}",
            f"- parametros XGBoost: {model_context['best_params']}",
            "",
            "Best campaign:",
            f"- scenario_id: {best_scenario['scenario_id']}",
            f"- strategy: {best_scenario['strategy']}",
            f"- discount_policy: {best_scenario['discount_policy']}",
            f"- catalog_policy: {best_scenario['catalog_policy']}",
            f"- success_probability: {best_scenario['success_probability']:.4f}",
            f"- productos elegidos: {int(best_scenario['n_products'])}",
            f"- descuento promedio: {best_scenario['avg_discount_pct']:.2f}%",
            f"- visibilidad promedio esperada: {best_scenario['avg_expected_visibility_index']:.4f}",
            f"- participacion catalogo premium: {best_scenario['premium_catalog_share']:.4f}",
            f"- participacion catalogo alto: {best_scenario['alto_catalog_share']:.4f}",
            f"- share Fragancias: {best_scenario['fragancias_share']:.4f}",
            f"- share Belleza: {best_scenario['belleza_share']:.4f}",
            f"- share Economico: {best_scenario['economico_share']:.4f}",
            "",
            "Top positive feature contributions:",
            *contribution_lines(positive),
            "",
            "Top negative feature contributions:",
            *contribution_lines(negative),
            "",
            "Scenario search:",
            f"- escenarios evaluados: {len(scenarios)}",
            f"- mejor probabilidad: {scenarios['success_probability'].max():.4f}",
            f"- peor probabilidad: {scenarios['success_probability'].min():.4f}",
            "",
            "Generated outputs:",
            f"- {args.output_prefix}.csv",
            f"- {args.output_prefix}_by_market.csv",
            f"- {args.output_prefix}_catalogo.csv",
            f"- {args.output_prefix}_detail.csv",
            f"- {args.output_prefix}_scenario_ranking.csv",
            f"- {args.output_prefix}_feature_contributions.csv",
            f"- {args.output_prefix}_excluded_products.csv",
            f"- {args.output_prefix}.txt",
            "",
            "Caution:",
            "- La recomendacion es una busqueda heuristica con datos sinteticos.",
            "- El modelo estima probabilidad de exito de campana; no prueba causalidad.",
        ]
    ) + "\n"


def add_result_metadata(plan, best_scenario, product_pool, args):
    rank_cols = [
        col
        for col in [
            "product_id",
            "selection_rank",
            "random_seed",
            "candidate_generation_method",
            "selection_reason",
            "cluster_include_flag",
            "cluster_acceptance_cutoff",
            "success_affinity_score",
            "similarity_success_distance",
            "similarity_non_success_distance",
            "similarity_margin",
            "candidate_decision",
            "nearest_cluster_decision",
            "historical_reference_label",
            "historical_success_rate",
            "historical_success_score",
            "historical_avg_units",
            "historical_p90_units",
            "historical_max_units",
        ]
        if col in product_pool.columns
    ]
    metadata = product_pool[rank_cols].drop_duplicates("product_id")
    result = plan.merge(metadata, on="product_id", how="left", suffixes=("", "_campain_test"))
    result.insert(0, "recommended_catalog_rank", np.arange(1, len(result) + 1))
    result.insert(1, "campaign_id", args.campaign_id)
    result.insert(2, "campaign_number_year", args.campaign_number_year)
    result.insert(3, "success_probability", best_scenario["success_probability"])
    result.insert(4, "strategy", best_scenario["strategy"])
    result.insert(5, "discount_policy", best_scenario["discount_policy"])
    result.insert(6, "catalog_policy", best_scenario["catalog_policy"])

    preferred_cols = [
        "campaign_id",
        "campaign_number_year",
        "scenario_id",
        "success_probability",
        "recommended_catalog_rank",
        "selection_rank",
        "random_seed",
        "candidate_generation_method",
        "selection_reason",
        "success_affinity_score",
        "similarity_margin",
        "candidate_decision",
        "nearest_cluster_decision",
        "include_product_flag",
        "product_id",
        "sku",
        "brand",
        "segment",
        "category",
        "subcategory",
        "lifecycle_stage",
        "tipo_promocion",
        "discount_pct",
        "page_number",
        "catalog_section",
        "catalog_impact_category",
        "expected_visibility_index",
        "avg_regular_price",
        "avg_promo_price",
        "avg_unit_cost",
        "regular_price_base",
        "base_cost",
        "base_margin_pct",
        "historical_popularity_score",
        "brand_strength_score",
        "category_elasticity",
        "catalog_fit_score",
        "promo_sensitivity_score",
        "hero_product_flag",
        "discontinued_flag",
        "recommendation_score",
        "strategy",
        "discount_policy",
        "catalog_policy",
    ]
    ordered_cols = [col for col in preferred_cols if col in result.columns]
    remaining_cols = [col for col in result.columns if col not in ordered_cols]
    return result[ordered_cols + remaining_cols]


def make_clean_product_campaign_plan(result_plan, best_scenario, args):
    clean = pd.DataFrame(
        {
            "campaign_id": args.campaign_id,
            "campaign_number_global": CAMPAIGN_NUMBER_GLOBAL,
            "campaign_number_year": args.campaign_number_year,
            "product_id": result_plan["product_id"],
            "sku": result_plan["sku"],
            "brand": result_plan["brand"],
            "segment": result_plan["segment"],
            "category": result_plan["category"],
            "subcategory": result_plan["subcategory"],
            "product_lifecycle_stage": result_plan["lifecycle_stage"],
            "hero_product_flag": result_plan["hero_product_flag"].astype(int),
            "new_product_flag": result_plan["lifecycle_stage"].eq("nuevo").astype(int),
            "tipo_promocion": result_plan["tipo_promocion"],
            "discount_pct": result_plan["discount_pct"],
            "page_number": result_plan["page_number"].astype(int),
            "catalog_section": result_plan["catalog_section"],
            "catalog_impact_category": result_plan["catalog_impact_category"],
            "expected_visibility_index": result_plan["expected_visibility_index"],
            "success_probability": best_scenario["success_probability"],
        }
    )
    return clean.sort_values(["page_number", "product_id"]).reset_index(drop=True)


def make_clean_market_campaign_plan(market_plan, clean_product_plan, best_scenario, args):
    product_cols = [
        "product_id",
        "sku",
        "brand",
        "segment",
        "category",
        "subcategory",
        "product_lifecycle_stage",
        "hero_product_flag",
        "new_product_flag",
        "tipo_promocion",
        "page_number",
        "catalog_section",
        "catalog_impact_category",
    ]
    clean = market_plan[
        [
            "product_id",
            "market_id",
            "regular_price",
            "promo_price",
            "discount_pct",
            "unit_cost",
            "expected_visibility_index",
        ]
    ].merge(clean_product_plan[product_cols], on="product_id", how="left")
    clean.insert(0, "promo_id", clean.apply(lambda row: f"{args.campaign_id}_{row.product_id}_{row.market_id}", axis=1))
    clean.insert(1, "campaign_id", args.campaign_id)
    clean.insert(3, "campaign_number_global", CAMPAIGN_NUMBER_GLOBAL)
    clean.insert(4, "campaign_number_year", args.campaign_number_year)
    clean.insert(7, "market_name", clean["market_id"].map(MARKET_NAME_BY_ID))
    clean["success_probability"] = best_scenario["success_probability"]
    clean = clean[
        [
            "promo_id",
            "campaign_id",
            "product_id",
            "market_id",
            "campaign_number_global",
            "campaign_number_year",
            "brand",
            "segment",
            "market_name",
            "tipo_promocion",
            "category",
            "subcategory",
            "product_lifecycle_stage",
            "hero_product_flag",
            "new_product_flag",
            "regular_price",
            "promo_price",
            "discount_pct",
            "unit_cost",
            "page_number",
            "catalog_section",
            "catalog_impact_category",
            "expected_visibility_index",
            "success_probability",
        ]
    ]
    return clean.sort_values(["product_id", "market_id"]).reset_index(drop=True)


def make_clean_catalog(clean_product_plan):
    return clean_product_plan[
        [
            "campaign_id",
            "product_id",
            "page_number",
            "catalog_section",
            "catalog_impact_category",
        ]
    ].copy()


def main():
    args = parse_args()
    output_prefix = Path(args.output_prefix)
    output_prefix.parent.mkdir(exist_ok=True)

    promotions, financials, products, catalog = load_data()
    product_pool, excluded = load_campaign_test_pool(
        args.input_file,
        products,
        include_inactive=args.include_inactive,
    )
    max_products = min(args.max_products, len(product_pool))
    scenario_args = Namespace(
        campaign_id=args.campaign_id,
        campaign_number_year=args.campaign_number_year,
        max_products=max_products,
        top_local_features=args.top_local_features,
    )

    model, model_context = prepare_trained_model(promotions, financials, products, catalog)
    historical_data = (promotions, financials, products, catalog)
    scenario_records = []
    scenario_artifacts = {}

    for scenario in scenario_templates():
        plan, market_plan, scenario_promotions, scenario_financials, scenario_catalog = build_scenario_data(
            product_pool,
            scenario,
            scenario_args,
        )
        probability, scenario_row = score_scenario(
            model,
            model_context["feature_cols"],
            historical_data,
            (scenario_promotions, scenario_financials, scenario_catalog),
            scenario_args,
        )
        scenario_records.append(scenario_summary(scenario, plan, probability))
        scenario_artifacts[scenario["scenario_id"]] = {
            "plan": plan,
            "market_plan": market_plan,
            "scenario_row": scenario_row,
        }

    scenarios = pd.DataFrame(scenario_records).sort_values(
        "success_probability",
        ascending=False,
    ).reset_index(drop=True)
    best_scenario = scenarios.iloc[0].to_dict()
    best_artifacts = scenario_artifacts[best_scenario["scenario_id"]]
    contributions = compute_feature_contributions(
        model,
        model_context["feature_cols"],
        best_artifacts["scenario_row"],
        args.top_local_features,
    )
    result_plan = add_result_metadata(
        best_artifacts["plan"],
        best_scenario,
        product_pool,
        scenario_args,
    )
    detailed_market_plan = best_artifacts["market_plan"].merge(
        result_plan[
            [
                "product_id",
                "sku",
                "brand",
                "category",
                "segment",
                "tipo_promocion",
                "page_number",
                "catalog_section",
                "catalog_impact_category",
            ]
        ],
        on="product_id",
        how="left",
    )
    detailed_market_plan.insert(0, "campaign_id", scenario_args.campaign_id)
    detailed_market_plan.insert(1, "campaign_number_year", scenario_args.campaign_number_year)
    detailed_market_plan.insert(3, "success_probability", best_scenario["success_probability"])

    clean_product_plan = make_clean_product_campaign_plan(
        result_plan,
        best_scenario,
        scenario_args,
    )
    clean_market_plan = make_clean_market_campaign_plan(
        best_artifacts["market_plan"],
        clean_product_plan,
        best_scenario,
        scenario_args,
    )
    clean_catalog = make_clean_catalog(clean_product_plan)

    report = build_report_text(
        best_scenario,
        scenarios,
        contributions,
        product_pool,
        excluded,
        model_context,
        args,
    )

    clean_product_plan.to_csv(f"{output_prefix}.csv", index=False)
    clean_market_plan.to_csv(f"{output_prefix}_by_market.csv", index=False)
    clean_catalog.to_csv(f"{output_prefix}_catalogo.csv", index=False)
    result_plan.to_csv(f"{output_prefix}_detail.csv", index=False)
    scenarios.to_csv(f"{output_prefix}_scenario_ranking.csv", index=False)
    contributions.to_csv(f"{output_prefix}_feature_contributions.csv", index=False)
    excluded.to_csv(f"{output_prefix}_excluded_products.csv", index=False)
    Path(f"{output_prefix}.txt").write_text(report, encoding="utf-8")

    print(report)


if __name__ == "__main__":
    main()
