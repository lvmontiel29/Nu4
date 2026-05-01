import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd

from train_xgboost_campaign_success import (
    OUTPUT_DIR,
    TARGET_COL,
    assert_no_leakage,
    build_campaign_dataset,
    clean_feature_columns,
    fit_xgboost,
    load_data,
    temporal_split,
)


MARKETS = [
    {"market_id": "Norte", "market_name": "Norte", "price_index": 1.03, "cost_index": 1.03},
    {"market_id": "Centro", "market_name": "Centro", "price_index": 1.00, "cost_index": 1.00},
    {"market_id": "Occidente", "market_name": "Occidente", "price_index": 0.99, "cost_index": 1.01},
    {"market_id": "Sur", "market_name": "Sur", "price_index": 0.94, "cost_index": 0.97},
    {"market_id": "Bajio", "market_name": "Bajio", "price_index": 0.96, "cost_index": 0.98},
    {"market_id": "Sureste", "market_name": "Sureste", "price_index": 0.95, "cost_index": 0.99},
]

PROMO_TYPES = [
    "Descuento directo",
    "2x1",
    "3x2",
    "Precio especial",
    "Bundle",
    "Regalo con compra",
    "Lanzamiento",
    "Catalogo destacado",
]

SEGMENT_DISCOUNT_ADJUSTMENT = {
    "Economico": 4.0,
    "Medio": 1.5,
    "Premium": -2.0,
    "Lujo": -5.0,
}

RECOMMENDER_OUTPUT_FILES = [
    "campaign_recommendation_scenarios.csv",
    "campaign_recommendation_best_plan.csv",
    "campaign_recommendation_best_plan_by_market.csv",
    "campaign_recommendation_feature_contributions.csv",
    "campaign_recommendation_report.txt",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Recomienda productos, promociones, descuentos y posicion en catalogo para una campana candidata."
    )
    parser.add_argument(
        "--product-ids",
        default="",
        help="Lista separada por comas de product_id. Ejemplo: P0001,P0002,P0003",
    )
    parser.add_argument(
        "--product-list-file",
        default="",
        help="CSV/TXT con product_id. Si es CSV debe tener columna product_id; si es TXT puede ser un id por linea.",
    )
    parser.add_argument(
        "--max-products",
        type=int,
        default=700,
        help="Numero maximo de productos a incluir en la campana recomendada.",
    )
    parser.add_argument(
        "--campaign-number-year",
        type=int,
        default=10,
        help="Numero de campana dentro del ano para simular estacionalidad operativa.",
    )
    parser.add_argument(
        "--campaign-id",
        default="CANDIDATE_001",
        help="Identificador de la campana candidata.",
    )
    parser.add_argument(
        "--top-local-features",
        type=int,
        default=20,
        help="Numero de contribuciones SHAP-like a guardar para el mejor escenario.",
    )
    return parser.parse_args()


def stable_seed(value):
    digest = hashlib.md5(value.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def clean_old_outputs():
    OUTPUT_DIR.mkdir(exist_ok=True)
    for file_name in RECOMMENDER_OUTPUT_FILES:
        output_file = OUTPUT_DIR / file_name
        if output_file.exists():
            output_file.unlink()


def read_requested_products(args, products):
    product_ids = []
    if args.product_ids.strip():
        product_ids.extend([item.strip() for item in args.product_ids.split(",") if item.strip()])

    if args.product_list_file:
        path = Path(args.product_list_file)
        if not path.exists():
            raise FileNotFoundError(f"No existe product-list-file: {path}")
        if path.suffix.lower() == ".csv":
            file_df = pd.read_csv(path)
            if "product_id" not in file_df.columns:
                raise ValueError("El CSV de productos debe tener una columna product_id.")
            product_ids.extend(file_df["product_id"].dropna().astype(str).tolist())
        else:
            product_ids.extend([line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()])

    product_ids = list(dict.fromkeys(product_ids))
    valid_ids = set(products["product_id"])
    invalid_ids = [product_id for product_id in product_ids if product_id not in valid_ids]
    if invalid_ids:
        raise ValueError(f"product_id no encontrados en maestro_productos.csv: {invalid_ids[:20]}")

    if product_ids:
        return products[products["product_id"].isin(product_ids)].copy(), "user_supplied"

    scored = products.copy()
    scored["default_candidate_score"] = (
        0.24 * scored["historical_popularity_score"]
        + 0.18 * scored["brand_strength_score"]
        + 0.16 * scored["catalog_fit_score"]
        + 0.15 * scored["promo_sensitivity_score"]
        + 0.12 * scored["visual_appeal_score"]
        + 0.10 * scored["category_elasticity"] / scored["category_elasticity"].max()
        + 0.05 * scored["hero_product_flag"]
        - 0.25 * scored["discontinued_flag"]
    )
    return scored.sort_values("default_candidate_score", ascending=False).head(max(args.max_products * 2, args.max_products)).copy(), "auto_top_products"


def scenario_templates():
    strategies = [
        {
            "strategy": "fragancias_belleza_visible",
            "base_discount": 28,
            "promo_probs": {
                "Catalogo destacado": 0.26,
                "3x2": 0.22,
                "Descuento directo": 0.20,
                "Precio especial": 0.16,
                "Regalo con compra": 0.10,
                "Bundle": 0.06,
            },
            "boost_categories": {"Fragancias": 0.34, "Belleza": 0.24, "Cuidado Personal": 0.10},
            "boost_segments": {"Economico": 0.04, "Medio": 0.08, "Premium": 0.04},
            "premium_share": 0.08,
            "alto_share": 0.24,
            "medio_share": 0.42,
        },
        {
            "strategy": "valor_economico",
            "base_discount": 36,
            "promo_probs": {
                "2x1": 0.26,
                "3x2": 0.26,
                "Descuento directo": 0.22,
                "Precio especial": 0.16,
                "Bundle": 0.10,
            },
            "boost_categories": {"Fragancias": 0.12, "Belleza": 0.10, "Cuidado Personal": 0.08, "Alimentos": 0.08},
            "boost_segments": {"Economico": 0.26, "Medio": 0.14},
            "premium_share": 0.05,
            "alto_share": 0.18,
            "medio_share": 0.45,
        },
        {
            "strategy": "balance_alto_fit",
            "base_discount": 24,
            "promo_probs": {
                "Precio especial": 0.24,
                "Descuento directo": 0.22,
                "Catalogo destacado": 0.18,
                "3x2": 0.14,
                "Bundle": 0.12,
                "Regalo con compra": 0.10,
            },
            "boost_categories": {"Fragancias": 0.12, "Belleza": 0.12, "Cuidado Personal": 0.10, "Moda": 0.06},
            "boost_segments": {"Economico": 0.05, "Medio": 0.10, "Premium": 0.08},
            "premium_share": 0.06,
            "alto_share": 0.20,
            "medio_share": 0.44,
        },
        {
            "strategy": "premium_visible",
            "base_discount": 18,
            "promo_probs": {
                "Catalogo destacado": 0.36,
                "Regalo con compra": 0.22,
                "Precio especial": 0.18,
                "Bundle": 0.12,
                "Descuento directo": 0.12,
            },
            "boost_categories": {"Fragancias": 0.20, "Belleza": 0.12, "Accesorios": 0.10, "Moda": 0.08},
            "boost_segments": {"Premium": 0.24, "Lujo": 0.18, "Medio": 0.04},
            "premium_share": 0.10,
            "alto_share": 0.26,
            "medio_share": 0.38,
        },
        {
            "strategy": "lanzamientos_hero",
            "base_discount": 22,
            "promo_probs": {
                "Lanzamiento": 0.34,
                "Catalogo destacado": 0.28,
                "Precio especial": 0.16,
                "Regalo con compra": 0.12,
                "Descuento directo": 0.10,
            },
            "boost_categories": {"Fragancias": 0.14, "Belleza": 0.12, "Cuidado Personal": 0.08},
            "boost_segments": {"Medio": 0.08, "Premium": 0.10},
            "premium_share": 0.09,
            "alto_share": 0.25,
            "medio_share": 0.40,
            "boost_new_hero": 0.24,
        },
    ]

    discount_policies = [
        {"discount_policy": "conservador", "discount_shift": -5},
        {"discount_policy": "base", "discount_shift": 0},
        {"discount_policy": "agresivo", "discount_shift": 5},
    ]
    catalog_policies = [
        {"catalog_policy": "estandar", "premium_mult": 0.75, "alto_mult": 0.85},
        {"catalog_policy": "visible", "premium_mult": 1.00, "alto_mult": 1.00},
        {"catalog_policy": "premium", "premium_mult": 1.35, "alto_mult": 1.20},
    ]

    scenarios = []
    for strategy in strategies:
        for discount_policy in discount_policies:
            for catalog_policy in catalog_policies:
                scenario = {**strategy, **discount_policy, **catalog_policy}
                scenario["scenario_id"] = (
                    f"{strategy['strategy']}__{discount_policy['discount_policy']}__{catalog_policy['catalog_policy']}"
                )
                scenarios.append(scenario)
    return scenarios


def product_score(products, scenario):
    category_boost = products["category"].map(scenario.get("boost_categories", {})).fillna(0)
    segment_boost = products["segment"].map(scenario.get("boost_segments", {})).fillna(0)
    new_hero_boost = scenario.get("boost_new_hero", 0) * (
        products["hero_product_flag"] * 0.65
        + products["lifecycle_stage"].isin(["nuevo", "crecimiento"]).astype(float) * 0.35
    )
    normalized_elasticity = products["category_elasticity"] / products["category_elasticity"].max()
    score = (
        0.22 * products["historical_popularity_score"]
        + 0.16 * products["brand_strength_score"]
        + 0.18 * products["catalog_fit_score"]
        + 0.14 * products["promo_sensitivity_score"]
        + 0.10 * products["visual_appeal_score"]
        + 0.10 * normalized_elasticity
        + 0.05 * products["hero_product_flag"]
        + 0.05 * products["repeat_purchase_score"]
        + category_boost
        + segment_boost
        + new_hero_boost
        - 0.30 * products["discontinued_flag"]
    )
    return score


def choose_promo_types(selected_products, scenario):
    promo_probs = scenario["promo_probs"]
    promo_types = list(promo_probs.keys())
    probabilities = np.array([promo_probs[promo_type] for promo_type in promo_types], dtype=float)
    probabilities = probabilities / probabilities.sum()
    rng = np.random.default_rng(stable_seed(scenario["scenario_id"]))
    chosen = rng.choice(promo_types, size=len(selected_products), p=probabilities)

    new_mask = selected_products["lifecycle_stage"].isin(["nuevo"]).to_numpy()
    hero_mask = selected_products["hero_product_flag"].to_numpy() == 1
    catalog_fit_mask = selected_products["catalog_fit_score"].to_numpy() >= selected_products["catalog_fit_score"].quantile(0.80)
    chosen = np.where(new_mask & (rng.random(len(selected_products)) < 0.45), "Lanzamiento", chosen)
    chosen = np.where((hero_mask | catalog_fit_mask) & (rng.random(len(selected_products)) < 0.25), "Catalogo destacado", chosen)
    return chosen


def discount_for_products(selected_products, promo_types, scenario):
    base_by_type = {
        "Descuento directo": scenario["base_discount"],
        "2x1": 50,
        "3x2": 33,
        "Precio especial": scenario["base_discount"] - 4,
        "Bundle": scenario["base_discount"] - 6,
        "Regalo con compra": 12,
        "Lanzamiento": 16,
        "Catalogo destacado": scenario["base_discount"] - 8,
    }
    base = np.array([base_by_type[promo_type] for promo_type in promo_types], dtype=float)
    discount = (
        base
        + scenario["discount_shift"]
        + selected_products["segment"].map(SEGMENT_DISCOUNT_ADJUSTMENT).fillna(0).to_numpy()
        + (selected_products["promo_sensitivity_score"].to_numpy() - 0.50) * 8
        + (selected_products["category_elasticity"].to_numpy() - 1.00) * 3
    )
    discount = np.where(np.array(promo_types) == "Regalo con compra", np.clip(discount, 0, 20), discount)
    discount = np.where(np.array(promo_types) == "Lanzamiento", np.clip(discount, 4, 24), discount)
    discount = np.where(np.array(promo_types) == "Catalogo destacado", np.clip(discount, 4, 30), discount)
    return np.round(np.clip(discount, 0, 55), 2)


def assign_catalog(selected_products, scenario):
    n_products = len(selected_products)
    premium_n = int(math.ceil(n_products * scenario["premium_share"] * scenario["premium_mult"]))
    alto_n = int(math.ceil(n_products * scenario["alto_share"] * scenario["alto_mult"]))
    medio_n = int(math.ceil(n_products * scenario["medio_share"]))
    premium_n = min(premium_n, n_products)
    alto_n = min(alto_n, max(n_products - premium_n, 0))
    medio_n = min(medio_n, max(n_products - premium_n - alto_n, 0))

    impact = np.array(["bajo"] * n_products, dtype=object)
    impact[:premium_n] = "premium"
    impact[premium_n : premium_n + alto_n] = "alto"
    impact[premium_n + alto_n : premium_n + alto_n + medio_n] = "medio"

    page_number = np.empty(n_products, dtype=int)
    for idx, impact_value in enumerate(impact):
        if impact_value == "premium":
            page_number[idx] = 1 + (idx % 8)
        elif impact_value == "alto":
            page_number[idx] = 9 + ((idx - premium_n) % 22)
        elif impact_value == "medio":
            page_number[idx] = 31 + ((idx - premium_n - alto_n) % 45)
        else:
            page_number[idx] = 76 + ((idx - premium_n - alto_n - medio_n) % 45)

    section = np.select(
        [page_number <= 30, page_number <= 80],
        ["inicio", "medio"],
        default="fin",
    )
    impact_mult = pd.Series(impact).map({"bajo": 0.75, "medio": 1.00, "alto": 1.25, "premium": 1.60}).to_numpy()
    page_score = 1 - (page_number - 1) / 119
    visibility = np.clip((0.20 + 1.18 * page_score) * impact_mult, 0.05, 2.20)
    return page_number, section, impact, np.round(visibility, 4)


def build_scenario_data(products_pool, scenario, args):
    candidate_products = products_pool.copy()
    candidate_products["recommendation_score"] = product_score(candidate_products, scenario)
    selected = (
        candidate_products.sort_values("recommendation_score", ascending=False)
        .head(min(args.max_products, len(candidate_products)))
        .reset_index(drop=True)
    )
    if selected.empty:
        raise ValueError("No hay productos candidatos para recomendar.")

    promo_types = choose_promo_types(selected, scenario)
    discounts = discount_for_products(selected, promo_types, scenario)
    page_number, catalog_section, catalog_impact, visibility = assign_catalog(selected, scenario)

    plan = selected[
        [
            "product_id",
            "sku",
            "brand",
            "segment",
            "category",
            "subcategory",
            "lifecycle_stage",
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
        ]
    ].copy()
    plan["tipo_promocion"] = promo_types
    plan["discount_pct"] = discounts
    plan["page_number"] = page_number
    plan["catalog_section"] = catalog_section
    plan["catalog_impact_category"] = catalog_impact
    plan["expected_visibility_index"] = visibility

    market_rows = []
    promotion_rows = []
    financial_rows = []
    catalog_rows = []
    campaign_id = args.campaign_id
    campaign_number_global = 91
    campaign_number_year = args.campaign_number_year
    price_inflation = 1 + 0.035 * 5
    cost_inflation = 1 + 0.025 * 5

    for product in plan.itertuples(index=False):
        catalog_rows.append(
            {
                "campaign_id": campaign_id,
                "product_id": product.product_id,
                "page_number": int(product.page_number),
                "catalog_section": product.catalog_section,
                "catalog_impact_category": product.catalog_impact_category,
            }
        )
        for market in MARKETS:
            regular_price = product.regular_price_base * price_inflation * market["price_index"]
            promo_price = regular_price * (1 - product.discount_pct / 100)
            unit_cost = product.base_cost * cost_inflation * market["cost_index"]
            promo_id = f"{campaign_id}_{product.product_id}_{market['market_id']}"

            promotion_rows.append(
                {
                    "promo_id": promo_id,
                    "campaign_id": campaign_id,
                    "product_id": product.product_id,
                    "market_id": market["market_id"],
                    "campaign_number_global": campaign_number_global,
                    "campaign_number_year": campaign_number_year,
                    "brand": product.brand,
                    "segment": product.segment,
                    "market_name": market["market_name"],
                    "tipo_promocion": product.tipo_promocion,
                    "category": product.category,
                    "subcategory": product.subcategory,
                    "product_lifecycle_stage": product.lifecycle_stage,
                    "hero_product_flag": product.hero_product_flag,
                    "new_product_flag": int(product.lifecycle_stage == "nuevo"),
                    "unidades_vendidas": 0,
                    "promocion_exitosa_flag": 0,
                }
            )
            financial_rows.append(
                {
                    "promo_id": promo_id,
                    "campaign_id": campaign_id,
                    "product_id": product.product_id,
                    "market_id": market["market_id"],
                    "regular_price": round(regular_price, 2),
                    "promo_price": round(promo_price, 2),
                    "discount_pct": product.discount_pct,
                    "unit_cost": round(unit_cost, 2),
                    "expected_visibility_index": product.expected_visibility_index,
                }
            )
            market_rows.append(
                {
                    "scenario_id": scenario["scenario_id"],
                    "product_id": product.product_id,
                    "market_id": market["market_id"],
                    "regular_price": round(regular_price, 2),
                    "promo_price": round(promo_price, 2),
                    "discount_pct": product.discount_pct,
                    "unit_cost": round(unit_cost, 2),
                    "expected_visibility_index": product.expected_visibility_index,
                }
            )

    market_plan = pd.DataFrame(market_rows)
    plan["avg_regular_price"] = market_plan.groupby("product_id")["regular_price"].mean().reindex(plan["product_id"]).to_numpy()
    plan["avg_promo_price"] = market_plan.groupby("product_id")["promo_price"].mean().reindex(plan["product_id"]).to_numpy()
    plan["avg_unit_cost"] = market_plan.groupby("product_id")["unit_cost"].mean().reindex(plan["product_id"]).to_numpy()
    plan.insert(0, "scenario_id", scenario["scenario_id"])
    plan.insert(1, "include_product_flag", 1)

    return (
        plan,
        market_plan,
        pd.DataFrame(promotion_rows),
        pd.DataFrame(financial_rows),
        pd.DataFrame(catalog_rows),
    )


def score_scenario(model, feature_cols, historical_data, scenario_data, args):
    promotions, financials, products, catalog = historical_data
    scenario_promotions, scenario_financials, scenario_catalog = scenario_data
    combined_promotions = pd.concat([promotions, scenario_promotions], ignore_index=True)
    combined_financials = pd.concat([financials, scenario_financials], ignore_index=True)
    combined_catalog = pd.concat([catalog, scenario_catalog], ignore_index=True)
    combined_dataset = build_campaign_dataset(combined_promotions, combined_financials, products, combined_catalog)
    scenario_row = combined_dataset[combined_dataset["campaign_id"] == args.campaign_id].copy()
    if len(scenario_row) != 1:
        raise ValueError("No se pudo construir una fila unica para la campana candidata.")
    probability = float(model.predict_proba(scenario_row[feature_cols])[:, 1][0])
    return probability, scenario_row


def scenario_summary(scenario, plan, probability):
    summary = {
        "scenario_id": scenario["scenario_id"],
        "strategy": scenario["strategy"],
        "discount_policy": scenario["discount_policy"],
        "catalog_policy": scenario["catalog_policy"],
        "success_probability": probability,
        "n_products": len(plan),
        "avg_discount_pct": float(plan["discount_pct"].mean()),
        "avg_expected_visibility_index": float(plan["expected_visibility_index"].mean()),
        "premium_catalog_share": float((plan["catalog_impact_category"] == "premium").mean()),
        "alto_catalog_share": float((plan["catalog_impact_category"] == "alto").mean()),
        "fragancias_share": float((plan["category"] == "Fragancias").mean()),
        "belleza_share": float((plan["category"] == "Belleza").mean()),
        "economico_share": float((plan["segment"] == "Economico").mean()),
        "premium_lujo_share": float(plan["segment"].isin(["Premium", "Lujo"]).mean()),
        "hero_product_share": float(plan["hero_product_flag"].mean()),
        "new_or_growth_share": float(plan["lifecycle_stage"].isin(["nuevo", "crecimiento"]).mean()),
        "avg_promo_price": float(plan["avg_promo_price"].mean()),
        "avg_unit_cost": float(plan["avg_unit_cost"].mean()),
    }
    for promo_type in PROMO_TYPES:
        summary[f"promo_type_share_{promo_type}"] = float((plan["tipo_promocion"] == promo_type).mean())
    return summary


def compute_feature_contributions(model, feature_cols, scenario_row, top_n):
    import xgboost as xgb

    dmatrix = xgb.DMatrix(scenario_row[feature_cols], feature_names=feature_cols)
    contributions = model.get_booster().predict(dmatrix, pred_contribs=True)[0]
    shap_values = contributions[:-1]
    base_value = float(contributions[-1])
    probability = float(model.predict_proba(scenario_row[feature_cols])[:, 1][0])
    order = np.argsort(np.abs(shap_values))[::-1][:top_n]
    rows = []
    for rank, feature_index in enumerate(order, start=1):
        shap_value = float(shap_values[feature_index])
        rows.append(
            {
                "rank": rank,
                "feature": feature_cols[feature_index],
                "feature_value": float(scenario_row.iloc[0][feature_cols[feature_index]]),
                "contribution_log_odds": shap_value,
                "contribution_direction": "empuja_a_exitosa" if shap_value > 0 else "empuja_a_no_exitosa",
                "abs_contribution_log_odds": abs(shap_value),
                "base_value_log_odds": base_value,
                "scenario_success_probability": probability,
            }
        )
    return pd.DataFrame(rows)


def create_report(best_scenario, scenarios, contributions, product_source, requested_count, feature_count, removed_cols):
    positive = contributions[contributions["contribution_log_odds"] > 0].head(8)
    negative = contributions[contributions["contribution_log_odds"] < 0].head(8)
    positive_lines = [
        f"- {row.feature}: {row.contribution_log_odds:.4f}"
        for row in positive.itertuples(index=False)
    ]
    negative_lines = [
        f"- {row.feature}: {row.contribution_log_odds:.4f}"
        for row in negative.itertuples(index=False)
    ]

    return "\n".join(
        [
            "CAMPAIGN RECOMMENDATION REPORT",
            "==============================",
            "",
            "Objective:",
            "- Recomendar productos, promociones, descuentos y posicion en catalogo para maximizar la probabilidad de campana exitosa.",
            "",
            "Method:",
            "- Entrena el mismo XGBoost anti-leakage usado para clasificar campanas exitosas.",
            "- Genera escenarios heurísticos de portafolio, descuento y catalogo.",
            "- Puntua cada escenario con probabilidad de exito y explica el mejor con contribuciones TreeSHAP de XGBoost.",
            "",
            "Inputs:",
            f"- fuente de productos: {product_source}",
            f"- productos candidatos recibidos/usados como pool: {requested_count}",
            f"- features del modelo usadas para puntuar: {feature_count}",
            f"- features constantes removidas: {len(removed_cols)}",
            "",
            "Best scenario:",
            f"- scenario_id: {best_scenario['scenario_id']}",
            f"- strategy: {best_scenario['strategy']}",
            f"- discount_policy: {best_scenario['discount_policy']}",
            f"- catalog_policy: {best_scenario['catalog_policy']}",
            f"- success_probability: {best_scenario['success_probability']:.4f}",
            f"- n_products: {int(best_scenario['n_products'])}",
            f"- avg_discount_pct: {best_scenario['avg_discount_pct']:.2f}",
            f"- avg_expected_visibility_index: {best_scenario['avg_expected_visibility_index']:.4f}",
            f"- premium_catalog_share: {best_scenario['premium_catalog_share']:.4f}",
            f"- fragancias_share: {best_scenario['fragancias_share']:.4f}",
            f"- belleza_share: {best_scenario['belleza_share']:.4f}",
            f"- economico_share: {best_scenario['economico_share']:.4f}",
            "",
            "Top positive contributions for best scenario:",
            *(positive_lines if positive_lines else ["- ninguna"]),
            "",
            "Top negative contributions for best scenario:",
            *(negative_lines if negative_lines else ["- ninguna"]),
            "",
            "Scenario ranking:",
            f"- escenarios evaluados: {len(scenarios)}",
            f"- mejor probabilidad: {scenarios['success_probability'].max():.4f}",
            f"- peor probabilidad: {scenarios['success_probability'].min():.4f}",
            "",
            "Generated files:",
            "- campaign_recommendation_scenarios.csv",
            "- campaign_recommendation_best_plan.csv",
            "- campaign_recommendation_best_plan_by_market.csv",
            "- campaign_recommendation_feature_contributions.csv",
            "",
            "Caution:",
            "- Esto es un simulador/optimizador heuristico, no una prueba causal.",
            "- Las recomendaciones estan limitadas por las variables sinteticas disponibles y por solo 90 campanas historicas.",
        ]
    ) + "\n"


def main():
    args = parse_args()
    clean_old_outputs()
    promotions, financials, products, catalog = load_data()
    product_pool, product_source = read_requested_products(args, products)

    historical_campaign_dataset = build_campaign_dataset(promotions, financials, products, catalog)
    feature_cols = [
        col
        for col in historical_campaign_dataset.columns
        if col not in {"campaign_id", TARGET_COL}
    ]
    assert_no_leakage(feature_cols)
    feature_cols, removed_cols = clean_feature_columns(historical_campaign_dataset, feature_cols)
    train, _ = temporal_split(historical_campaign_dataset)
    model = fit_xgboost(train, feature_cols)

    scenario_records = []
    scenario_artifacts = {}
    historical_data = (promotions, financials, products, catalog)
    for scenario in scenario_templates():
        plan, market_plan, scenario_promotions, scenario_financials, scenario_catalog = build_scenario_data(
            product_pool,
            scenario,
            args,
        )
        probability, scenario_row = score_scenario(
            model,
            feature_cols,
            historical_data,
            (scenario_promotions, scenario_financials, scenario_catalog),
            args,
        )
        scenario_records.append(scenario_summary(scenario, plan, probability))
        scenario_artifacts[scenario["scenario_id"]] = {
            "plan": plan,
            "market_plan": market_plan,
            "scenario_row": scenario_row,
        }

    scenarios = pd.DataFrame(scenario_records).sort_values("success_probability", ascending=False).reset_index(drop=True)
    best_scenario = scenarios.iloc[0].to_dict()
    best_artifacts = scenario_artifacts[best_scenario["scenario_id"]]
    contributions = compute_feature_contributions(
        model,
        feature_cols,
        best_artifacts["scenario_row"],
        args.top_local_features,
    )
    report = create_report(
        best_scenario,
        scenarios,
        contributions,
        product_source,
        len(product_pool),
        len(feature_cols),
        removed_cols,
    )

    scenarios.to_csv(OUTPUT_DIR / "campaign_recommendation_scenarios.csv", index=False)
    best_artifacts["plan"].to_csv(OUTPUT_DIR / "campaign_recommendation_best_plan.csv", index=False)
    best_artifacts["market_plan"].to_csv(OUTPUT_DIR / "campaign_recommendation_best_plan_by_market.csv", index=False)
    contributions.to_csv(OUTPUT_DIR / "campaign_recommendation_feature_contributions.csv", index=False)
    (OUTPUT_DIR / "campaign_recommendation_report.txt").write_text(report, encoding="utf-8")

    print(report)
    print(f"Recommendation outputs escritos en: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
