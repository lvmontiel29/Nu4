import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd


SEED = 42
OUTPUT_DIR = Path("data_sintetica_clientco")

YEARS = list(range(2020, 2025))
CAMPAIGNS_PER_YEAR = 18
TOTAL_CAMPAIGNS = len(YEARS) * CAMPAIGNS_PER_YEAR
PRODUCTS_TOTAL = 1_200
PRODUCTS_PER_CAMPAIGN = 700
PROMO_ROWS_EXPECTED = TOTAL_CAMPAIGNS * PRODUCTS_PER_CAMPAIGN * 6
CATALOG_ROWS_EXPECTED = TOTAL_CAMPAIGNS * PRODUCTS_PER_CAMPAIGN

MARKETS = [
    {"market_id": "Norte", "market_name": "Norte", "base_multiplier": 1.17, "share_prior": 0.21, "price_index": 1.03},
    {"market_id": "Centro", "market_name": "Centro", "base_multiplier": 1.22, "share_prior": 0.25, "price_index": 1.00},
    {"market_id": "Occidente", "market_name": "Occidente", "base_multiplier": 1.05, "share_prior": 0.17, "price_index": 0.99},
    {"market_id": "Sur", "market_name": "Sur", "base_multiplier": 0.90, "share_prior": 0.12, "price_index": 0.94},
    {"market_id": "Bajio", "market_name": "Bajio", "base_multiplier": 0.93, "share_prior": 0.11, "price_index": 0.96},
    {"market_id": "Sureste", "market_name": "Sureste", "base_multiplier": 0.98, "share_prior": 0.14, "price_index": 0.95},
]
MARKET_IDS = [m["market_id"] for m in MARKETS]
MARKET_NAMES = {m["market_id"]: m["market_name"] for m in MARKETS}
MARKET_MULTIPLIER = {m["market_id"]: m["base_multiplier"] for m in MARKETS}
MARKET_SHARE_PRIOR = {m["market_id"]: m["share_prior"] for m in MARKETS}
MARKET_PRICE_INDEX = {m["market_id"]: m["price_index"] for m in MARKETS}
MARKET_FIT_COLUMNS = {
    "Norte": "market_fit_norte",
    "Centro": "market_fit_centro",
    "Occidente": "market_fit_occidente",
    "Sur": "market_fit_sur",
    "Bajio": "market_fit_bajio",
    "Sureste": "market_fit_sureste",
}

CATEGORIES = [
    "Belleza",
    "Cuidado Personal",
    "Hogar",
    "Moda",
    "Fragancias",
    "Salud",
    "Alimentos",
    "Accesorios",
]
CATEGORY_WEIGHTS = np.array([0.18, 0.17, 0.14, 0.12, 0.13, 0.09, 0.09, 0.08])
CATEGORY_WEIGHTS = CATEGORY_WEIGHTS / CATEGORY_WEIGHTS.sum()

SEGMENTS = ["Economico", "Medio", "Premium", "Lujo"]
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

BRANDS = [
    "AlbaNova",
    "Brilla",
    "CasaViva",
    "Dalia",
    "Essenza",
    "Fiora",
    "Glamora",
    "Hera",
    "Ikal",
    "Juno",
    "Koral",
    "Liria",
    "Marea",
    "NaturaSol",
    "Oasis",
    "Prisma",
    "Quira",
    "Ritual",
    "Savia",
    "Terra",
    "Umbra",
    "Vera",
    "Wara",
    "Xima",
    "Yara",
    "Zafira",
    "Aurea",
    "Boreal",
    "Croma",
    "Domo",
    "Eira",
    "Forma",
]

SUBCATEGORIES = {
    "Belleza": ["maquillaje", "skincare", "cabello", "unas", "brochas"],
    "Cuidado Personal": ["corporal", "higiene", "capilar", "oral", "dermocuidado"],
    "Hogar": ["limpieza", "cocina", "organizacion", "decoracion", "textiles"],
    "Moda": ["ropa_mujer", "ropa_hombre", "calzado", "ropa_interior", "temporada"],
    "Fragancias": ["perfume_mujer", "perfume_hombre", "body_mist", "sets", "ambiental"],
    "Salud": ["vitaminas", "bienestar", "botiquin", "cuidado_piel", "suplementos"],
    "Alimentos": ["snacks", "bebidas", "despensa", "saludables", "temporada"],
    "Accesorios": ["bolsas", "joyeria", "relojes", "tecnologia", "viaje"],
}

CATEGORY_MULTIPLIER = {
    "Belleza": 1.20,
    "Cuidado Personal": 1.16,
    "Hogar": 0.92,
    "Moda": 0.98,
    "Fragancias": 1.24,
    "Salud": 0.88,
    "Alimentos": 0.94,
    "Accesorios": 0.97,
}
CATEGORY_ELASTICITY_BASE = {
    "Belleza": 1.33,
    "Cuidado Personal": 1.25,
    "Hogar": 0.92,
    "Moda": 1.08,
    "Fragancias": 1.42,
    "Salud": 0.78,
    "Alimentos": 0.86,
    "Accesorios": 1.03,
}
CATEGORY_BASE_PRICE = {
    "Belleza": 210,
    "Cuidado Personal": 160,
    "Hogar": 260,
    "Moda": 390,
    "Fragancias": 520,
    "Salud": 230,
    "Alimentos": 120,
    "Accesorios": 340,
}
SEGMENT_PRICE_FACTOR = {"Economico": 0.62, "Medio": 1.00, "Premium": 1.78, "Lujo": 3.10}
SEGMENT_PRICE_REFERENCE = {"Economico": 145, "Medio": 290, "Premium": 620, "Lujo": 1_150}
SEGMENT_DISCOUNT_RESPONSE = {"Economico": 1.22, "Medio": 1.08, "Premium": 0.92, "Lujo": 0.72}
SEGMENT_BASE_MARGIN = {"Economico": 0.34, "Medio": 0.43, "Premium": 0.53, "Lujo": 0.61}

SEASONALITY_BY_MONTH = {
    1: "normal",
    2: "normal",
    3: "normal",
    4: "dia_madres",
    5: "dia_madres",
    6: "verano",
    7: "verano",
    8: "regreso_clases",
    9: "normal",
    10: "normal",
    11: "navidad",
    12: "fin_ano",
}
SEASONALITY_MULTIPLIER = {
    "normal": 1.00,
    "regreso_clases": 1.08,
    "verano": 1.12,
    "navidad": 1.28,
    "dia_madres": 1.20,
    "fin_ano": 1.18,
}
INTENSITY_MULTIPLIER = {"baja": 0.92, "media": 1.00, "alta": 1.18}
LIFECYCLE_MULTIPLIER = {"nuevo": 1.06, "crecimiento": 1.15, "maduro": 1.00, "declive": 0.78}
PROMO_TYPE_MULTIPLIER = {
    "Descuento directo": 1.03,
    "2x1": 1.33,
    "3x2": 1.24,
    "Precio especial": 1.12,
    "Bundle": 1.16,
    "Regalo con compra": 1.10,
    "Lanzamiento": 1.18,
    "Catalogo destacado": 1.27,
}
CATALOG_IMPACT_MULTIPLIER = {"bajo": 0.78, "medio": 1.00, "alto": 1.20, "premium": 1.48}

MARKET_CATEGORY_STRENGTH_BASE = {
    ("Norte", "Belleza"): 1.12,
    ("Norte", "Cuidado Personal"): 1.08,
    ("Norte", "Hogar"): 0.96,
    ("Norte", "Moda"): 1.04,
    ("Norte", "Fragancias"): 1.15,
    ("Norte", "Salud"): 0.92,
    ("Norte", "Alimentos"): 0.91,
    ("Norte", "Accesorios"): 1.06,
    ("Centro", "Belleza"): 1.18,
    ("Centro", "Cuidado Personal"): 1.14,
    ("Centro", "Hogar"): 1.05,
    ("Centro", "Moda"): 1.10,
    ("Centro", "Fragancias"): 1.20,
    ("Centro", "Salud"): 1.01,
    ("Centro", "Alimentos"): 0.98,
    ("Centro", "Accesorios"): 1.11,
    ("Occidente", "Belleza"): 1.05,
    ("Occidente", "Cuidado Personal"): 1.03,
    ("Occidente", "Hogar"): 1.00,
    ("Occidente", "Moda"): 1.02,
    ("Occidente", "Fragancias"): 1.08,
    ("Occidente", "Salud"): 0.96,
    ("Occidente", "Alimentos"): 1.02,
    ("Occidente", "Accesorios"): 1.00,
    ("Sur", "Belleza"): 0.90,
    ("Sur", "Cuidado Personal"): 0.94,
    ("Sur", "Hogar"): 0.88,
    ("Sur", "Moda"): 0.86,
    ("Sur", "Fragancias"): 0.92,
    ("Sur", "Salud"): 0.90,
    ("Sur", "Alimentos"): 1.03,
    ("Sur", "Accesorios"): 0.84,
    ("Bajio", "Belleza"): 0.95,
    ("Bajio", "Cuidado Personal"): 0.96,
    ("Bajio", "Hogar"): 0.97,
    ("Bajio", "Moda"): 0.92,
    ("Bajio", "Fragancias"): 0.95,
    ("Bajio", "Salud"): 0.94,
    ("Bajio", "Alimentos"): 0.98,
    ("Bajio", "Accesorios"): 0.89,
    ("Sureste", "Belleza"): 1.02,
    ("Sureste", "Cuidado Personal"): 1.01,
    ("Sureste", "Hogar"): 0.92,
    ("Sureste", "Moda"): 0.95,
    ("Sureste", "Fragancias"): 1.04,
    ("Sureste", "Salud"): 0.95,
    ("Sureste", "Alimentos"): 1.08,
    ("Sureste", "Accesorios"): 0.93,
}


def _clip(series_or_array, lower, upper):
    return np.clip(series_or_array, lower, upper)


def _season_category_multiplier(seasonality_group, category):
    boosts = {
        "normal": {},
        "regreso_clases": {"Moda": 1.18, "Accesorios": 1.12, "Alimentos": 1.08},
        "verano": {"Belleza": 1.10, "Cuidado Personal": 1.08, "Moda": 1.12, "Fragancias": 1.08},
        "navidad": {"Fragancias": 1.35, "Belleza": 1.22, "Accesorios": 1.18, "Hogar": 1.10},
        "dia_madres": {"Belleza": 1.30, "Fragancias": 1.28, "Accesorios": 1.12},
        "fin_ano": {"Fragancias": 1.22, "Belleza": 1.14, "Hogar": 1.12, "Alimentos": 1.16},
    }
    return boosts.get(seasonality_group, {}).get(category, 1.0)


def _campaign_lifecycle_stage(age_months):
    conditions = [
        age_months <= 12,
        (age_months > 12) & (age_months <= 36),
        (age_months > 36) & (age_months <= 96),
    ]
    return np.select(conditions, ["nuevo", "crecimiento", "maduro"], default="declive")


def create_campaigns(rng):
    campaigns = []
    campaign_number_global = 1

    for year in YEARS:
        for campaign_number_year in range(1, CAMPAIGNS_PER_YEAR + 1):
            start_offset = int(round((campaign_number_year - 1) * 365 / CAMPAIGNS_PER_YEAR))
            start_date = date(year, 1, 1) + timedelta(days=start_offset)
            end_date = start_date + timedelta(days=17)
            month = start_date.month
            base_season = SEASONALITY_BY_MONTH[month]

            if base_season == "normal":
                seasonality_group = rng.choice(
                    ["normal", "regreso_clases", "verano"],
                    p=[0.86, 0.06, 0.08],
                )
            else:
                seasonality_group = base_season

            if seasonality_group == "normal":
                intensity = rng.choice(["baja", "media", "alta"], p=[0.35, 0.50, 0.15])
            else:
                intensity = rng.choice(["baja", "media", "alta"], p=[0.15, 0.45, 0.40])

            campaigns.append(
                {
                    "campaign_id": f"C{year}{campaign_number_year:02d}",
                    "campaign_year": year,
                    "campaign_number_global": campaign_number_global,
                    "campaign_number_year": campaign_number_year,
                    "campaign_start_date": start_date.isoformat(),
                    "campaign_end_date": end_date.isoformat(),
                    "central_order_date": (start_date - timedelta(days=130)).isoformat(),
                    "seasonality_group": seasonality_group,
                    "campaign_intensity": intensity,
                }
            )
            campaign_number_global += 1

    return pd.DataFrame(campaigns)


def create_product_master(rng):
    brand_strength_base = np.concatenate(
        [
            rng.uniform(0.78, 0.95, 8),
            rng.uniform(0.55, 0.78, 14),
            rng.uniform(0.28, 0.55, len(BRANDS) - 22),
        ]
    )
    brand_weight = brand_strength_base**1.8
    brand_weight = brand_weight / brand_weight.sum()
    brand_strength_lookup = dict(zip(BRANDS, brand_strength_base))

    product_rows = []
    launch_years = np.array([2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024])
    launch_probs = np.array([0.07, 0.08, 0.09, 0.10, 0.12, 0.13, 0.14, 0.10, 0.08, 0.06, 0.03])
    launch_probs = launch_probs / launch_probs.sum()

    for i in range(1, PRODUCTS_TOTAL + 1):
        category = rng.choice(CATEGORIES, p=CATEGORY_WEIGHTS)
        subcategory = rng.choice(SUBCATEGORIES[category])
        brand = rng.choice(BRANDS, p=brand_weight)
        brand_strength = float(_clip(brand_strength_lookup[brand] + rng.normal(0, 0.045), 0.05, 0.98))

        if brand_strength >= 0.80:
            segment = rng.choice(SEGMENTS, p=[0.08, 0.32, 0.43, 0.17])
        elif brand_strength >= 0.58:
            segment = rng.choice(SEGMENTS, p=[0.20, 0.48, 0.26, 0.06])
        else:
            segment = rng.choice(SEGMENTS, p=[0.45, 0.42, 0.11, 0.02])

        launch_year = int(rng.choice(launch_years, p=launch_probs))
        age_months = (2024 - launch_year) * 12 + int(rng.integers(0, 12))
        lifecycle_stage = str(_campaign_lifecycle_stage(np.array([age_months]))[0])

        category_price = CATEGORY_BASE_PRICE[category]
        regular_price_base = category_price * SEGMENT_PRICE_FACTOR[segment] * rng.lognormal(0, 0.28)
        regular_price_base = float(_clip(regular_price_base, 25, 3_200))
        margin_noise = rng.normal(0, 0.035)
        base_margin_pct = float(_clip(SEGMENT_BASE_MARGIN[segment] + margin_noise, 0.22, 0.72))
        base_cost = regular_price_base * (1 - base_margin_pct)

        category_elasticity = float(
            _clip(CATEGORY_ELASTICITY_BASE[category] + rng.normal(0, 0.12), 0.45, 1.95)
        )
        popularity_signal = (
            0.38 * brand_strength
            + 0.25 * rng.beta(2.2, 2.8)
            + 0.18 * (1 if category in ["Belleza", "Cuidado Personal", "Fragancias"] else 0)
            + 0.10 * (1 if segment in ["Medio", "Premium"] else 0)
            + rng.normal(0, 0.06)
        )
        historical_popularity_score = float(_clip(popularity_signal, 0.02, 0.99))

        repeat_purchase_score = float(
            _clip(
                rng.beta(2.4, 2.2)
                + (0.12 if category in ["Cuidado Personal", "Alimentos", "Salud"] else 0)
                - (0.08 if category in ["Moda", "Accesorios"] else 0),
                0.02,
                0.98,
            )
        )
        visual_appeal_score = float(
            _clip(
                rng.beta(2.0, 2.0)
                + (0.12 if category in ["Belleza", "Fragancias", "Moda", "Accesorios"] else 0),
                0.02,
                0.99,
            )
        )
        catalog_fit_score = float(
            _clip(
                0.45 * visual_appeal_score
                + 0.35 * historical_popularity_score
                + 0.20 * rng.beta(2.0, 2.5),
                0.02,
                0.99,
            )
        )
        promo_sensitivity_score = float(
            _clip(
                0.28
                + 0.34 * category_elasticity / 1.95
                + 0.22 * SEGMENT_DISCOUNT_RESPONSE[segment] / 1.22
                + rng.normal(0, 0.08),
                0.05,
                0.98,
            )
        )

        market_fits = {}
        for market_id in MARKET_IDS:
            category_strength = MARKET_CATEGORY_STRENGTH_BASE[(market_id, category)]
            fit = (
                0.45
                + 0.22 * historical_popularity_score
                + 0.18 * (category_strength - 0.80) / 0.45
                + 0.10 * rng.beta(2.5, 2.0)
                + rng.normal(0, 0.055)
            )
            market_fits[MARKET_FIT_COLUMNS[market_id]] = float(_clip(fit, 0.05, 0.99))

        product_rows.append(
            {
                "product_id": f"P{i:04d}",
                "sku": f"SKU{i:04d}",
                "brand": brand,
                "segment": segment,
                "category": category,
                "subcategory": subcategory,
                "family": f"familia_{category.lower().replace(' ', '_')}_{int(rng.integers(1, 5))}",
                "product_line": f"linea_{subcategory}_{int(rng.integers(1, 6))}",
                "package_size": round(float(_clip(rng.lognormal(math.log(180), 0.55), 15, 1_500)), 2),
                "unit_measure": rng.choice(["ml", "g", "pieza", "par", "set"], p=[0.30, 0.25, 0.32, 0.05, 0.08]),
                "launch_year": launch_year,
                "product_age_months": age_months,
                "lifecycle_stage": lifecycle_stage,
                "regular_price_base": round(regular_price_base, 2),
                "base_cost": round(base_cost, 2),
                "base_margin_pct": round(base_margin_pct, 4),
                "premium_brand_flag": int(segment in ["Premium", "Lujo"] or brand_strength >= 0.80),
                "private_label_flag": int(rng.random() < (0.26 if segment == "Economico" else 0.10)),
                "imported_flag": int(rng.random() < (0.35 if segment in ["Premium", "Lujo"] else 0.13)),
                "seasonal_flag": int(
                    rng.random()
                    < (0.24 if category in ["Fragancias", "Moda", "Alimentos", "Accesorios"] else 0.10)
                ),
                "hero_product_flag": 0,
                "fragile_flag": int(rng.random() < (0.30 if category in ["Fragancias", "Belleza", "Hogar"] else 0.08)),
                "bulky_flag": int(rng.random() < (0.24 if category in ["Hogar", "Moda"] else 0.06)),
                "shelf_life_days": int(
                    rng.integers(60, 540)
                    if category in ["Alimentos", "Salud", "Cuidado Personal", "Belleza"]
                    else rng.integers(540, 3_650)
                ),
                "target_gender": rng.choice(["mujer", "hombre", "unisex", "familiar"], p=[0.38, 0.22, 0.30, 0.10]),
                "target_age_group": rng.choice(["ninos", "jovenes", "adultos", "mayores", "familiar"], p=[0.06, 0.22, 0.50, 0.10, 0.12]),
                "color": rng.choice(
                    ["rojo", "azul", "verde", "negro", "blanco", "dorado", "plata", "beige", "rosa", "multicolor"],
                ),
                "fragrance": rng.choice(
                    ["fresco", "floral", "citrico", "amaderado", "vainilla", "frutal", "ninguno"],
                    p=[0.16, 0.18, 0.13, 0.10, 0.10, 0.12, 0.21],
                ),
                "size_group": rng.choice(["pequeno", "mediano", "grande"], p=[0.36, 0.46, 0.18]),
                "price_tier": segment,
                "innovation_score": round(float(_clip(rng.beta(2.1, 2.8) + (0.10 if lifecycle_stage == "nuevo" else 0), 0.01, 0.99)), 4),
                "substitution_risk": round(float(_clip(rng.beta(2.5, 2.4) - 0.10 * brand_strength, 0.01, 0.99)), 4),
                "cannibalization_risk": round(float(_clip(rng.beta(2.1, 3.0) + (0.08 if category in ["Belleza", "Fragancias"] else 0), 0.01, 0.99)), 4),
                "historical_popularity_score": round(historical_popularity_score, 4),
                "category_elasticity": round(category_elasticity, 4),
                "brand_strength_score": round(brand_strength, 4),
                "repeat_purchase_score": round(repeat_purchase_score, 4),
                "visual_appeal_score": round(visual_appeal_score, 4),
                "catalog_fit_score": round(catalog_fit_score, 4),
                "promo_sensitivity_score": round(promo_sensitivity_score, 4),
                **{k: round(v, 4) for k, v in market_fits.items()},
                "active_flag": 1,
                "discontinued_flag": 0,
                "product_cluster": int(rng.integers(1, 13)),
                "synthetic_quality_flag": 1,
            }
        )

    products = pd.DataFrame(product_rows)
    hero_score = (
        0.45 * products["historical_popularity_score"]
        + 0.30 * products["brand_strength_score"]
        + 0.15 * products["visual_appeal_score"]
        + 0.10 * products["catalog_fit_score"]
        + rng.normal(0, 0.025, len(products))
    )
    hero_count = int(round(PRODUCTS_TOTAL * 0.055))
    hero_idx = np.argsort(hero_score.to_numpy())[-hero_count:]
    products.loc[hero_idx, "hero_product_flag"] = 1

    discontinued_probability = np.where(products["lifecycle_stage"].eq("declive"), 0.22, 0.025)
    discontinued = rng.random(PRODUCTS_TOTAL) < discontinued_probability
    products["discontinued_flag"] = discontinued.astype(int)
    products["active_flag"] = (1 - products["discontinued_flag"]).astype(int)
    return products


def create_catalog(df_campaigns, df_products, rng):
    catalog_rows = []
    product_ids = df_products["product_id"].to_numpy()

    for _, campaign in df_campaigns.iterrows():
        campaign_year = int(campaign["campaign_year"])
        seasonality_group = campaign["seasonality_group"]
        eligible = df_products["launch_year"].le(campaign_year)
        base_weight = (
            0.35
            + 1.35 * df_products["historical_popularity_score"]
            + 0.60 * df_products["catalog_fit_score"]
            + 0.48 * df_products["hero_product_flag"]
            + 0.15 * df_products["premium_brand_flag"]
            - 0.70 * df_products["discontinued_flag"]
        )
        category_boost = df_products["category"].map(
            lambda category: _season_category_multiplier(seasonality_group, category)
        )
        seasonal_boost = np.where(
            (df_products["seasonal_flag"].eq(1)) & (seasonality_group != "normal"),
            1.18,
            1.00,
        )
        weights = np.where(eligible, base_weight * category_boost * seasonal_boost, 0.0)
        weights = _clip(weights, 0, None)
        if np.count_nonzero(weights) < PRODUCTS_PER_CAMPAIGN:
            raise ValueError("Not enough eligible products for campaign selection.")
        weights = weights / weights.sum()

        selected_ids = rng.choice(product_ids, size=PRODUCTS_PER_CAMPAIGN, replace=False, p=weights)
        selected = df_products.set_index("product_id").loc[selected_ids].reset_index()
        total_pages = int(rng.integers(96, 129))

        impact_score = (
            0.38 * selected["catalog_fit_score"].to_numpy()
            + 0.24 * selected["visual_appeal_score"].to_numpy()
            + 0.20 * selected["historical_popularity_score"].to_numpy()
            + 0.18 * selected["hero_product_flag"].to_numpy()
            + 0.08 * selected["premium_brand_flag"].to_numpy()
            + rng.normal(0, 0.055, PRODUCTS_PER_CAMPAIGN)
        )
        rank_desc = np.argsort(np.argsort(-impact_score))
        premium_n = int(round(PRODUCTS_PER_CAMPAIGN * 0.035))
        high_n = int(round(PRODUCTS_PER_CAMPAIGN * 0.125))
        medium_n = int(round(PRODUCTS_PER_CAMPAIGN * 0.365))
        catalog_impact_category = np.full(PRODUCTS_PER_CAMPAIGN, "bajo", dtype=object)
        catalog_impact_category[rank_desc < premium_n] = "premium"
        catalog_impact_category[(rank_desc >= premium_n) & (rank_desc < premium_n + high_n)] = "alto"
        catalog_impact_category[
            (rank_desc >= premium_n + high_n) & (rank_desc < premium_n + high_n + medium_n)
        ] = "medio"

        page_number = np.empty(PRODUCTS_PER_CAMPAIGN, dtype=int)
        for impact in ["premium", "alto", "medio", "bajo"]:
            mask = catalog_impact_category == impact
            count = int(mask.sum())
            if count == 0:
                continue
            if impact == "premium":
                choices = np.array([1, 2, 3, 4, 5, total_pages - 1, total_pages])
                probs = np.array([0.16, 0.18, 0.16, 0.10, 0.08, 0.12, 0.20])
                page_number[mask] = rng.choice(choices, size=count, p=probs / probs.sum())
            elif impact == "alto":
                page_number[mask] = rng.integers(2, min(total_pages, 42) + 1, size=count)
            elif impact == "medio":
                page_number[mask] = rng.integers(8, max(9, int(total_pages * 0.78)) + 1, size=count)
            else:
                page_number[mask] = rng.integers(max(12, int(total_pages * 0.22)), total_pages + 1, size=count)

        normalized_page_position = (page_number - 1) / max(total_pages - 1, 1)
        catalog_section = np.select(
            [
                normalized_page_position <= 0.25,
                normalized_page_position <= 0.72,
            ],
            ["inicio", "medio"],
            default="fin",
        )
        premium_position_flag = (
            (catalog_impact_category == "premium")
            | ((catalog_impact_category == "alto") & (rng.random(PRODUCTS_PER_CAMPAIGN) < 0.34))
        ).astype(int)
        cover_flag = (
            (page_number == 1)
            & (catalog_impact_category == "premium")
            & (rng.random(PRODUCTS_PER_CAMPAIGN) < 0.55)
        ).astype(int)
        back_cover_flag = (
            (page_number == total_pages)
            & (catalog_impact_category == "premium")
            & (rng.random(PRODUCTS_PER_CAMPAIGN) < 0.62)
        ).astype(int)
        right_page_flag = (page_number % 2 == 1).astype(int)
        top_position_flag = (
            rng.random(PRODUCTS_PER_CAMPAIGN)
            < np.select(
                [
                    catalog_impact_category == "premium",
                    catalog_impact_category == "alto",
                    catalog_impact_category == "medio",
                ],
                [0.72, 0.45, 0.24],
                default=0.12,
            )
        ).astype(int)

        image_size_category = np.empty(PRODUCTS_PER_CAMPAIGN, dtype=object)
        for impact, probs in {
            "premium": [0.00, 0.08, 0.40, 0.52],
            "alto": [0.06, 0.34, 0.48, 0.12],
            "medio": [0.22, 0.55, 0.21, 0.02],
            "bajo": [0.60, 0.34, 0.06, 0.00],
        }.items():
            mask = catalog_impact_category == impact
            image_size_category[mask] = rng.choice(
                ["pequena", "mediana", "grande", "hero"],
                size=int(mask.sum()),
                p=probs,
            )

        products_on_same_page = np.select(
            [
                catalog_impact_category == "premium",
                catalog_impact_category == "alto",
                catalog_impact_category == "medio",
            ],
            [
                rng.integers(1, 5, PRODUCTS_PER_CAMPAIGN),
                rng.integers(3, 9, PRODUCTS_PER_CAMPAIGN),
                rng.integers(6, 13, PRODUCTS_PER_CAMPAIGN),
            ],
            default=rng.integers(9, 19, PRODUCTS_PER_CAMPAIGN),
        )
        visual_density_score = _clip(
            (products_on_same_page - 1) / 18 + rng.normal(0, 0.055, PRODUCTS_PER_CAMPAIGN),
            0.03,
            0.98,
        )
        page_score = 1 - normalized_page_position
        back_score = np.where(back_cover_flag == 1, 0.94, 0.0)
        base_page_score = np.maximum(0.18 + 0.82 * page_score, back_score)
        impact_mult = pd.Series(catalog_impact_category).map(CATALOG_IMPACT_MULTIPLIER).to_numpy()
        image_mult = pd.Series(image_size_category).map(
            {"pequena": 0.78, "mediana": 1.00, "grande": 1.22, "hero": 1.52}
        ).to_numpy()
        flag_mult = (
            1
            + 0.12 * right_page_flag
            + 0.16 * top_position_flag
            + 0.45 * cover_flag
            + 0.38 * back_cover_flag
            + 0.18 * premium_position_flag
        )
        density_penalty = 1 - 0.34 * visual_density_score
        expected_visibility_index = _clip(
            base_page_score * impact_mult * image_mult * flag_mult * density_penalty,
            0.05,
            2.30,
        )

        campaign_catalog = pd.DataFrame(
            {
                "campaign_id": campaign["campaign_id"],
                "product_id": selected["product_id"].to_numpy(),
                "catalog_id": [
                    f"CAT_{campaign['campaign_id']}_{product_id}" for product_id in selected["product_id"].to_numpy()
                ],
                "page_number": page_number,
                "total_pages": total_pages,
                "normalized_page_position": np.round(normalized_page_position, 4),
                "catalog_section": catalog_section,
                "catalog_impact_category": catalog_impact_category,
                "premium_position_flag": premium_position_flag,
                "cover_flag": cover_flag,
                "back_cover_flag": back_cover_flag,
                "right_page_flag": right_page_flag,
                "top_position_flag": top_position_flag,
                "image_size_category": image_size_category,
                "products_on_same_page": products_on_same_page.astype(int),
                "visual_density_score": np.round(visual_density_score, 4),
                "expected_visibility_index": np.round(expected_visibility_index, 4),
            }
        )
        catalog_rows.append(campaign_catalog)

    catalog = pd.concat(catalog_rows, ignore_index=True)
    return catalog


def simulate_demand(df_promotions, rng):
    df = df_promotions
    discount_pct = df["discount_pct"].to_numpy()
    discount_response = (
        1
        + (1 - np.exp(-discount_pct / 24.0))
        * df["promo_sensitivity_score"].to_numpy()
        * df["category_elasticity"].to_numpy()
        * df["segment_discount_response"].to_numpy()
    )
    price_ratio = df["promo_price"].to_numpy() / df["segment_price_reference"].to_numpy()
    price_effect = np.exp(-0.42 * np.maximum(price_ratio - 1, 0)) * (1 + 0.11 * np.maximum(1 - price_ratio, 0))
    price_effect = _clip(price_effect, 0.42, 1.22)

    season_category = np.array(
        [
            _season_category_multiplier(season, category)
            for season, category in zip(df["seasonality_group"].to_numpy(), df["category"].to_numpy())
        ]
    )
    market_category = np.array(
        [
            MARKET_CATEGORY_STRENGTH_BASE[(market_id, category)]
            for market_id, category in zip(df["market_id"].to_numpy(), df["category"].to_numpy())
        ]
    )

    latent = (
        (22 + 180 * np.power(df["historical_popularity_score"].to_numpy(), 1.35))
        * (0.60 + 1.28 * df["brand_strength_score"].to_numpy())
        * df["market_base_multiplier"].to_numpy()
        * (0.74 + 0.58 * df["product_market_fit"].to_numpy())
        * df["category_multiplier"].to_numpy()
        * market_category
        * df["seasonality_multiplier"].to_numpy()
        * season_category
        * df["intensity_multiplier"].to_numpy()
        * discount_response
        * df["promo_type_multiplier"].to_numpy()
        * (0.74 + 0.62 * df["expected_visibility_index"].to_numpy())
        * np.where(df["premium_position_flag"].to_numpy() == 1, 1.22, 1.00)
        * df["lifecycle_multiplier"].to_numpy()
        * np.where(df["hero_product_flag"].to_numpy() == 1, 1.52, 1.00)
        * (0.88 + 0.24 * df["repeat_purchase_score"].to_numpy())
        * (0.86 + 0.26 * df["catalog_fit_score"].to_numpy())
        * price_effect
    )
    uncertainty = 0.48 + 0.18 * df["new_product_flag"].to_numpy() + 0.08 * (df["segment"].to_numpy() == "Lujo")
    score = np.log(latent + 1) + rng.normal(0, uncertainty, len(df))

    n = len(df)
    low_count = int(round(n * 0.71))
    medium_count = int(round(n * 0.20))
    high_count = n - low_count - medium_count
    outlier_count = int(round(n * 0.0038))

    order = np.argsort(score)
    units = np.zeros(n, dtype=np.int32)

    low_idx = order[:low_count]
    medium_idx = order[low_count : low_count + medium_count]
    high_idx = order[low_count + medium_count :]

    low_rank = np.linspace(0, 1, low_count, endpoint=True)
    low_noise = rng.normal(0, 8, low_count)
    low_units = np.round(4 + 89 * np.power(low_rank, 1.45) + low_noise)
    zero_mask = rng.random(low_count) < (0.06 * (1 - low_rank))
    low_units[zero_mask] = 0
    units[low_idx] = _clip(low_units, 0, 99).astype(np.int32)

    medium_rank = np.linspace(0, 1, medium_count, endpoint=True)
    medium_noise = rng.normal(0, 22, medium_count)
    medium_units = np.round(105 + 280 * np.power(medium_rank, 1.18) + medium_noise)
    units[medium_idx] = _clip(medium_units, 100, 399).astype(np.int32)

    high_rank = np.linspace(0, 1, high_count, endpoint=True)
    high_noise = rng.gamma(shape=2.1, scale=105, size=high_count)
    high_units = np.round(420 + 4_500 * np.power(high_rank, 2.15) + high_noise)
    units[high_idx] = _clip(high_units, 400, 9_800).astype(np.int32)

    high_frame = df.iloc[high_idx].copy()
    outlier_score = (
        score[high_idx]
        + 0.88 * high_frame["hero_product_flag"].to_numpy()
        + 0.45 * (high_frame["expected_visibility_index"].to_numpy() >= 1.15)
        + 0.34 * (high_frame["discount_pct"].to_numpy() >= 28)
        + 0.34 * high_frame["seasonality_group"].isin(["navidad", "dia_madres", "fin_ano"]).to_numpy()
        + 0.24 * high_frame["market_id"].isin(["Centro", "Norte", "Occidente"]).to_numpy()
        + 0.22 * high_frame["premium_position_flag"].to_numpy()
    )
    outlier_local_order = np.argsort(outlier_score)[-outlier_count:]
    outlier_idx = high_idx[outlier_local_order]
    outlier_boost = np.exp((score[outlier_idx] - np.percentile(score[high_idx], 82)) * 0.18)
    outlier_units = 10_050 + rng.lognormal(mean=math.log(4_600), sigma=0.58, size=outlier_count) * outlier_boost
    units[outlier_idx] = _clip(np.round(outlier_units), 10_001, 32_000).astype(np.int32)

    performance_level = np.select(
        [units <= 99, units <= 399],
        ["Bajo", "Medio"],
        default="Alto",
    )
    return units, performance_level


def _add_historical_features(df_promotions):
    df = df_promotions.sort_values(
        ["campaign_number_global", "product_id", "market_id"]
    ).reset_index(drop=True)

    df["prior_market_units"] = (
        18
        + 128 * np.power(df["historical_popularity_score"], 1.22)
        * (0.70 + 1.05 * df["brand_strength_score"])
        * df["market_base_multiplier"]
        * (0.74 + 0.56 * df["product_market_fit"])
        * df["category_multiplier"]
    )
    df["prior_sku_units"] = df["prior_market_units"] * 6

    prod_campaign = (
        df.groupby(["product_id", "campaign_number_global"], as_index=False)
        .agg(
            product_campaign_units=("unidades_vendidas", "sum"),
            prior_sku_units=("prior_sku_units", "first"),
        )
        .sort_values(["product_id", "campaign_number_global"])
    )
    prod_campaign["previous_campaigns_count"] = prod_campaign.groupby("product_id").cumcount()
    prod_campaign["avg_units_sku_last_3_campaigns"] = prod_campaign.groupby("product_id")[
        "product_campaign_units"
    ].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    prod_campaign["avg_units_sku_last_6_campaigns"] = prod_campaign.groupby("product_id")[
        "product_campaign_units"
    ].transform(lambda s: s.shift(1).rolling(6, min_periods=1).mean())

    def _trend_last_6(values):
        previous = values.shift(1)
        recent = previous.rolling(3, min_periods=1).mean()
        older = previous.shift(3).rolling(3, min_periods=1).mean()
        trend = (recent - older) / older.replace(0, np.nan)
        return trend.clip(-1.5, 1.5)

    prod_campaign["trend_sku_last_6_campaigns"] = prod_campaign.groupby("product_id")[
        "product_campaign_units"
    ].transform(_trend_last_6)

    frequency = pd.Series(index=prod_campaign.index, dtype=float)
    for _, idx in prod_campaign.groupby("product_id").groups.items():
        campaigns = prod_campaign.loc[idx, "campaign_number_global"].to_numpy()
        lower = np.searchsorted(campaigns, campaigns - 12, side="left")
        current = np.arange(len(campaigns))
        frequency.loc[idx] = (current - lower) / 12
    prod_campaign["promo_frequency_last_12_campaigns"] = frequency

    for col in ["avg_units_sku_last_3_campaigns", "avg_units_sku_last_6_campaigns"]:
        prod_campaign[col] = prod_campaign[col].fillna(prod_campaign["prior_sku_units"])
    prod_campaign["trend_sku_last_6_campaigns"] = prod_campaign["trend_sku_last_6_campaigns"].fillna(0.0)

    df = df.merge(
        prod_campaign[
            [
                "product_id",
                "campaign_number_global",
                "previous_campaigns_count",
                "promo_frequency_last_12_campaigns",
                "avg_units_sku_last_3_campaigns",
                "avg_units_sku_last_6_campaigns",
                "trend_sku_last_6_campaigns",
            ]
        ],
        on=["product_id", "campaign_number_global"],
        how="left",
    )

    product_market = (
        df.groupby(["product_id", "market_id", "campaign_number_global"], as_index=False)
        .agg(
            product_market_units=("unidades_vendidas", "sum"),
            prior_market_units=("prior_market_units", "first"),
        )
        .sort_values(["product_id", "market_id", "campaign_number_global"])
    )
    product_market["avg_units_sku_market_last_6_campaigns"] = product_market.groupby(
        ["product_id", "market_id"]
    )["product_market_units"].transform(lambda s: s.shift(1).rolling(6, min_periods=1).mean())
    product_market["units_last_campaign"] = product_market.groupby(["product_id", "market_id"])[
        "product_market_units"
    ].transform(lambda s: s.shift(1))
    for col in ["avg_units_sku_market_last_6_campaigns", "units_last_campaign"]:
        product_market[col] = product_market[col].fillna(product_market["prior_market_units"])

    df = df.merge(
        product_market[
            [
                "product_id",
                "market_id",
                "campaign_number_global",
                "avg_units_sku_market_last_6_campaigns",
                "units_last_campaign",
            ]
        ],
        on=["product_id", "market_id", "campaign_number_global"],
        how="left",
    )

    category_market = (
        df.groupby(["category", "market_id", "campaign_number_global"], as_index=False)
        .agg(category_market_units=("unidades_vendidas", "mean"))
        .sort_values(["category", "market_id", "campaign_number_global"])
    )
    category_market["avg_units_category_market_last_6_campaigns"] = category_market.groupby(
        ["category", "market_id"]
    )["category_market_units"].transform(lambda s: s.shift(1).rolling(6, min_periods=1).mean())

    category_total = (
        df.groupby(["category", "campaign_number_global"], as_index=False)
        .agg(category_units=("unidades_vendidas", "mean"))
        .sort_values(["category", "campaign_number_global"])
    )
    category_total["avg_units_category_last_6_campaigns"] = category_total.groupby("category")[
        "category_units"
    ].transform(lambda s: s.shift(1).rolling(6, min_periods=1).mean())
    category_market = category_market.merge(
        category_total[["category", "campaign_number_global", "avg_units_category_last_6_campaigns"]],
        on=["category", "campaign_number_global"],
        how="left",
    )
    prior_category_market = np.array(
        [
            70 * CATEGORY_MULTIPLIER[row.category] * MARKET_MULTIPLIER[row.market_id]
            for row in category_market.itertuples(index=False)
        ]
    )
    category_market["avg_units_category_market_last_6_campaigns"] = category_market[
        "avg_units_category_market_last_6_campaigns"
    ].fillna(pd.Series(prior_category_market, index=category_market.index))
    category_market["avg_units_category_last_6_campaigns"] = category_market[
        "avg_units_category_last_6_campaigns"
    ].fillna(category_market["category"].map(lambda c: 70 * CATEGORY_MULTIPLIER[c]))
    category_market["market_category_strength"] = (
        category_market["avg_units_category_market_last_6_campaigns"]
        / category_market["avg_units_category_last_6_campaigns"].replace(0, np.nan)
    )
    market_category_prior = pd.Series(
        [
            MARKET_CATEGORY_STRENGTH_BASE[(row.market_id, row.category)]
            for row in category_market.itertuples(index=False)
        ],
        index=category_market.index,
    )
    category_market["market_category_strength"] = category_market["market_category_strength"].fillna(
        market_category_prior
    )
    category_market["market_category_strength"] = category_market["market_category_strength"].clip(0.35, 2.50)

    df = df.merge(
        category_market[
            [
                "category",
                "market_id",
                "campaign_number_global",
                "avg_units_category_market_last_6_campaigns",
                "market_category_strength",
            ]
        ],
        on=["category", "market_id", "campaign_number_global"],
        how="left",
    )

    market_campaign = (
        df.groupby(["campaign_number_global", "market_id"], as_index=False)
        .agg(market_units=("unidades_vendidas", "sum"))
        .sort_values(["market_id", "campaign_number_global"])
    )
    market_campaign["previous_market_units"] = market_campaign.groupby("market_id")["market_units"].transform(
        lambda s: s.cumsum() - s
    )
    total_campaign = (
        df.groupby("campaign_number_global", as_index=False)
        .agg(total_units=("unidades_vendidas", "sum"))
        .sort_values("campaign_number_global")
    )
    total_campaign["previous_total_units"] = total_campaign["total_units"].cumsum() - total_campaign["total_units"]
    market_campaign = market_campaign.merge(
        total_campaign[["campaign_number_global", "previous_total_units"]],
        on="campaign_number_global",
        how="left",
    )
    market_campaign["market_historical_share"] = (
        market_campaign["previous_market_units"] / market_campaign["previous_total_units"].replace(0, np.nan)
    )
    market_campaign["market_historical_share"] = market_campaign["market_historical_share"].fillna(
        market_campaign["market_id"].map(MARKET_SHARE_PRIOR)
    )

    df = df.merge(
        market_campaign[["campaign_number_global", "market_id", "market_historical_share"]],
        on=["campaign_number_global", "market_id"],
        how="left",
    )

    history_cols = [
        "promo_frequency_last_12_campaigns",
        "avg_units_sku_last_3_campaigns",
        "avg_units_sku_last_6_campaigns",
        "avg_units_sku_market_last_6_campaigns",
        "avg_units_category_market_last_6_campaigns",
        "units_last_campaign",
        "trend_sku_last_6_campaigns",
        "market_historical_share",
        "market_category_strength",
    ]
    for col in history_cols:
        df[col] = df[col].astype(float).round(4)
    df["previous_campaigns_count"] = df["previous_campaigns_count"].astype(int)
    return df


def create_promotions(df_campaigns, df_products, df_catalog, rng):
    product_cols = [
        "product_id",
        "brand",
        "segment",
        "category",
        "subcategory",
        "launch_year",
        "regular_price_base",
        "base_cost",
        "hero_product_flag",
        "historical_popularity_score",
        "brand_strength_score",
        "category_elasticity",
        "repeat_purchase_score",
        "catalog_fit_score",
        "promo_sensitivity_score",
        "premium_brand_flag",
        "seasonal_flag",
        *MARKET_FIT_COLUMNS.values(),
    ]
    base = (
        df_catalog.merge(df_campaigns, on="campaign_id", how="left")
        .merge(df_products[product_cols], on="product_id", how="left")
        .sort_values(["campaign_number_global", "product_id"])
        .reset_index(drop=True)
    )

    repeated = base.loc[base.index.repeat(len(MARKET_IDS))].reset_index(drop=True)
    repeated["market_id"] = np.tile(MARKET_IDS, len(base))
    repeated["market_name"] = repeated["market_id"].map(MARKET_NAMES)
    repeated["market_base_multiplier"] = repeated["market_id"].map(MARKET_MULTIPLIER).astype(float)
    repeated["market_price_index"] = repeated["market_id"].map(MARKET_PRICE_INDEX).astype(float)
    repeated["product_market_fit"] = np.column_stack(
        [base[MARKET_FIT_COLUMNS[market_id]].to_numpy() for market_id in MARKET_IDS]
    ).ravel()

    n = len(repeated)
    tipo_promocion = rng.choice(PROMO_TYPES, size=n, p=[0.28, 0.08, 0.10, 0.18, 0.12, 0.10, 0.06, 0.08])
    age_months_campaign = (
        (repeated["campaign_year"].to_numpy() - repeated["launch_year"].to_numpy()) * 12
        + np.round(repeated["campaign_number_year"].to_numpy() * 365 / CAMPAIGNS_PER_YEAR / 30.4).astype(int)
    )
    age_months_campaign = np.maximum(age_months_campaign, 0)
    lifecycle_stage = _campaign_lifecycle_stage(age_months_campaign)
    new_product_flag = (age_months_campaign <= 12).astype(int)

    launch_mask = (new_product_flag == 1) & (rng.random(n) < 0.34)
    tipo_promocion[launch_mask] = "Lanzamiento"
    premium_catalog_mask = (repeated["premium_position_flag"].to_numpy() == 1) & (rng.random(n) < 0.22)
    tipo_promocion[premium_catalog_mask] = "Catalogo destacado"
    bundle_mask = repeated["category"].isin(["Hogar", "Alimentos", "Accesorios"]).to_numpy() & (rng.random(n) < 0.14)
    tipo_promocion[bundle_mask] = "Bundle"

    discount_pct = np.zeros(n)
    for promo_type in PROMO_TYPES:
        mask = tipo_promocion == promo_type
        count = int(mask.sum())
        if count == 0:
            continue
        if promo_type == "Descuento directo":
            discount_pct[mask] = rng.uniform(8, 45, count)
        elif promo_type == "2x1":
            discount_pct[mask] = rng.normal(50, 1.6, count)
        elif promo_type == "3x2":
            discount_pct[mask] = rng.normal(33.3, 1.2, count)
        elif promo_type == "Precio especial":
            discount_pct[mask] = rng.uniform(6, 35, count)
        elif promo_type == "Bundle":
            discount_pct[mask] = rng.uniform(8, 30, count)
        elif promo_type == "Regalo con compra":
            discount_pct[mask] = rng.uniform(0, 18, count)
        elif promo_type == "Lanzamiento":
            discount_pct[mask] = rng.uniform(0, 22, count)
        elif promo_type == "Catalogo destacado":
            discount_pct[mask] = rng.uniform(0, 26, count)

    segment_discount_adjustment = repeated["segment"].map(
        {"Economico": 2.4, "Medio": 0.8, "Premium": -1.0, "Lujo": -3.0}
    ).to_numpy()
    discount_pct = _clip(discount_pct + segment_discount_adjustment + rng.normal(0, 1.5, n), 0, 58)
    year_inflation = 1 + 0.035 * (repeated["campaign_year"].to_numpy() - YEARS[0])
    regular_price = (
        repeated["regular_price_base"].to_numpy()
        * year_inflation
        * repeated["market_price_index"].to_numpy()
        * rng.normal(1.0, 0.028, n)
    )
    regular_price = _clip(regular_price, 8, None)
    promo_price = regular_price * (1 - discount_pct / 100)
    promo_price = _clip(promo_price, 5, None)

    repeated["tipo_promocion"] = tipo_promocion
    repeated["discount_pct"] = np.round(discount_pct, 2)
    repeated["regular_price"] = np.round(regular_price, 2)
    repeated["promo_price"] = np.round(promo_price, 2)
    repeated["planned_discount_flag"] = (repeated["discount_pct"] > 0.25).astype(int)
    repeated["product_lifecycle_stage"] = lifecycle_stage
    repeated["new_product_flag"] = new_product_flag
    repeated["category_multiplier"] = repeated["category"].map(CATEGORY_MULTIPLIER).astype(float)
    repeated["seasonality_multiplier"] = repeated["seasonality_group"].map(SEASONALITY_MULTIPLIER).astype(float)
    repeated["intensity_multiplier"] = repeated["campaign_intensity"].map(INTENSITY_MULTIPLIER).astype(float)
    repeated["lifecycle_multiplier"] = repeated["product_lifecycle_stage"].map(LIFECYCLE_MULTIPLIER).astype(float)
    repeated["promo_type_multiplier"] = repeated["tipo_promocion"].map(PROMO_TYPE_MULTIPLIER).astype(float)
    repeated["segment_discount_response"] = repeated["segment"].map(SEGMENT_DISCOUNT_RESPONSE).astype(float)
    repeated["segment_price_reference"] = repeated["segment"].map(SEGMENT_PRICE_REFERENCE).astype(float)

    unidades_vendidas, performance_level = simulate_demand(repeated, rng)
    repeated["unidades_vendidas"] = unidades_vendidas
    repeated["performance_level"] = performance_level
    repeated["promo_id"] = (
        repeated["campaign_id"] + "_" + repeated["product_id"] + "_" + repeated["market_id"]
    )

    repeated = _add_historical_features(repeated)

    final_columns = [
        "promo_id",
        "campaign_id",
        "product_id",
        "market_id",
        "campaign_year",
        "campaign_number_year",
        "campaign_number_global",
        "campaign_start_date",
        "campaign_end_date",
        "central_order_date",
        "market_name",
        "brand",
        "segment",
        "category",
        "subcategory",
        "tipo_promocion",
        "discount_pct",
        "regular_price",
        "promo_price",
        "planned_discount_flag",
        "campaign_intensity",
        "seasonality_group",
        "product_lifecycle_stage",
        "hero_product_flag",
        "new_product_flag",
        "previous_campaigns_count",
        "promo_frequency_last_12_campaigns",
        "avg_units_sku_last_3_campaigns",
        "avg_units_sku_last_6_campaigns",
        "avg_units_sku_market_last_6_campaigns",
        "avg_units_category_market_last_6_campaigns",
        "units_last_campaign",
        "trend_sku_last_6_campaigns",
        "market_historical_share",
        "market_category_strength",
        "expected_visibility_index",
        "catalog_impact_category",
        "page_number",
        "catalog_section",
        "premium_position_flag",
        "unidades_vendidas",
        "performance_level",
    ]
    return repeated[final_columns].sort_values(
        ["campaign_number_global", "product_id", "market_id"]
    ).reset_index(drop=True)


def create_financials(df_promotions, df_products, rng):
    cost_lookup = df_products.set_index("product_id")["base_cost"]
    financials = df_promotions[
        [
            "promo_id",
            "campaign_id",
            "product_id",
            "market_id",
            "regular_price",
            "promo_price",
            "discount_pct",
            "unidades_vendidas",
            "expected_visibility_index",
        ]
    ].copy()
    base_cost = financials["product_id"].map(cost_lookup).astype(float)
    market_cost_index = financials["market_id"].map(
        {"Norte": 1.03, "Centro": 1.00, "Occidente": 1.01, "Sur": 0.97, "Bajio": 0.98, "Sureste": 0.99}
    )
    financials["unit_cost"] = np.round(base_cost * market_cost_index * rng.normal(1.0, 0.018, len(financials)), 2)
    financials["planned_margin_pct"] = np.round(
        (financials["promo_price"] - financials["unit_cost"]) / financials["promo_price"].replace(0, np.nan),
        4,
    )
    financials["gross_sales_amount"] = np.round(financials["regular_price"] * financials["unidades_vendidas"], 2)
    financials["net_sales_amount"] = np.round(financials["promo_price"] * financials["unidades_vendidas"], 2)
    financials["gross_profit"] = np.round(
        (financials["promo_price"] - financials["unit_cost"]) * financials["unidades_vendidas"],
        2,
    )
    fulfillment_rate = 0.012 + 0.006 * (financials["market_id"].isin(["Sur", "Sureste"]).astype(float))
    financials["net_profit"] = np.round(
        financials["gross_profit"] - fulfillment_rate * financials["net_sales_amount"],
        2,
    )
    financials["realized_margin_pct"] = np.round(
        financials["net_profit"] / financials["net_sales_amount"].replace(0, np.nan),
        4,
    ).fillna(0)
    financials["post_campaign_sales_flag"] = 1

    return financials[
        [
            "promo_id",
            "campaign_id",
            "product_id",
            "market_id",
            "regular_price",
            "promo_price",
            "discount_pct",
            "unit_cost",
            "planned_margin_pct",
            "unidades_vendidas",
            "gross_sales_amount",
            "net_sales_amount",
            "gross_profit",
            "net_profit",
            "realized_margin_pct",
            "expected_visibility_index",
            "post_campaign_sales_flag",
        ]
    ]


OUTPUT_COLUMNS = {
    "promociones.csv": [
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
        "unidades_vendidas",
        "promocion_exitosa_flag",
    ],
    "facturacion.csv": [
        "promo_id",
        "campaign_id",
        "product_id",
        "market_id",
        "regular_price",
        "promo_price",
        "discount_pct",
        "unit_cost",
        "gross_sales_amount",
        "net_sales_amount",
        "gross_profit",
        "net_profit",
        "expected_visibility_index",
    ],
    "catalogo.csv": [
        "campaign_id",
        "product_id",
        "page_number",
        "catalog_section",
        "catalog_impact_category",
    ],
    "maestro_productos.csv": [
        "product_id",
        "sku",
        "brand",
        "segment",
        "category",
        "subcategory",
        "family",
        "product_line",
        "package_size",
        "unit_measure",
        "launch_year",
        "product_age_months",
        "lifecycle_stage",
        "regular_price_base",
        "base_cost",
        "base_margin_pct",
        "premium_brand_flag",
        "private_label_flag",
        "imported_flag",
        "seasonal_flag",
        "hero_product_flag",
        "fragile_flag",
        "bulky_flag",
        "shelf_life_days",
        "target_gender",
        "target_age_group",
        "color",
        "fragrance",
        "size_group",
        "price_tier",
        "innovation_score",
        "substitution_risk",
        "cannibalization_risk",
        "historical_popularity_score",
        "category_elasticity",
        "brand_strength_score",
        "repeat_purchase_score",
        "visual_appeal_score",
        "catalog_fit_score",
        "promo_sensitivity_score",
        "market_fit_norte",
        "market_fit_centro",
        "market_fit_occidente",
        "market_fit_sur",
        "market_fit_bajio",
        "market_fit_sureste",
        "active_flag",
        "discontinued_flag",
        "product_cluster",
        "synthetic_quality_flag",
    ],
}


def select_output_columns(df_promotions, df_financials, df_products, df_catalog):
    campaign_sales = df_promotions.groupby("campaign_id")["unidades_vendidas"].sum()
    top_campaign_count = int(math.ceil(len(campaign_sales) * 0.30))
    successful_campaigns = set(campaign_sales.sort_values(ascending=False).head(top_campaign_count).index)
    df_promotions = df_promotions.copy()
    df_promotions["promocion_exitosa_flag"] = df_promotions["campaign_id"].isin(successful_campaigns).astype(int)

    return (
        df_promotions[OUTPUT_COLUMNS["promociones.csv"]].copy(),
        df_financials[OUTPUT_COLUMNS["facturacion.csv"]].copy(),
        df_products[OUTPUT_COLUMNS["maestro_productos.csv"]].copy(),
        df_catalog[OUTPUT_COLUMNS["catalogo.csv"]].copy(),
    )


def create_data_dictionary():
    descriptions = {
        "promo_id": "Llave unica de promocion: campaign_id + product_id + market_id.",
        "campaign_id": "Identificador de campana.",
        "product_id": "Identificador unico de producto.",
        "market_id": "Identificador del mercado regional.",
        "campaign_year": "Ano calendario de la campana.",
        "campaign_number_year": "Numero de campana dentro del ano.",
        "campaign_number_global": "Numero secuencial de campana de 1 a 90.",
        "campaign_start_date": "Fecha de lanzamiento de la campana.",
        "campaign_end_date": "Fecha de cierre de la campana.",
        "central_order_date": "Fecha estimada de pedido central, 130 dias antes del lanzamiento.",
        "market_name": "Nombre legible del mercado.",
        "brand": "Marca sintetica del producto.",
        "segment": "Segmento de precio del producto.",
        "category": "Categoria comercial.",
        "subcategory": "Subcategoria comercial.",
        "tipo_promocion": "Mecanica promocional planificada.",
        "discount_pct": "Descuento porcentual planificado.",
        "regular_price": "Precio regular conocido antes de la campana.",
        "promo_price": "Precio promocional conocido antes de la campana.",
        "planned_discount_flag": "Indicador de descuento planificado.",
        "campaign_intensity": "Intensidad comercial de la campana.",
        "seasonality_group": "Grupo estacional de la campana.",
        "product_lifecycle_stage": "Etapa de ciclo de vida estimada al momento de la campana.",
        "hero_product_flag": "Indicador de producto estrategico o hero.",
        "new_product_flag": "Indicador de producto nuevo al momento de la campana.",
        "previous_campaigns_count": "Numero de campanas previas donde aparecio el producto.",
        "promo_frequency_last_12_campaigns": "Frecuencia de aparicion del producto en las 12 campanas previas.",
        "avg_units_sku_last_3_campaigns": "Promedio de unidades del SKU en sus ultimas 3 campanas previas, todos los mercados.",
        "avg_units_sku_last_6_campaigns": "Promedio de unidades del SKU en sus ultimas 6 campanas previas, todos los mercados.",
        "avg_units_sku_market_last_6_campaigns": "Promedio de unidades del SKU y mercado en sus ultimas 6 campanas previas.",
        "avg_units_category_market_last_6_campaigns": "Promedio historico previo de unidades por categoria y mercado.",
        "units_last_campaign": "Unidades del SKU y mercado en su aparicion previa.",
        "trend_sku_last_6_campaigns": "Tendencia historica previa del SKU con ventanas de 3 contra 3 campanas.",
        "market_historical_share": "Participacion historica previa del mercado en unidades.",
        "market_category_strength": "Fortaleza historica previa de categoria en mercado.",
        "expected_visibility_index": "Indice esperado de visibilidad en catalogo conocido antes de la campana.",
        "catalog_impact_category": "Nivel de impacto esperado en catalogo.",
        "page_number": "Pagina del catalogo donde aparece el producto.",
        "catalog_section": "Seccion del catalogo: inicio, medio o fin.",
        "premium_position_flag": "Indicador de posicion premium en catalogo.",
        "unidades_vendidas": "Variable objetivo: unidades vendidas reales.",
        "promocion_exitosa_flag": "Indicador binario: 1 si la promocion pertenece a una campana dentro del 30% superior por unidades vendidas totales; 0 en caso contrario.",
        "performance_level": "Clase objetivo: Bajo, Medio o Alto.",
        "sku": "Codigo SKU sintetico.",
        "family": "Familia de producto.",
        "product_line": "Linea de producto.",
        "package_size": "Tamano del empaque.",
        "unit_measure": "Unidad de medida del empaque.",
        "launch_year": "Ano de lanzamiento del producto.",
        "product_age_months": "Edad del producto en meses al cierre de 2024.",
        "lifecycle_stage": "Etapa de ciclo de vida del producto al cierre de 2024.",
        "regular_price_base": "Precio base regular del producto.",
        "base_cost": "Costo base unitario del producto.",
        "base_margin_pct": "Margen base del producto.",
        "premium_brand_flag": "Indicador de marca premium.",
        "private_label_flag": "Indicador de marca propia.",
        "imported_flag": "Indicador de producto importado.",
        "seasonal_flag": "Indicador de producto estacional.",
        "fragile_flag": "Indicador de producto fragil.",
        "bulky_flag": "Indicador de producto voluminoso.",
        "shelf_life_days": "Vida de anaquel estimada en dias.",
        "target_gender": "Genero objetivo.",
        "target_age_group": "Grupo de edad objetivo.",
        "color": "Color principal.",
        "fragrance": "Familia olfativa o ninguno.",
        "size_group": "Grupo de tamano.",
        "price_tier": "Nivel de precio.",
        "innovation_score": "Indice sintetico de innovacion.",
        "substitution_risk": "Riesgo sintetico de sustitucion.",
        "cannibalization_risk": "Riesgo sintetico de canibalizacion.",
        "historical_popularity_score": "Popularidad historica sintetica del producto.",
        "category_elasticity": "Elasticidad relativa de categoria.",
        "brand_strength_score": "Fortaleza sintetica de marca.",
        "repeat_purchase_score": "Probabilidad sintetica de recompra.",
        "visual_appeal_score": "Atractivo visual estimado.",
        "catalog_fit_score": "Afinidad del producto con venta por catalogo.",
        "promo_sensitivity_score": "Sensibilidad estimada a promociones.",
        "active_flag": "Indicador de producto activo.",
        "discontinued_flag": "Indicador de producto descontinuado.",
        "product_cluster": "Cluster sintetico de producto.",
        "synthetic_quality_flag": "Indicador de registro sintetico valido.",
        "catalog_id": "Identificador de aparicion en catalogo.",
        "total_pages": "Numero de paginas del catalogo.",
        "normalized_page_position": "Posicion relativa de pagina de 0 a 1.",
        "cover_flag": "Indicador de portada.",
        "back_cover_flag": "Indicador de contraportada.",
        "right_page_flag": "Indicador de pagina derecha.",
        "top_position_flag": "Indicador de posicion superior.",
        "image_size_category": "Tamano de imagen en catalogo.",
        "products_on_same_page": "Numero de productos en la misma pagina.",
        "visual_density_score": "Densidad visual estimada de la pagina.",
        "unit_cost": "Costo unitario planificado conocido antes de la campana.",
        "planned_margin_pct": "Margen planificado sobre precio promocional.",
        "gross_sales_amount": "Venta bruta calculada despues de la campana.",
        "net_sales_amount": "Venta neta calculada despues de la campana.",
        "gross_profit": "Utilidad bruta calculada despues de la campana.",
        "net_profit": "Utilidad neta calculada despues de la campana.",
        "realized_margin_pct": "Margen realizado despues de la campana.",
        "post_campaign_sales_flag": "Indicador de dato observado despues de la campana.",
    }

    for market_id, col in MARKET_FIT_COLUMNS.items():
        descriptions[col] = f"Afinidad sintetica del producto con el mercado {market_id}."

    file_columns = OUTPUT_COLUMNS

    target_cols = {"unidades_vendidas", "promocion_exitosa_flag"}
    post_cols = {
        "gross_sales_amount",
        "net_sales_amount",
        "gross_profit",
        "net_profit",
    }

    rows = []
    for file_name, columns in file_columns.items():
        for col in columns:
            if col in target_cols:
                availability = "target"
            elif col in post_cols:
                availability = "post_campaign_actual"
            else:
                availability = "known_pre_campaign"
            rows.append(
                {
                    "file_name": file_name,
                    "column_name": col,
                    "data_type": "numeric" if col.endswith("_pct") or col.endswith("_score") else "mixed",
                    "availability": availability,
                    "leakage_risk": "exclude_from_pre_campaign_model" if availability in {"target", "post_campaign_actual"} else "ok",
                    "description": descriptions.get(col, "Variable sintetica conocida antes de campana."),
                }
            )
    return pd.DataFrame(rows)


def validate_outputs(df_promotions, df_financials, df_products, df_catalog, df_dictionary, output_dir):
    performance_level = pd.Series(
        np.select(
            [df_promotions["unidades_vendidas"] <= 99, df_promotions["unidades_vendidas"] <= 399],
            ["Bajo", "Medio"],
            default="Alto",
        ),
        name="performance_level",
    )
    performance_counts = performance_level.value_counts().reindex(["Bajo", "Medio", "Alto"]).fillna(0).astype(int)
    performance_pct = (performance_counts / len(df_promotions) * 100).round(4)
    unit_percentiles = df_promotions["unidades_vendidas"].quantile(
        [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    )

    duplicate_checks = {
        "promociones_promo_id_duplicados": int(df_promotions["promo_id"].duplicated().sum()),
        "promociones_llave_compuesta_duplicada": int(
            df_promotions[["campaign_id", "product_id", "market_id"]].duplicated().sum()
        ),
        "facturacion_promo_id_duplicados": int(df_financials["promo_id"].duplicated().sum()),
        "catalogo_campaign_product_duplicados": int(df_catalog[["campaign_id", "product_id"]].duplicated().sum()),
        "maestro_productos_product_id_duplicados": int(df_products["product_id"].duplicated().sum()),
    }
    null_checks = {
        "promociones_nulls": int(df_promotions.isna().sum().sum()),
        "facturacion_nulls": int(df_financials.isna().sum().sum()),
        "catalogo_nulls": int(df_catalog.isna().sum().sum()),
        "maestro_productos_nulls": int(df_products.isna().sum().sum()),
        "data_dictionary_nulls": int(df_dictionary.isna().sum().sum()),
    }
    stats = df_promotions["unidades_vendidas"].agg(["min", "max", "mean", "median"]).round(4)
    outlier_count = int((df_promotions["unidades_vendidas"] > 10_000).sum())
    outlier_pct = round(outlier_count / len(df_promotions) * 100, 4)
    campaign_sales = df_promotions.groupby("campaign_id")["unidades_vendidas"].sum().sort_values(ascending=False)
    top_campaign_count = int(math.ceil(len(campaign_sales) * 0.30))
    successful_campaign_ids = set(campaign_sales.head(top_campaign_count).index)
    successful_campaign_rows = int(df_promotions["campaign_id"].isin(successful_campaign_ids).sum())
    success_flag_counts = (
        df_promotions["promocion_exitosa_flag"]
        .value_counts()
        .reindex([0, 1])
        .fillna(0)
        .astype(int)
    )
    campaign_success_threshold = int(campaign_sales.iloc[top_campaign_count - 1])

    duplicate_text = pd.Series(duplicate_checks).to_string()
    null_text = pd.Series(null_checks).to_string()
    sample_text = df_promotions.head(10).to_string(index=False)

    report = (
        "VALIDATION REPORT - data_sintetica_clientco\n"
        "==========================================\n\n"
        "Row counts:\n"
        f"- promociones.csv: {len(df_promotions):,}\n"
        f"- facturacion.csv: {len(df_financials):,}\n"
        f"- maestro_productos.csv: {len(df_products):,}\n"
        f"- catalogo.csv: {len(df_catalog):,}\n"
        f"- data_dictionary.csv: {len(df_dictionary):,}\n\n"
        "Entity counts:\n"
        f"- productos unicos: {df_products['product_id'].nunique():,}\n"
        f"- campanas unicas: {df_promotions['campaign_id'].nunique():,}\n"
        f"- mercados unicos: {df_promotions['market_id'].nunique():,}\n\n"
        "Successful promotion flag:\n"
        f"- campanas en top 30% por unidades vendidas totales: {top_campaign_count:,} de {len(campaign_sales):,}\n"
        f"- umbral minimo de unidades de campana exitosa: {campaign_success_threshold:,}\n"
        f"- filas con promocion_exitosa_flag=1: {success_flag_counts.loc[1]:,}\n"
        f"- filas con promocion_exitosa_flag=0: {success_flag_counts.loc[0]:,}\n"
        f"- filas pertenecientes a campanas exitosas segun recomputo: {successful_campaign_rows:,}\n\n"
        "Performance distribution:\n"
        f"- Bajo: {performance_counts['Bajo']:,} ({performance_pct['Bajo']}%)\n"
        f"- Medio: {performance_counts['Medio']:,} ({performance_pct['Medio']}%)\n"
        f"- Alto: {performance_counts['Alto']:,} ({performance_pct['Alto']}%)\n\n"
        "Outliers:\n"
        f"- registros con unidades_vendidas > 10,000: {outlier_count:,} ({outlier_pct}%)\n\n"
        "unidades_vendidas stats:\n"
        f"- min: {stats['min']}\n"
        f"- max: {stats['max']}\n"
        f"- mean: {stats['mean']}\n"
        f"- median: {stats['median']}\n"
        f"- p01: {round(unit_percentiles.loc[0.01], 4)}\n"
        f"- p05: {round(unit_percentiles.loc[0.05], 4)}\n"
        f"- p10: {round(unit_percentiles.loc[0.10], 4)}\n"
        f"- p25: {round(unit_percentiles.loc[0.25], 4)}\n"
        f"- p50: {round(unit_percentiles.loc[0.50], 4)}\n"
        f"- p75: {round(unit_percentiles.loc[0.75], 4)}\n"
        f"- p90: {round(unit_percentiles.loc[0.90], 4)}\n"
        f"- p95: {round(unit_percentiles.loc[0.95], 4)}\n"
        f"- p99: {round(unit_percentiles.loc[0.99], 4)}\n\n"
        "Duplicate key checks:\n"
        f"{duplicate_text}\n\n"
        "Null checks:\n"
        f"{null_text}\n\n"
        "Contract confirmations:\n"
        f"- promociones.csv tiene exactamente 378,000 filas: {len(df_promotions) == PROMO_ROWS_EXPECTED}\n"
        f"- catalogo.csv tiene exactamente 63,000 filas: {len(df_catalog) == CATALOG_ROWS_EXPECTED}\n"
        f"- facturacion.csv tiene exactamente 378,000 filas: {len(df_financials) == PROMO_ROWS_EXPECTED}\n"
        f"- maestro_productos.csv tiene 1,200 filas: {len(df_products) == PRODUCTS_TOTAL}\n\n"
        "Leakage note:\n"
        "- Variables marcadas como known_pre_campaign son conocidas antes del lanzamiento o calculadas solo con campanas anteriores.\n"
        "- Variables marcadas como target o post_campaign_actual no deben usarse como features pre-campana.\n\n"
        "Sample 10 rows from promociones.csv:\n"
        f"{sample_text}"
    )

    (output_dir / "validation_report.txt").write_text(report + "\n", encoding="utf-8")
    print(report)


def main():
    rng = np.random.default_rng(SEED)
    OUTPUT_DIR.mkdir(exist_ok=True)

    for file_name in [
        "promociones.csv",
        "facturacion.csv",
        "maestro_productos.csv",
        "catalogo.csv",
        "data_dictionary.csv",
        "validation_report.txt",
        "campaigns.csv",
    ]:
        output_file = OUTPUT_DIR / file_name
        if output_file.exists():
            output_file.unlink()

    print("Creating campaigns...")
    df_campaigns = create_campaigns(rng)

    print("Creating product master...")
    df_products = create_product_master(rng)

    print("Creating catalog...")
    df_catalog = create_catalog(df_campaigns, df_products, rng)

    print("Creating promotions and demand...")
    df_promotions_full = create_promotions(df_campaigns, df_products, df_catalog, rng)

    print("Creating financials...")
    df_financials_full = create_financials(df_promotions_full, df_products, rng)

    print("Selecting requested output columns...")
    df_promotions, df_financials, df_products, df_catalog = select_output_columns(
        df_promotions_full,
        df_financials_full,
        df_products,
        df_catalog,
    )

    print("Creating data dictionary...")
    df_dictionary = create_data_dictionary()

    print("Writing files...")
    df_products.to_csv(OUTPUT_DIR / "maestro_productos.csv", index=False)
    df_catalog.to_csv(OUTPUT_DIR / "catalogo.csv", index=False)
    df_promotions.to_csv(OUTPUT_DIR / "promociones.csv", index=False)
    df_financials.to_csv(OUTPUT_DIR / "facturacion.csv", index=False)
    df_dictionary.to_csv(OUTPUT_DIR / "data_dictionary.csv", index=False)

    print("Validating outputs...")
    validate_outputs(df_promotions, df_financials, df_products, df_catalog, df_dictionary, OUTPUT_DIR)
    print("Done.")


if __name__ == "__main__":
    main()
