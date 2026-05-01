from pathlib import Path

import numpy as np
import pandas as pd


SEED = 42
TARGET_PRODUCTS = 1000
PRODUCTS_FILE = Path("data_sintetica_clientco/maestro_productos.csv")
PROMOTIONS_FILE = Path("data_sintetica_clientco/promociones.csv")
OUTPUT_FILE = Path("Campain_test.csv")

ID_COLUMNS = {"product_id", "sku"}
EXCLUDE_NUMERIC_COLUMNS = {"synthetic_quality_flag"}
REFERENCE_TOP_QUANTILE = 0.70
REFERENCE_BOTTOM_QUANTILE = 0.40


def normalize(series):
    min_value = series.min()
    max_value = series.max()
    if max_value == min_value:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - min_value) / (max_value - min_value)


def product_history(promotions):
    history = promotions.groupby("product_id", as_index=False).agg(
        historical_success_rate=("promocion_exitosa_flag", "mean"),
        historical_avg_units=("unidades_vendidas", "mean"),
        historical_p90_units=("unidades_vendidas", lambda s: s.quantile(0.90)),
        historical_max_units=("unidades_vendidas", "max"),
        historical_rows=("product_id", "size"),
    )
    history["historical_success_score"] = (
        0.45 * normalize(history["historical_success_rate"])
        + 0.30 * normalize(np.log1p(history["historical_avg_units"]))
        + 0.20 * normalize(np.log1p(history["historical_p90_units"]))
        + 0.05 * normalize(np.log1p(history["historical_max_units"]))
    )
    return history


def feature_matrix(products_with_history):
    numeric_cols = [
        col
        for col in products_with_history.select_dtypes(include=[np.number]).columns
        if col not in ID_COLUMNS
        and col not in EXCLUDE_NUMERIC_COLUMNS
        and not col.startswith("historical_")
    ]
    categorical_cols = [
        col
        for col in products_with_history.select_dtypes(include=["object"]).columns
        if col not in ID_COLUMNS
    ]

    numeric = products_with_history[numeric_cols].copy()
    numeric = (numeric - numeric.mean()) / numeric.std(ddof=0).replace(0, 1)
    categorical = pd.get_dummies(
        products_with_history[categorical_cols],
        prefix=categorical_cols,
        dtype=float,
    )
    matrix = pd.concat([numeric.reset_index(drop=True), categorical.reset_index(drop=True)], axis=1)
    return matrix.astype(float)


def add_similarity_metrics(products, history):
    products_with_history = products.merge(history, on="product_id", how="left")
    historical_cols = [col for col in history.columns if col != "product_id"]
    products_with_history[historical_cols] = products_with_history[historical_cols].fillna(0)

    success_cutoff = products_with_history["historical_success_score"].quantile(REFERENCE_TOP_QUANTILE)
    fail_cutoff = products_with_history["historical_success_score"].quantile(REFERENCE_BOTTOM_QUANTILE)
    products_with_history["historical_reference_label"] = np.select(
        [
            products_with_history["historical_success_score"] >= success_cutoff,
            products_with_history["historical_success_score"] <= fail_cutoff,
        ],
        ["historical_success_reference", "historical_non_success_reference"],
        default="historical_neutral_reference",
    )

    matrix = feature_matrix(products_with_history)
    success_mask = products_with_history["historical_reference_label"] == "historical_success_reference"
    fail_mask = products_with_history["historical_reference_label"] == "historical_non_success_reference"
    success_centroid = matrix.loc[success_mask].mean(axis=0).to_numpy()
    fail_centroid = matrix.loc[fail_mask].mean(axis=0).to_numpy()
    values = matrix.to_numpy()

    success_distance = np.sqrt(((values - success_centroid) ** 2).sum(axis=1))
    fail_distance = np.sqrt(((values - fail_centroid) ** 2).sum(axis=1))
    products_with_history["similarity_success_distance"] = success_distance
    products_with_history["similarity_non_success_distance"] = fail_distance
    products_with_history["similarity_margin"] = fail_distance - success_distance
    products_with_history["nearest_cluster_decision"] = np.where(
        products_with_history["similarity_margin"] > 0,
        "closer_to_success",
        "closer_to_non_success",
    )
    return products_with_history


def select_campaign_candidates(scored_products, target_products=TARGET_PRODUCTS):
    eligible = scored_products[
        (scored_products["active_flag"] == 1)
        & (scored_products["discontinued_flag"] == 0)
    ].copy()
    if len(eligible) < target_products:
        raise ValueError(
            f"Solo hay {len(eligible)} productos activos/no discontinuados; se requieren {target_products}."
        )

    eligible["success_affinity_score"] = (
        0.70 * normalize(eligible["similarity_margin"])
        + 0.30 * normalize(eligible["historical_success_score"])
    )
    selected = (
        eligible.sort_values(
            ["success_affinity_score", "similarity_margin", "historical_success_score"],
            ascending=False,
        )
        .head(target_products)
        .copy()
    )
    selected["selection_reason"] = "selected_top_success_affinity"
    selected["candidate_decision"] = "include_by_success_affinity"
    selected["cluster_include_flag"] = 1
    selected["cluster_acceptance_cutoff"] = selected["success_affinity_score"].min()
    selected = selected.reset_index(drop=True)
    selected.insert(0, "selection_rank", np.arange(1, len(selected) + 1))
    selected.insert(1, "random_seed", SEED)
    selected.insert(2, "candidate_generation_method", "similarity_to_historical_success_cluster")
    return selected


def main():
    if not PRODUCTS_FILE.exists() or not PROMOTIONS_FILE.exists():
        raise FileNotFoundError("Faltan maestro_productos.csv o promociones.csv.")

    products = pd.read_csv(PRODUCTS_FILE)
    promotions = pd.read_csv(
        PROMOTIONS_FILE,
        usecols=["product_id", "promocion_exitosa_flag", "unidades_vendidas"],
    )
    history = product_history(promotions)
    scored_products = add_similarity_metrics(products, history)
    selected = select_campaign_candidates(scored_products)
    selected.to_csv(OUTPUT_FILE, index=False)

    print(f"Archivo creado: {OUTPUT_FILE}")
    print(f"Filas: {len(selected):,}")
    print(f"Productos unicos: {selected['product_id'].nunique():,}")
    print("Motivos de seleccion:")
    print(selected["selection_reason"].value_counts().to_string())
    print("Decision final:")
    print(selected["candidate_decision"].value_counts().to_string())
    print("Diagnostico de centro mas cercano:")
    print(selected["nearest_cluster_decision"].value_counts().to_string())
    print(f"Affinity cutoff: {selected['cluster_acceptance_cutoff'].iloc[0]:.4f}")
    print("Categorias:")
    print(selected["category"].value_counts().sort_index().to_string())
    print("Segmentos:")
    print(selected["segment"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
