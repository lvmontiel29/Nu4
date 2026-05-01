import math
import re
from pathlib import Path

import numpy as np
import pandas as pd


SEED = 42
DATA_DIR = Path("data_sintetica_clientco")
OUTPUT_DIR = Path("model_outputs_clientco")
OUTPUT_FILES = [
    "campaign_success_modeling_table.csv",
    "campaign_success_predictions.csv",
    "campaign_success_feature_importance.csv",
    "campaign_success_confusion_matrix.csv",
    "campaign_success_optimization_results.csv",
    "campaign_success_xgboost_report.txt",
]

PROMOTIONS_FILE = DATA_DIR / "promociones.csv"
FINANCIALS_FILE = DATA_DIR / "facturacion.csv"
PRODUCTS_FILE = DATA_DIR / "maestro_productos.csv"
CATALOG_FILE = DATA_DIR / "catalogo.csv"

TARGET_COL = "campaign_success_flag"
LEAKAGE_COLUMNS = {
    "unidades_vendidas",
    "promocion_exitosa_flag",
    "gross_sales_amount",
    "net_sales_amount",
    "gross_profit",
    "net_profit",
}


def slugify(value):
    value = str(value).strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_")


def require_xgboost():
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ImportError(
            "Falta instalar xgboost. Instala la dependencia con: python -m pip install xgboost"
        ) from exc
    return XGBClassifier


def load_data():
    required_files = [PROMOTIONS_FILE, FINANCIALS_FILE, PRODUCTS_FILE, CATALOG_FILE]
    missing = [str(path) for path in required_files if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Faltan archivos sinteticos. Ejecuta primero python generate_synthetic_clientco_data.py\n"
            + "\n".join(missing)
        )

    promotions = pd.read_csv(PROMOTIONS_FILE)
    financials = pd.read_csv(FINANCIALS_FILE)
    products = pd.read_csv(PRODUCTS_FILE)
    catalog = pd.read_csv(CATALOG_FILE)
    return promotions, financials, products, catalog


def proportions_by_campaign(df, column, prefix):
    table = (
        pd.crosstab(df["campaign_id"], df[column], normalize="index")
        .rename(columns=lambda value: f"{prefix}_{slugify(value)}")
        .reset_index()
    )
    return table


def aggregate_numeric(df, group_col, numeric_cols, prefix):
    aggregations = {}
    for col in numeric_cols:
        aggregations[f"{prefix}_{col}_mean"] = (col, "mean")
        aggregations[f"{prefix}_{col}_std"] = (col, "std")
        aggregations[f"{prefix}_{col}_min"] = (col, "min")
        aggregations[f"{prefix}_{col}_max"] = (col, "max")
        aggregations[f"{prefix}_{col}_median"] = (col, "median")
        aggregations[f"{prefix}_{col}_p90"] = (col, lambda s: s.quantile(0.90))
    return df.groupby(group_col).agg(**aggregations).reset_index()


def build_campaign_dataset(promotions, financials, products, catalog):
    campaign_base = (
        promotions.groupby("campaign_id", as_index=False)
        .agg(
            campaign_success_flag=("promocion_exitosa_flag", "max"),
            campaign_number_global=("campaign_number_global", "first"),
            campaign_number_year=("campaign_number_year", "first"),
            promo_rows=("promo_id", "count"),
            product_count=("product_id", "nunique"),
            market_count=("market_id", "nunique"),
            brand_count=("brand", "nunique"),
        )
        .sort_values("campaign_number_global")
    )

    promo_plan = promotions.drop(columns=["unidades_vendidas", "promocion_exitosa_flag"])
    promo_numeric = promo_plan.groupby("campaign_id", as_index=False).agg(
        hero_product_share=("hero_product_flag", "mean"),
        new_product_share=("new_product_flag", "mean"),
    )

    for col, prefix in [
        ("segment", "mix_segment"),
        ("market_name", "mix_market"),
        ("tipo_promocion", "mix_promo_type"),
        ("category", "mix_category"),
        ("subcategory", "mix_subcategory"),
        ("product_lifecycle_stage", "mix_lifecycle"),
    ]:
        promo_numeric = promo_numeric.merge(
            proportions_by_campaign(promo_plan, col, prefix),
            on="campaign_id",
            how="left",
        )

    top_brands = promo_plan["brand"].value_counts().head(12).index
    brand_plan = promo_plan.assign(brand_top=promo_plan["brand"].where(promo_plan["brand"].isin(top_brands), "otras"))
    promo_numeric = promo_numeric.merge(
        proportions_by_campaign(brand_plan, "brand_top", "mix_brand"),
        on="campaign_id",
        how="left",
    )

    financial_plan = financials.drop(
        columns=[col for col in LEAKAGE_COLUMNS if col in financials.columns],
        errors="ignore",
    )
    financial_features = aggregate_numeric(
        financial_plan,
        "campaign_id",
        ["regular_price", "promo_price", "discount_pct", "unit_cost", "expected_visibility_index"],
        "fin",
    )

    market_financial_features = []
    for market_id, market_df in financial_plan.groupby("market_id"):
        market_agg = market_df.groupby("campaign_id").agg(
            **{
                f"market_{slugify(market_id)}_discount_mean": ("discount_pct", "mean"),
                f"market_{slugify(market_id)}_promo_price_mean": ("promo_price", "mean"),
                f"market_{slugify(market_id)}_visibility_mean": ("expected_visibility_index", "mean"),
            }
        )
        market_financial_features.append(market_agg)
    market_financial_features = pd.concat(market_financial_features, axis=1).reset_index()

    catalog_features = catalog.groupby("campaign_id", as_index=False).agg(
        catalog_page_mean=("page_number", "mean"),
        catalog_page_min=("page_number", "min"),
        catalog_page_median=("page_number", "median"),
        catalog_page_p90=("page_number", lambda s: s.quantile(0.90)),
        catalog_first_10_pages_share=("page_number", lambda s: (s <= 10).mean()),
        catalog_first_30_pages_share=("page_number", lambda s: (s <= 30).mean()),
    )
    for col, prefix in [
        ("catalog_section", "catalog_section"),
        ("catalog_impact_category", "catalog_impact"),
    ]:
        catalog_features = catalog_features.merge(
            proportions_by_campaign(catalog, col, prefix),
            on="campaign_id",
            how="left",
        )

    selected_products = promotions[["campaign_id", "product_id"]].drop_duplicates()
    product_plan = selected_products.merge(products, on="product_id", how="left")
    product_numeric_cols = [
        "package_size",
        "launch_year",
        "product_age_months",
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
    ]
    product_features = product_plan.groupby("campaign_id", as_index=False).agg(
        **{f"product_{col}_mean": (col, "mean") for col in product_numeric_cols},
        **{f"product_{col}_std": (col, "std") for col in product_numeric_cols},
    )
    for col, prefix in [
        ("segment", "product_segment"),
        ("category", "product_category"),
        ("lifecycle_stage", "product_lifecycle"),
        ("price_tier", "product_price_tier"),
        ("target_gender", "product_target_gender"),
    ]:
        product_features = product_features.merge(
            proportions_by_campaign(product_plan, col, prefix),
            on="campaign_id",
            how="left",
        )

    dataset = (
        campaign_base.merge(promo_numeric, on="campaign_id", how="left")
        .merge(financial_features, on="campaign_id", how="left")
        .merge(market_financial_features, on="campaign_id", how="left")
        .merge(catalog_features, on="campaign_id", how="left")
        .merge(product_features, on="campaign_id", how="left")
    )
    dataset = dataset.fillna(0)
    return dataset


def assert_no_leakage(feature_cols):
    leaked = sorted(set(feature_cols) & LEAKAGE_COLUMNS)
    if leaked:
        raise ValueError(f"Features con leakage detectadas: {leaked}")


def clean_feature_columns(dataset, feature_cols):
    clean_cols = []
    removed_cols = []
    for col in feature_cols:
        unique_values = dataset[col].nunique(dropna=False)
        if unique_values <= 1:
            removed_cols.append(col)
            continue
        clean_cols.append(col)
    return clean_cols, removed_cols


def temporal_split(dataset):
    train = dataset[dataset["campaign_number_global"] <= 72].copy()
    test = dataset[dataset["campaign_number_global"] > 72].copy()
    if train.empty or test.empty:
        raise ValueError("El split temporal requiere campanas 1-72 para train y 73-90 para test.")
    return train, test


def optimization_split(dataset):
    train_opt = dataset[dataset["campaign_number_global"] <= 54].copy()
    validation = dataset[
        (dataset["campaign_number_global"] > 54)
        & (dataset["campaign_number_global"] <= 72)
    ].copy()
    train_final = dataset[dataset["campaign_number_global"] <= 72].copy()
    test = dataset[dataset["campaign_number_global"] > 72].copy()
    if train_opt.empty or validation.empty or train_final.empty or test.empty:
        raise ValueError(
            "La optimizacion requiere campanas 1-54 para train, 55-72 para validacion y 73-90 para test."
        )
    return train_opt, validation, train_final, test


def base_xgb_params():
    return {
        "n_estimators": 250,
        "max_depth": 3,
        "learning_rate": 0.045,
        "subsample": 0.90,
        "colsample_bytree": 0.85,
        "min_child_weight": 2,
        "gamma": 0.0,
        "reg_alpha": 0.10,
        "reg_lambda": 2.00,
    }


def candidate_xgb_params():
    base = base_xgb_params()
    candidates = [
        {},
        {"n_estimators": 120, "max_depth": 2, "learning_rate": 0.050, "min_child_weight": 1, "reg_alpha": 0.00, "reg_lambda": 1.50},
        {"n_estimators": 180, "max_depth": 2, "learning_rate": 0.055, "min_child_weight": 2, "reg_alpha": 0.10, "reg_lambda": 2.00},
        {"n_estimators": 220, "max_depth": 2, "learning_rate": 0.035, "min_child_weight": 2, "reg_alpha": 0.20, "reg_lambda": 2.50},
        {"n_estimators": 250, "max_depth": 3, "learning_rate": 0.045, "min_child_weight": 1, "reg_alpha": 0.00, "reg_lambda": 1.50},
        {"n_estimators": 300, "max_depth": 3, "learning_rate": 0.030, "min_child_weight": 2, "reg_alpha": 0.10, "reg_lambda": 2.50},
        {"n_estimators": 180, "max_depth": 3, "learning_rate": 0.070, "subsample": 0.85, "colsample_bytree": 0.75, "min_child_weight": 1},
        {"n_estimators": 260, "max_depth": 4, "learning_rate": 0.030, "subsample": 0.85, "colsample_bytree": 0.85, "min_child_weight": 2, "reg_alpha": 0.20, "reg_lambda": 3.00},
        {"n_estimators": 140, "max_depth": 2, "learning_rate": 0.080, "subsample": 1.00, "colsample_bytree": 0.90, "min_child_weight": 1, "reg_alpha": 0.00, "reg_lambda": 1.00},
    ]
    return [{**base, **candidate} for candidate in candidates]


def fit_xgboost(train, feature_cols, model_params=None):
    XGBClassifier = require_xgboost()
    x_train = train[feature_cols]
    y_train = train[TARGET_COL].astype(int)
    negative = int((y_train == 0).sum())
    positive = int((y_train == 1).sum())
    scale_pos_weight = negative / max(positive, 1)
    params = {**base_xgb_params(), **(model_params or {})}

    model = XGBClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        learning_rate=params["learning_rate"],
        subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"],
        min_child_weight=params["min_child_weight"],
        gamma=params["gamma"],
        reg_alpha=params["reg_alpha"],
        reg_lambda=params["reg_lambda"],
        objective="binary:logistic",
        eval_metric="aucpr",
        random_state=SEED,
        n_jobs=4,
        scale_pos_weight=scale_pos_weight,
    )
    model.fit(x_train, y_train)
    return model


def predict_top_30_percent(probabilities):
    top_n = int(math.ceil(len(probabilities) * 0.30))
    prediction = np.zeros(len(probabilities), dtype=int)
    top_idx = np.argsort(probabilities)[-top_n:]
    prediction[top_idx] = 1
    return prediction


def score_predictions(y_true, probabilities, threshold):
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    def safe_auc(metric_func):
        if len(np.unique(y_true)) < 2:
            return np.nan
        return float(metric_func(y_true, probabilities))

    prediction = (probabilities >= threshold).astype(int)
    return {
        "roc_auc": safe_auc(roc_auc_score),
        "average_precision": safe_auc(average_precision_score),
        "accuracy": float(accuracy_score(y_true, prediction)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
    }


def best_threshold_for_f1(y_true, probabilities):
    from sklearn.metrics import f1_score, precision_score, recall_score

    thresholds = sorted(
        set(np.round(np.linspace(0.05, 0.95, 91), 4)).union(
            set(np.round(probabilities, 4))
        )
    )
    rows = []
    for threshold in thresholds:
        prediction = (probabilities >= threshold).astype(int)
        rows.append(
            {
                "threshold": float(threshold),
                "f1": float(f1_score(y_true, prediction, zero_division=0)),
                "precision": float(precision_score(y_true, prediction, zero_division=0)),
                "recall": float(recall_score(y_true, prediction, zero_division=0)),
                "predicted_success_count": int(prediction.sum()),
            }
        )
    threshold_scores = pd.DataFrame(rows)
    return threshold_scores.sort_values(
        ["f1", "recall", "precision", "threshold"],
        ascending=[False, False, False, True],
    ).iloc[0].to_dict()


def optimize_model_for_f1(train_opt, validation, feature_cols):
    optimization_rows = []
    y_validation = validation[TARGET_COL].astype(int).to_numpy()

    for candidate_id, params in enumerate(candidate_xgb_params(), start=1):
        model = fit_xgboost(train_opt, feature_cols, params)
        probabilities = model.predict_proba(validation[feature_cols])[:, 1]
        threshold_result = best_threshold_for_f1(y_validation, probabilities)
        threshold_metrics = score_predictions(
            y_validation,
            probabilities,
            float(threshold_result["threshold"]),
        )
        row = {
            "candidate_id": candidate_id,
            "selected_threshold": float(threshold_result["threshold"]),
            "validation_f1": threshold_metrics["f1"],
            "validation_precision": threshold_metrics["precision"],
            "validation_recall": threshold_metrics["recall"],
            "validation_accuracy": threshold_metrics["accuracy"],
            "validation_roc_auc": threshold_metrics["roc_auc"],
            "validation_average_precision": threshold_metrics["average_precision"],
            "validation_predicted_success_count": int(threshold_result["predicted_success_count"]),
        }
        row.update(params)
        optimization_rows.append(row)

    optimization_results = pd.DataFrame(optimization_rows).sort_values(
        [
            "validation_f1",
            "validation_recall",
            "validation_precision",
            "validation_accuracy",
            "max_depth",
            "n_estimators",
        ],
        ascending=[False, False, False, False, True, True],
    ).reset_index(drop=True)
    best_row = optimization_results.iloc[0].to_dict()
    best_params = {
        key: best_row[key]
        for key in base_xgb_params()
    }
    best_params["n_estimators"] = int(best_params["n_estimators"])
    best_params["max_depth"] = int(best_params["max_depth"])
    best_params["min_child_weight"] = int(best_params["min_child_weight"])
    best_threshold = float(best_row["selected_threshold"])
    return best_params, best_threshold, optimization_results


def make_confusion_matrix_table(y_true, prediction, label):
    from sklearn.metrics import confusion_matrix

    matrix = confusion_matrix(y_true, prediction, labels=[0, 1])
    table = pd.DataFrame(
        matrix,
        index=["actual_0", "actual_1"],
        columns=["predicted_0", "predicted_1"],
    ).reset_index(names="actual_label")
    table.insert(0, "evaluation", label)
    return table, matrix.tolist()


def evaluate_model(model, train, test, feature_cols, optimized_threshold=0.50):
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    x_test = test[feature_cols]
    y_test = test[TARGET_COL].astype(int).to_numpy()
    probabilities = model.predict_proba(x_test)[:, 1]
    pred_05 = (probabilities >= 0.50).astype(int)
    pred_optimized = (probabilities >= optimized_threshold).astype(int)
    pred_top_30 = predict_top_30_percent(probabilities)

    threshold_05_metrics = score_predictions(y_test, probabilities, 0.50)
    optimized_metrics = score_predictions(y_test, probabilities, optimized_threshold)

    metrics = {
        "test_campaigns": len(test),
        "test_success_rate": float(y_test.mean()),
        "roc_auc": threshold_05_metrics["roc_auc"],
        "average_precision": threshold_05_metrics["average_precision"],
        "optimized_threshold": float(optimized_threshold),
        "accuracy_optimized_f1_threshold": optimized_metrics["accuracy"],
        "precision_optimized_f1_threshold": optimized_metrics["precision"],
        "recall_optimized_f1_threshold": optimized_metrics["recall"],
        "f1_optimized_f1_threshold": optimized_metrics["f1"],
        "accuracy_threshold_0_50": threshold_05_metrics["accuracy"],
        "precision_threshold_0_50": threshold_05_metrics["precision"],
        "recall_threshold_0_50": threshold_05_metrics["recall"],
        "f1_threshold_0_50": threshold_05_metrics["f1"],
        "accuracy_top_30_percent": float(accuracy_score(y_test, pred_top_30)),
        "precision_top_30_percent": float(precision_score(y_test, pred_top_30, zero_division=0)),
        "recall_top_30_percent": float(recall_score(y_test, pred_top_30, zero_division=0)),
        "f1_top_30_percent": float(f1_score(y_test, pred_top_30, zero_division=0)),
    }
    metrics["confusion_matrix_optimized_f1_threshold"] = confusion_matrix(y_test, pred_optimized, labels=[0, 1]).tolist()
    metrics["confusion_matrix_threshold_0_50"] = confusion_matrix(y_test, pred_05, labels=[0, 1]).tolist()
    metrics["confusion_matrix_top_30_percent"] = confusion_matrix(y_test, pred_top_30, labels=[0, 1]).tolist()

    predictions = test[
        ["campaign_id", "campaign_number_global", "campaign_number_year", TARGET_COL]
    ].copy()
    predictions["success_probability"] = probabilities
    predictions["optimized_f1_threshold"] = optimized_threshold
    predictions["pred_success_optimized_f1"] = pred_optimized
    predictions["pred_success_threshold_0_50"] = pred_05
    predictions["pred_success_top_30_percent"] = pred_top_30
    predictions = predictions.sort_values("success_probability", ascending=False)
    confusion_tables = [
        make_confusion_matrix_table(
            y_test,
            pred_optimized,
            "test_optimized_f1_threshold",
        )[0],
        make_confusion_matrix_table(
            y_test,
            pred_05,
            "test_threshold_0_50",
        )[0],
        make_confusion_matrix_table(
            y_test,
            pred_top_30,
            "test_top_30_percent",
        )[0],
    ]
    confusion_table = pd.concat(confusion_tables, ignore_index=True)
    return metrics, predictions, confusion_table


def feature_importance_table(model, feature_cols):
    booster = model.get_booster()
    importance_frames = []
    for importance_type in ["gain", "weight", "cover"]:
        scores = booster.get_score(importance_type=importance_type)
        frame = pd.DataFrame(
            {
                "feature": feature_cols,
                importance_type: [scores.get(feature, 0.0) for feature in feature_cols],
            }
        )
        importance_frames.append(frame)

    importance = importance_frames[0]
    for frame in importance_frames[1:]:
        importance = importance.merge(frame, on="feature", how="left")
    total_gain = importance["gain"].sum()
    importance["gain_pct"] = np.where(total_gain > 0, importance["gain"] / total_gain, 0.0)
    return importance.sort_values(["gain", "weight"], ascending=False).reset_index(drop=True)


def feature_effect_table(dataset, feature_cols, importance):
    successful = dataset[dataset[TARGET_COL] == 1]
    not_successful = dataset[dataset[TARGET_COL] == 0]
    rows = []
    for feature in feature_cols:
        success_mean = successful[feature].mean()
        not_success_mean = not_successful[feature].mean()
        rows.append(
            {
                "feature": feature,
                "mean_successful_campaigns": success_mean,
                "mean_not_successful_campaigns": not_success_mean,
                "difference_success_minus_not": success_mean - not_success_mean,
            }
        )
    effects = pd.DataFrame(rows)
    return importance.merge(effects, on="feature", how="left")


def create_report(
    metrics,
    importance_with_effects,
    train_opt,
    validation,
    train_final,
    test,
    feature_cols,
    removed_cols,
    best_params,
    optimization_results,
):
    top_features = importance_with_effects.head(20)
    best_optimization = optimization_results.iloc[0]
    top_lines = []
    for row in top_features.itertuples(index=False):
        direction = "mayor en exitosas" if row.difference_success_minus_not > 0 else "mayor en no exitosas"
        top_lines.append(
            f"- {row.feature}: gain_pct={row.gain_pct:.4f}, diff={row.difference_success_minus_not:.4f} ({direction})"
        )

    return "\n".join(
        [
            "XGBOOST CAMPAIGN SUCCESS CLASSIFIER",
            "===================================",
            "",
            "Target:",
            "- campaign_success_flag = 1 si la campana esta en el top 30% por unidades vendidas totales.",
            "",
            "Leakage control:",
            "- No se usan unidades_vendidas, promocion_exitosa_flag a nivel fila, ventas, utilidades ni importes post-campana como features.",
            "- Las features se agregan a nivel campaign_id usando variables disponibles antes de ejecutar la campana.",
            "",
            "Temporal split:",
            f"- train optimizacion campanas 1-54: {len(train_opt)} campanas, tasa de exito {train_opt[TARGET_COL].mean():.4f}",
            f"- validacion umbral/hiperparametros campanas 55-72: {len(validation)} campanas, tasa de exito {validation[TARGET_COL].mean():.4f}",
            f"- train final campanas 1-72: {len(train_final)} campanas, tasa de exito {train_final[TARGET_COL].mean():.4f}",
            f"- test campanas 73-90: {len(test)} campanas, tasa de exito {test[TARGET_COL].mean():.4f}",
            f"- numero de features: {len(feature_cols)}",
            f"- features constantes removidas: {len(removed_cols)}",
            f"- columnas removidas: {', '.join(removed_cols) if removed_cols else 'ninguna'}",
            "",
            "F1 optimization:",
            f"- candidatos evaluados: {len(optimization_results)}",
            f"- candidato ganador: {int(best_optimization['candidate_id'])}",
            f"- umbral seleccionado en validacion: {metrics['optimized_threshold']:.4f}",
            f"- F1 validacion: {best_optimization['validation_f1']:.4f}",
            f"- precision validacion: {best_optimization['validation_precision']:.4f}",
            f"- recall validacion: {best_optimization['validation_recall']:.4f}",
            f"- parametros XGBoost: {best_params}",
            "",
            "Metrics on 2024 holdout:",
            f"- ROC AUC: {metrics['roc_auc']:.4f}",
            f"- Average precision: {metrics['average_precision']:.4f}",
            f"- Accuracy optimized F1 threshold: {metrics['accuracy_optimized_f1_threshold']:.4f}",
            f"- Precision optimized F1 threshold: {metrics['precision_optimized_f1_threshold']:.4f}",
            f"- Recall optimized F1 threshold: {metrics['recall_optimized_f1_threshold']:.4f}",
            f"- F1 optimized F1 threshold: {metrics['f1_optimized_f1_threshold']:.4f}",
            f"- Confusion matrix optimized [[TN, FP], [FN, TP]]: {metrics['confusion_matrix_optimized_f1_threshold']}",
            f"- Accuracy threshold 0.50: {metrics['accuracy_threshold_0_50']:.4f}",
            f"- Precision threshold 0.50: {metrics['precision_threshold_0_50']:.4f}",
            f"- Recall threshold 0.50: {metrics['recall_threshold_0_50']:.4f}",
            f"- F1 threshold 0.50: {metrics['f1_threshold_0_50']:.4f}",
            f"- Confusion matrix threshold 0.50 [[TN, FP], [FN, TP]]: {metrics['confusion_matrix_threshold_0_50']}",
            f"- Accuracy top 30% ranking: {metrics['accuracy_top_30_percent']:.4f}",
            f"- Precision top 30% ranking: {metrics['precision_top_30_percent']:.4f}",
            f"- Recall top 30% ranking: {metrics['recall_top_30_percent']:.4f}",
            f"- F1 top 30% ranking: {metrics['f1_top_30_percent']:.4f}",
            f"- Confusion matrix top 30% [[TN, FP], [FN, TP]]: {metrics['confusion_matrix_top_30_percent']}",
            "",
            "Top feature drivers by XGBoost gain:",
            *top_lines,
            "",
            "Interpretacion:",
            "- gain_pct mide cuanto uso XGBoost esa variable para separar campanas exitosas vs no exitosas.",
            "- diff compara el promedio de la variable en campanas exitosas contra no exitosas; no implica causalidad por si solo.",
            "- La optimizacion maximiza F1 en la ventana de validacion, no en el test final.",
            "- Las importancias son exploratorias porque solo hay 90 campanas historicas.",
        ]
    ) + "\n"


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    for file_name in OUTPUT_FILES:
        output_file = OUTPUT_DIR / file_name
        if output_file.exists():
            output_file.unlink()

    promotions, financials, products, catalog = load_data()
    campaign_dataset = build_campaign_dataset(promotions, financials, products, catalog)
    feature_cols = [
        col
        for col in campaign_dataset.columns
        if col not in {"campaign_id", TARGET_COL}
    ]
    assert_no_leakage(feature_cols)
    feature_cols, removed_cols = clean_feature_columns(campaign_dataset, feature_cols)

    train_opt, validation, train, test = optimization_split(campaign_dataset)
    best_params, best_threshold, optimization_results = optimize_model_for_f1(
        train_opt,
        validation,
        feature_cols,
    )
    model = fit_xgboost(train, feature_cols, best_params)
    metrics, predictions, confusion_table = evaluate_model(
        model,
        train,
        test,
        feature_cols,
        optimized_threshold=best_threshold,
    )
    importance = feature_importance_table(model, feature_cols)
    importance_with_effects = feature_effect_table(campaign_dataset, feature_cols, importance)
    report = create_report(
        metrics,
        importance_with_effects,
        train_opt,
        validation,
        train,
        test,
        feature_cols,
        removed_cols,
        best_params,
        optimization_results,
    )

    campaign_dataset.to_csv(OUTPUT_DIR / "campaign_success_modeling_table.csv", index=False)
    predictions.to_csv(OUTPUT_DIR / "campaign_success_predictions.csv", index=False)
    importance_with_effects.to_csv(OUTPUT_DIR / "campaign_success_feature_importance.csv", index=False)
    confusion_table.to_csv(OUTPUT_DIR / "campaign_success_confusion_matrix.csv", index=False)
    optimization_results.to_csv(OUTPUT_DIR / "campaign_success_optimization_results.csv", index=False)
    (OUTPUT_DIR / "campaign_success_xgboost_report.txt").write_text(report, encoding="utf-8")
    print(report)
    print(f"Outputs escritos en: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
