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


SHAP_OUTPUT_FILES = [
    "campaign_success_shap_feature_summary.csv",
    "campaign_success_shap_values.csv",
    "campaign_success_shap_local_top_contributions.csv",
    "campaign_success_shap_report.txt",
]


def sigmoid(values):
    return 1 / (1 + np.exp(-values))


def clean_old_outputs(output_dir):
    output_dir.mkdir(exist_ok=True)
    for file_name in SHAP_OUTPUT_FILES:
        output_file = output_dir / file_name
        if output_file.exists():
            output_file.unlink()


def prepare_model_and_data():
    promotions, financials, products, catalog = load_data()
    campaign_dataset = build_campaign_dataset(promotions, financials, products, catalog)
    feature_cols = [
        col
        for col in campaign_dataset.columns
        if col not in {"campaign_id", TARGET_COL}
    ]
    assert_no_leakage(feature_cols)
    feature_cols, removed_cols = clean_feature_columns(campaign_dataset, feature_cols)
    train, test = temporal_split(campaign_dataset)
    model = fit_xgboost(train, feature_cols)
    return model, campaign_dataset, train, test, feature_cols, removed_cols


def compute_native_xgboost_shap(model, data, feature_cols):
    try:
        import xgboost as xgb
    except ImportError as exc:
        raise ImportError(
            "Falta instalar xgboost. Instala la dependencia con: python -m pip install xgboost"
        ) from exc

    x_data = data[feature_cols]
    dmatrix = xgb.DMatrix(x_data, feature_names=feature_cols)
    contributions = model.get_booster().predict(dmatrix, pred_contribs=True)
    shap_values = contributions[:, :-1]
    bias_values = contributions[:, -1]
    margins = shap_values.sum(axis=1) + bias_values
    probabilities_from_shap = sigmoid(margins)
    probabilities_model = model.predict_proba(x_data)[:, 1]

    if not np.allclose(probabilities_from_shap, probabilities_model, atol=1e-5):
        max_diff = float(np.max(np.abs(probabilities_from_shap - probabilities_model)))
        raise ValueError(f"SHAP no reconstruye la probabilidad del modelo. max_diff={max_diff}")

    return shap_values, bias_values, probabilities_from_shap


def make_shap_values_table(data, feature_cols, shap_values, bias_values, probabilities, split_name):
    shap_table = pd.DataFrame(shap_values, columns=[f"shap_{col}" for col in feature_cols])
    metadata = data[["campaign_id", "campaign_number_global", "campaign_number_year", TARGET_COL]].reset_index(drop=True)
    metadata["split"] = split_name
    metadata["base_value_log_odds"] = bias_values
    metadata["model_probability"] = probabilities
    metadata["model_margin_log_odds"] = shap_values.sum(axis=1) + bias_values
    return pd.concat([metadata, shap_table], axis=1)


def correlation_or_zero(values, shap_values):
    if np.std(values) == 0 or np.std(shap_values) == 0:
        return 0.0
    return float(np.corrcoef(values, shap_values)[0, 1])


def make_feature_summary(campaign_dataset, train, test, feature_cols, shap_all, shap_test):
    all_feature_values = campaign_dataset[feature_cols].reset_index(drop=True)
    test_feature_values = test[feature_cols].reset_index(drop=True)
    successful = campaign_dataset[campaign_dataset[TARGET_COL] == 1]
    not_successful = campaign_dataset[campaign_dataset[TARGET_COL] == 0]

    rows = []
    for index, feature in enumerate(feature_cols):
        all_values = all_feature_values[feature].to_numpy()
        test_values = test_feature_values[feature].to_numpy()
        all_shap_values = shap_all[:, index]
        test_shap_values = shap_test[:, index]
        success_mean = float(successful[feature].mean())
        not_success_mean = float(not_successful[feature].mean())
        rows.append(
            {
                "feature": feature,
                "mean_abs_shap_all_campaigns": float(np.mean(np.abs(all_shap_values))),
                "mean_abs_shap_test_campaigns": float(np.mean(np.abs(test_shap_values))),
                "mean_shap_test_campaigns": float(np.mean(test_shap_values)),
                "median_abs_shap_test_campaigns": float(np.median(np.abs(test_shap_values))),
                "max_abs_shap_test_campaigns": float(np.max(np.abs(test_shap_values))),
                "mean_feature_value_all_campaigns": float(np.mean(all_values)),
                "mean_feature_value_test_campaigns": float(np.mean(test_values)),
                "mean_successful_campaigns": success_mean,
                "mean_not_successful_campaigns": not_success_mean,
                "difference_success_minus_not": success_mean - not_success_mean,
                "corr_feature_value_vs_shap_all": correlation_or_zero(all_values, all_shap_values),
                "direction_when_feature_increases": "aumenta_probabilidad"
                if correlation_or_zero(all_values, all_shap_values) > 0
                else "reduce_probabilidad"
                if correlation_or_zero(all_values, all_shap_values) < 0
                else "sin_direccion_clara",
            }
        )

    summary = pd.DataFrame(rows)
    return summary.sort_values(
        ["mean_abs_shap_test_campaigns", "mean_abs_shap_all_campaigns"],
        ascending=False,
    ).reset_index(drop=True)


def make_local_top_contributions(test, feature_cols, shap_test, top_n=8):
    feature_values = test[feature_cols].reset_index(drop=True)
    metadata = test[["campaign_id", "campaign_number_global", "campaign_number_year", TARGET_COL]].reset_index(drop=True)
    rows = []

    for row_index in range(len(test)):
        contribution_order = np.argsort(np.abs(shap_test[row_index]))[::-1][:top_n]
        for rank, feature_index in enumerate(contribution_order, start=1):
            shap_value = float(shap_test[row_index, feature_index])
            rows.append(
                {
                    "campaign_id": metadata.loc[row_index, "campaign_id"],
                    "campaign_number_global": int(metadata.loc[row_index, "campaign_number_global"]),
                    "campaign_number_year": int(metadata.loc[row_index, "campaign_number_year"]),
                    TARGET_COL: int(metadata.loc[row_index, TARGET_COL]),
                    "rank": rank,
                    "feature": feature_cols[feature_index],
                    "feature_value": float(feature_values.iloc[row_index, feature_index]),
                    "shap_value_log_odds": shap_value,
                    "contribution_direction": "empuja_a_exitosa" if shap_value > 0 else "empuja_a_no_exitosa",
                    "abs_shap_value_log_odds": abs(shap_value),
                }
            )

    return pd.DataFrame(rows)


def create_shap_report(feature_summary, shap_values_table, local_top, train, test, feature_cols, removed_cols):
    base_value = float(shap_values_table["base_value_log_odds"].mean())
    base_probability = float(sigmoid(base_value))
    top_features = feature_summary.head(20)
    top_feature_lines = []
    for row in top_features.itertuples(index=False):
        direction = "incrementos suelen subir probabilidad" if row.corr_feature_value_vs_shap_all > 0 else "incrementos suelen bajar probabilidad" if row.corr_feature_value_vs_shap_all < 0 else "sin direccion clara"
        top_feature_lines.append(
            f"- {row.feature}: mean_abs_shap_test={row.mean_abs_shap_test_campaigns:.4f}, "
            f"mean_shap_test={row.mean_shap_test_campaigns:.4f}, "
            f"corr={row.corr_feature_value_vs_shap_all:.4f} ({direction})"
        )

    local_lines = []
    for campaign_id, campaign_rows in local_top.groupby("campaign_id", sort=False):
        first = campaign_rows.iloc[0]
        top_bits = [
            f"{row.feature}={row.shap_value_log_odds:.3f}"
            for row in campaign_rows.head(3).itertuples(index=False)
        ]
        local_lines.append(
            f"- {campaign_id} (target={int(first[TARGET_COL])}): " + ", ".join(top_bits)
        )

    return "\n".join(
        [
            "SHAP ANALYSIS - XGBOOST CAMPAIGN SUCCESS",
            "=========================================",
            "",
            "Metodo:",
            "- Usa TreeSHAP nativo de XGBoost mediante Booster.predict(pred_contribs=True).",
            "- Los valores SHAP estan en log-odds; valores positivos empujan hacia campana exitosa.",
            "- La suma de SHAP + base_value reconstruye la probabilidad del modelo via sigmoid.",
            "",
            "Scope:",
            f"- train campanas 1-72: {len(train)} campanas",
            f"- test campanas 73-90: {len(test)} campanas",
            f"- features usadas: {len(feature_cols)}",
            f"- features constantes removidas antes de entrenar: {len(removed_cols)}",
            f"- base_value_log_odds promedio: {base_value:.4f}",
            f"- base_probability aproximada: {base_probability:.4f}",
            "",
            "Leakage control:",
            "- Se reutiliza el mismo pipeline del clasificador XGBoost.",
            "- No se usan unidades_vendidas, promocion_exitosa_flag, ventas, utilidades ni importes post-campana como features.",
            "",
            "Top features por mean(|SHAP|) en holdout 2024:",
            *top_feature_lines,
            "",
            "Top contribuciones locales por campana de test (primeras 3 por campana):",
            *local_lines,
            "",
            "Archivos generados:",
            "- campaign_success_shap_feature_summary.csv",
            "- campaign_success_shap_values.csv",
            "- campaign_success_shap_local_top_contributions.csv",
            "",
            "Nota:",
            "- SHAP explica el comportamiento del modelo, no prueba causalidad de negocio.",
            "- Solo hay 90 campanas historicas, asi que conviene leer las importancias como diagnostico exploratorio.",
        ]
    ) + "\n"


def main():
    clean_old_outputs(OUTPUT_DIR)
    model, campaign_dataset, train, test, feature_cols, removed_cols = prepare_model_and_data()

    shap_all, bias_all, probabilities_all = compute_native_xgboost_shap(model, campaign_dataset, feature_cols)
    shap_train, bias_train, probabilities_train = compute_native_xgboost_shap(model, train, feature_cols)
    shap_test, bias_test, probabilities_test = compute_native_xgboost_shap(model, test, feature_cols)

    shap_values_all = make_shap_values_table(
        campaign_dataset,
        feature_cols,
        shap_all,
        bias_all,
        probabilities_all,
        split_name="all",
    )
    shap_values_train = make_shap_values_table(
        train,
        feature_cols,
        shap_train,
        bias_train,
        probabilities_train,
        split_name="train",
    )
    shap_values_test = make_shap_values_table(
        test,
        feature_cols,
        shap_test,
        bias_test,
        probabilities_test,
        split_name="test",
    )
    shap_values_table = pd.concat(
        [shap_values_train, shap_values_test],
        ignore_index=True,
    )

    feature_summary = make_feature_summary(
        campaign_dataset,
        train,
        test,
        feature_cols,
        shap_all,
        shap_test,
    )
    local_top = make_local_top_contributions(test, feature_cols, shap_test)
    report = create_shap_report(
        feature_summary,
        shap_values_all,
        local_top,
        train,
        test,
        feature_cols,
        removed_cols,
    )

    feature_summary.to_csv(OUTPUT_DIR / "campaign_success_shap_feature_summary.csv", index=False)
    shap_values_table.to_csv(OUTPUT_DIR / "campaign_success_shap_values.csv", index=False)
    local_top.to_csv(OUTPUT_DIR / "campaign_success_shap_local_top_contributions.csv", index=False)
    (OUTPUT_DIR / "campaign_success_shap_report.txt").write_text(report, encoding="utf-8")

    print(report)
    print(f"Outputs SHAP escritos en: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
