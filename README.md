# Datos sinteticos ClientCo para forecasting de demanda promocional

Este proyecto genera un dataset sintetico para un caso de forecasting de demanda por promocion en ClientCo, una empresa de bienes de consumo que vende por catalogo impreso en 6 mercados regionales.

El generador crea 90 campanas historicas, 18 por ano entre 2020 y 2024. Cada campana contiene 700 productos seleccionados desde un maestro de 1,200 productos, y cada producto se observa en 6 mercados. La granularidad principal es:

```text
producto x campana x mercado x promocion
90 campanas x 700 productos x 6 mercados = 378,000 promociones
```

## Uso

Ejecuta:

```bash
python generate_synthetic_clientco_data.py
```

El script crea o reemplaza la carpeta `data_sintetica_clientco/` con:

- `promociones.csv`: 378,000 filas con demanda, marca, segmento, mercado, tipo de promocion, numero de campana, atributos clave del producto y bandera de promocion exitosa.
- `facturacion.csv`: 378,000 filas con precios, costos, ventas, utilidades e indice de visibilidad.
- `maestro_productos.csv`: 1,200 productos con 50 columnas de atributos de producto.
- `catalogo.csv`: 63,000 filas con pagina, seccion y categoria de impacto.
- `data_dictionary.csv`: diccionario de columnas y disponibilidad.
- `validation_report.txt`: reporte de validacion.

La generacion es reproducible con `numpy.random.default_rng(seed=42)`.

Para entrenar el clasificador de campanas exitosas con XGBoost:

```bash
python train_xgboost_campaign_success.py
```

Requiere `xgboost` instalado en el entorno de Python.

El script crea una tabla a nivel `campaign_id`, usa solo variables disponibles antes de ejecutar la campana y excluye explicitamente `unidades_vendidas`, ventas, utilidades y otros resultados post-campana. Los resultados se guardan en `model_outputs_clientco/`:

- `campaign_success_modeling_table.csv`
- `campaign_success_predictions.csv`
- `campaign_success_feature_importance.csv`
- `campaign_success_xgboost_report.txt`

Antes de entrenar, el script elimina features constantes del set de entrenamiento y limpia sus propios outputs anteriores para evitar archivos obsoletos.

Para generar el analisis SHAP del clasificador:

```bash
python shap_campaign_success_analysis.py
```

Este modulo usa TreeSHAP nativo de XGBoost, por lo que no requiere instalar el paquete `shap`. Los valores se reportan en escala log-odds: valores positivos empujan la prediccion hacia campana exitosa y valores negativos hacia campana no exitosa. Los resultados se guardan en:

- `campaign_success_shap_feature_summary.csv`
- `campaign_success_shap_values.csv`
- `campaign_success_shap_local_top_contributions.csv`
- `campaign_success_shap_report.txt`

Para recomendar una campana a partir de una lista de productos:

```bash
python recommend_campaign_plan.py --product-ids P0001,P0002,P0003 --max-products 700
```

Tambien puedes pasar un archivo:

```bash
python recommend_campaign_plan.py --product-list-file productos.csv --max-products 700
```

Si no pasas productos, el modulo usa automaticamente un pool de productos fuertes del maestro. Evalua 45 escenarios heurísticos de portafolio, descuento y posicion en catalogo, puntua cada escenario con el XGBoost anti-leakage y genera:

- `campaign_recommendation_scenarios.csv`
- `campaign_recommendation_best_plan.csv`
- `campaign_recommendation_best_plan_by_market.csv`
- `campaign_recommendation_feature_contributions.csv`
- `campaign_recommendation_report.txt`

La presentacion breve del proyecto esta en formato Beamer:

```bash
clientco_project_beamer.tex
```

Puedes compilarla con `pdflatex clientco_project_beamer.tex` en un entorno con LaTeX instalado, o subirla directamente a Overleaf.

## Llaves

Las llaves de union son:

- `promo_id`
- `campaign_id`
- `product_id`
- `market_id`

`promo_id` se construye como:

```text
campaign_id + "_" + product_id + "_" + market_id
```

## Diseno anti-leakage

ClientCo debe ordenar inventario a la central internacional alrededor de 130 dias antes del lanzamiento de cada campana. Por eso, el dataset separa claramente:

- `known_pre_campaign`: variables conocidas antes de la campana o calculadas usando solo campanas anteriores.
- `target`: `unidades_vendidas` y `promocion_exitosa_flag`.
- `post_campaign_actual`: metricas financieras observadas despues de la campana, como ventas y utilidad.

El script calcula senales historicas internamente para simular demanda con realismo, pero los CSV finales quedan recortados a las variables permitidas en el esquema solicitado.

`promocion_exitosa_flag` se calcula despues de observar la demanda: primero suma `unidades_vendidas` por `campaign_id`, luego identifica las 27 campanas en el 30% superior de ventas totales, y finalmente marca con `1` todas las promociones pertenecientes a esas campanas. El resto queda en `0`.

## Logica de demanda

La funcion `simulate_demand()` crea un score latente con multiplicadores de:

- popularidad historica del producto
- fortaleza de marca
- mercado y afinidad producto-mercado
- categoria y sensibilidad al catalogo
- estacionalidad e intensidad de campana
- descuento con rendimientos decrecientes
- tipo de promocion
- precio promocional relativo al segmento
- visibilidad esperada en catalogo
- posicion premium
- etapa de ciclo de vida
- indicador de producto hero
- ruido logaritmico, mayor para productos nuevos

Despues calibra la distribucion por ranking del score para conservar senal predictiva y cumplir:

- Bajo: 71% de registros, 0 a 99 unidades.
- Medio: 20% de registros, 100 a 399 unidades.
- Alto: 9% de registros, 400 o mas unidades.

Tambien fuerza pocos outliers reales, asociados a productos con mayor score, alta visibilidad, buen descuento, productos hero, mercados grandes y campanas fuertes. Los outliers superiores a 10,000 unidades quedan dentro del rango esperado de 0.2% a 0.6% del total.

## Catalogo

`catalogo.csv` tiene una fila por producto incluido en una campana. Internamente el indice de visibilidad aumenta por:

- paginas iniciales
- portada o contraportada
- pagina derecha
- posicion superior
- imagen grande o hero
- categoria de impacto alta o premium
- menor densidad visual

La salida final del catalogo conserva solo `campaign_id`, `product_id`, `page_number`, `catalog_section` y `catalog_impact_category`. La mayoria de productos queda en impacto `bajo` o `medio`; pocos tienen impacto `premium`.

## Validacion

Al terminar, `validation_report.txt` guarda:

- conteo de filas por archivo
- numero de productos, campanas y mercados
- distribucion derivada de desempeno Bajo/Medio/Alto a partir de `unidades_vendidas`
- porcentaje por clase
- outliers mayores a 10,000 unidades
- minimo, maximo, media, mediana y percentiles de `unidades_vendidas`
- duplicados de llaves
- valores nulos
- muestra de 10 filas
- confirmaciones de tamano exacto

## Modelado sugerido

El dataset esta pensado para pruebas de:

- LightGBM Tweedie
- LightGBM con `log1p(unidades_vendidas)`
- CatBoost
- clasificacion `Bajo` / `Medio` / `Alto`
- cuantiles P10/P50/P90
- simulacion de escenarios de descuento, precio y posicion en catalogo

Con split temporal, deberia ser plausible obtener una senal predictiva razonable, con `R2` aproximado entre 0.45 y 0.65, `MAE` alrededor de 70 a 140 unidades, y `RMSE` mayor al `MAE` por la presencia de outliers.
