from pathlib import Path

import numpy as np
import pandas as pd


SEED = 42
INPUT_FILE = Path("data_sintetica_clientco/maestro_productos.csv")
OUTPUT_FILE = Path("Campain_test.csv")
TARGET_PRODUCTS = 700


def select_subset(products, target_products=TARGET_PRODUCTS):
    if target_products > len(products):
        raise ValueError(
            f"No se pueden seleccionar {target_products} productos desde un maestro de {len(products)} filas."
        )

    selected = products.sample(n=target_products, random_state=SEED).reset_index(drop=True)
    selected.insert(0, "selection_rank", np.arange(1, len(selected) + 1))
    selected.insert(1, "random_seed", SEED)
    return selected


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"No existe {INPUT_FILE}")

    products = pd.read_csv(INPUT_FILE)
    selected = select_subset(products)
    selected.to_csv(OUTPUT_FILE, index=False)

    print(f"Archivo creado: {OUTPUT_FILE}")
    print(f"Filas: {len(selected):,}")
    print(f"Productos unicos: {selected['product_id'].nunique():,}")
    print("Categorias:")
    print(selected["category"].value_counts().sort_index().to_string())
    print("Segmentos:")
    print(selected["segment"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
