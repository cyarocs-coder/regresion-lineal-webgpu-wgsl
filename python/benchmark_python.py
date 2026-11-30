import os
import json
import time
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import StandardScaler

# Crear carpeta web/data para compartir los datasets reales con el navegador
os.makedirs("../web/data", exist_ok=True)

def generate_synthetic(N: int, D: int):
    cols = D + 1
    rng = np.random.default_rng(42)
    true_theta = np.array([((j % 5) - 2) * 0.5 + 0.25 for j in range(cols)], dtype=np.float32)
    X = np.ones((N, cols), dtype=np.float32)
    X[:, 1:] = rng.uniform(-1.0, 1.0, size=(N, D)).astype(np.float32)
    noise = rng.uniform(-0.05, 0.05, size=N).astype(np.float32)
    y = (X @ true_theta + noise).astype(np.float32)
    return X, y

def prepare_real_datasets():
    datasets_info = {}

    # 1. Bike Sharing Demand (ID OpenML 44142) -> N=17,379, D=12
    print("Descargando Bike Sharing Demand (OpenML)...")
    bike = fetch_openml(data_id=44142, as_frame=True, parser="auto")
    df_bike = bike.frame.select_dtypes(include=[np.number]).dropna()
    target_col_bike = "count" if "count" in df_bike.columns else df_bike.columns[-1]
    y_bike = df_bike[target_col_bike].to_numpy(dtype=np.float32)
    X_bike_raw = df_bike.drop(columns=[target_col_bike]).to_numpy(dtype=np.float32)

    scaler_x_b = StandardScaler()
    scaler_y_b = StandardScaler()
    X_bike_norm = scaler_x_b.fit_transform(X_bike_raw).astype(np.float32)
    y_bike_norm = scaler_y_b.fit_transform(y_bike.reshape(-1, 1)).ravel().astype(np.float32)
    X_bike = np.column_stack([np.ones(len(X_bike_norm), dtype=np.float32), X_bike_norm])

    X_bike.tofile("../web/data/bike_X.bin")
    y_bike_norm.tofile("../web/data/bike_y.bin")
    datasets_info["bike"] = {"name": "Bike Sharing Demand", "N": int(X_bike.shape[0]), "D": int(X_bike.shape[1] - 1)}

    # 2. Online News Popularity (ID OpenML 4545) -> N=39,644, D=58
    print("Descargando Online News Popularity (OpenML)...")
    news = fetch_openml(name="OnlineNewsPopularity", version=1, as_frame=True, parser="auto")
    df_news = news.frame.select_dtypes(include=[np.number]).dropna()
    target_col_news = "shares" if "shares" in df_news.columns else df_news.columns[-1]
    # Escala log1p en shares para estabilizar cola pesada en regresión lineal
    y_news = np.log1p(df_news[target_col_news].to_numpy(dtype=np.float32))
    X_news_raw = df_news.drop(columns=[target_col_news]).to_numpy(dtype=np.float32)

    scaler_x_n = StandardScaler()
    scaler_y_n = StandardScaler()
    X_news_norm = scaler_x_n.fit_transform(X_news_raw).astype(np.float32)
    y_news_norm = scaler_y_n.fit_transform(y_news.reshape(-1, 1)).ravel().astype(np.float32)
    X_news = np.column_stack([np.ones(len(X_news_norm), dtype=np.float32), X_news_norm])

    X_news.tofile("../web/data/news_X.bin")
    y_news_norm.tofile("../web/data/news_y.bin")
    datasets_info["news"] = {"name": "Online News Popularity", "N": int(X_news.shape[0]), "D": int(X_news.shape[1] - 1)}

    with open("../web/data/metadata.json", "w", encoding="utf-8") as f:
        json.dump(datasets_info, f, indent=2)

    return (X_bike, y_bike_norm, datasets_info["bike"]), (X_news, y_news_norm, datasets_info["news"])

def train_cpu_vectorized(X: np.ndarray, y: np.ndarray, epochs: int = 100, alpha: float = 0.1):
    m, cols = X.shape
    theta = np.zeros(cols, dtype=np.float32)

    t0 = time.perf_counter()
    for _ in range(epochs):
        preds = X @ theta
        err = preds - y
        grad = (X.T @ err) / np.float32(m)
        theta -= np.float32(alpha) * grad
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    final_preds = X @ theta
    mse = float(np.mean((y - final_preds) ** 2))
    ss_res = float(np.sum((y - final_preds) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot)
    return elapsed_ms, elapsed_ms / epochs, mse, r2

if __name__ == "__main__":
    results = []

    # Escalas sintéticas exigidas (10^3 a 10^6 y D de 2 a 100)
    configs = [
        (1_000, 10),
        (10_000, 10),
        (100_000, 10),
        (100_000, 50),
        (100_000, 100),
        (1_000_000, 50),
    ]

    print("\n--- Ejecutando Benchmark Sintético en CPU (Python / NumPy fp32) ---")
    for N, D in configs:
        X, y = generate_synthetic(N, D)
        total_ms, per_ep, mse, r2 = train_cpu_vectorized(X, y, epochs=100, alpha=0.1)
        print(f"Sintético N={N:>7,}, D={D:>3} -> {total_ms:8.2f} ms ({per_ep:.4f} ms/ép) | MSE={mse:.6f} | R2={r2:.5f}")
        results.append({
            "Dataset": f"Sintético ({N}x{D})", "N": N, "D": D,
            "CPU_Total_ms": round(total_ms, 2), "CPU_ms_epoca": round(per_ep, 4),
            "MSE": round(mse, 6), "R2": round(r2, 5)
        })

    print("\n--- Preparando y Evaluando Datasets Reales ---")
    (Xb, yb, infob), (Xn, yn, infon) = prepare_real_datasets()

    for X_real, y_real, info in [(Xb, yb, infob), (Xn, yn, infon)]:
        total_ms, per_ep, mse, r2 = train_cpu_vectorized(X_real, y_real, epochs=100, alpha=0.1)
        print(f"{info['name']} (N={info['N']:,}, D={info['D']}) -> {total_ms:8.2f} ms ({per_ep:.4f} ms/ép) | MSE={mse:.6f} | R2={r2:.5f}")
        results.append({
            "Dataset": info["name"], "N": info["N"], "D": info["D"],
            "CPU_Total_ms": round(total_ms, 2), "CPU_ms_epoca": round(per_ep, 4),
            "MSE": round(mse, 6), "R2": round(r2, 5)
        })

    df_res = pd.DataFrame(results)
    df_res.to_csv("resultados_cpu.csv", index=False)
    print("\n¡Listo! Guardado en python/resultados_cpu.csv y archivos binarios creados en web/data/")