import warnings
warnings.filterwarnings("ignore")

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

sns.set(style="whitegrid")


def find_dataset_file() -> str:
    search_dirs = ["/kaggle/input", "../input", "."]
    data_files = []
    for base in search_dirs:
        if os.path.exists(base):
            for ext in ("*.csv", "*.parquet"):
                data_files.extend(glob.glob(os.path.join(base, "**", ext), recursive=True))

    filtered = [
        f for f in sorted(set(data_files))
        if "column_descriptions" not in os.path.basename(f).lower()
        and "feature_dictionary" not in os.path.basename(f).lower()
    ]
    if not filtered:
        raise FileNotFoundError("Не знайдено CSV/Parquet-файл датасету Vodafone Age.")
    return filtered[0]


def load_data(path: str) -> pd.DataFrame:
    if path.endswith(".parquet"):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)
        if df.shape[1] == 1:
            df = pd.read_csv(path, sep=";")
    df.columns = [str(c).strip() for c in df.columns]
    return df.drop_duplicates().copy()


def detect_target_column(df: pd.DataFrame) -> str:
    candidates = [
        c for c in df.columns
        if any(k in c.lower() for k in ("target", "age_group", "age", "class", "label"))
    ]
    if not candidates:
        raise ValueError("Не вдалося автоматично визначити цільову колонку вікової групи.")
    return candidates[0]


def run_pipeline() -> None:
    data_path = find_dataset_file()
    df = load_data(data_path)
    print(f"Завантажено: {data_path} | Форма: {df.shape}")

    na_pct = (df.isna().mean() * 100).sort_values(ascending=False)
    id_cols = [c for c in ("user_hash", "id", "ID") if c in df.columns]
    high_na_cols = na_pct[na_pct > 80].index.tolist()
    df_clean = df.drop(columns=list(set(id_cols + high_na_cols)), errors="ignore").copy()

    target_col = detect_target_column(df_clean)
    df_clean = df_clean.dropna(subset=[target_col]).copy()
    print(f"Цільова колонка: {target_col} | Унікальних класів: {df_clean[target_col].nunique()}")

    le = LabelEncoder()
    y = le.fit_transform(df_clean[target_col].astype(str))
    X = df_clean.drop(columns=[target_col]).copy()

    if "SCORING" in X.columns:
        score_map = {"very_low": 0, "low": 1, "medium": 2, "high_medium": 3, "high": 4}
        X["SCORING"] = X["SCORING"].astype(str).str.lower().map(score_map)

    if {"DATA_VOLUME_WEEKDAYS", "DATA_VOLUME_WEEKENDS"}.issubset(X.columns):
        wkd = pd.to_numeric(X["DATA_VOLUME_WEEKDAYS"], errors="coerce").fillna(0)
        wke = pd.to_numeric(X["DATA_VOLUME_WEEKENDS"], errors="coerce").fillna(0)
        X["data_total"] = wkd + wke
        X["data_weekend_share"] = wke / (X["data_total"] + 1e-6)

    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]

    for col in cat_cols:
        top_vals = X[col].astype(str).value_counts().head(20).index
        X[col] = np.where(X[col].astype(str).isin(top_vals), X[col].astype(str), "other")

    for col in num_cols:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    class_counts = pd.Series(y).value_counts()
    stratify_y = y if (class_counts >= 2).all() else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify_y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), num_cols),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), cat_cols),
        ]
    )

    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    print(f"Після препроцесингу: train={X_train_proc.shape}, test={X_test_proc.shape}")

    pca_full = PCA(random_state=42)
    X_train_pca = pca_full.fit_transform(X_train_proc)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    n_80 = int(np.argmax(cum_var >= 0.80) + 1)
    print(f"PCA: PC1+PC2={cum_var[1]*100:.2f}% | >=80% дисперсії: {n_80} компонент")

    n_clusters = min(len(le.classes_), max(2, len(X_train_proc) // 50))
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    _ = km.fit_predict(X_train_pca[:, :min(10, n_80)])

    rng = np.random.RandomState(42)
    n_vis = min(2000, len(X_train_proc))
    vis_idx = rng.choice(len(X_train_proc), size=n_vis, replace=False)
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, init="pca", learning_rate="auto")
    X_vis_tsne = tsne.fit_transform(X_train_proc[vis_idx])

    plt.figure(figsize=(8, 5))
    sc = plt.scatter(X_vis_tsne[:, 0], X_vis_tsne[:, 1], c=y_train[vis_idx], cmap="tab10", s=10, alpha=0.7)
    plt.colorbar(sc, label="Клас")
    plt.title("t-SNE візуалізація абонентів Vodafone")
    plt.tight_layout()
    plt.show()

    min_class_count = int(pd.Series(y_train).value_counts().min())
    n_splits = max(2, min(3, min_class_count))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    results = []
    preds = {}

    models = {
        "LogisticRegression": RandomizedSearchCV(
            LogisticRegression(max_iter=1000, random_state=42),
            param_distributions={"C": [0.01, 0.1, 1.0, 5.0]},
            n_iter=4, scoring="f1_macro", cv=cv, random_state=42, n_jobs=-1,
        ),
        "RandomForestClassifier": RandomizedSearchCV(
            RandomForestClassifier(random_state=42, n_jobs=-1),
            param_distributions={
                "n_estimators": [100, 200],
                "max_depth": [10, 18, None],
                "min_samples_split": [2, 10],
            },
            n_iter=4, scoring="f1_macro", cv=cv, random_state=42, n_jobs=-1,
        ),
        "GradientBoostingClassifier": RandomizedSearchCV(
            GradientBoostingClassifier(random_state=42),
            param_distributions={
                "n_estimators": [80, 150],
                "max_depth": [3, 5],
                "learning_rate": [0.05, 0.1],
            },
            n_iter=4, scoring="f1_macro", cv=cv, random_state=42,
        ),
    }

    for name, search in models.items():
        search.fit(X_train_proc, y_train)
        pred = search.best_estimator_.predict(X_test_proc)
        preds[name] = pred

        present_labels = np.unique(np.concatenate([y_test, pred]))
        target_names = le.classes_[present_labels].astype(str)

        results.append({
            "Модель": name,
            "Accuracy": accuracy_score(y_test, pred),
            "F1_macro": f1_score(y_test, pred, average="macro", zero_division=0),
            "F1_weighted": f1_score(y_test, pred, average="weighted", zero_division=0),
        })
        print(f"\n=== {name} ===")
        print(
            classification_report(
                y_test,
                pred,
                labels=present_labels,
                target_names=target_names,
                zero_division=0,
            )
        )

    summary_df = pd.DataFrame(results).sort_values("F1_macro", ascending=False).reset_index(drop=True)
    print("\n=== Зведена таблиця метрик ===")
    print(summary_df.round(4).to_string(index=False))

    best_row = summary_df.iloc[0]
    best_name = best_row["Модель"]
    best_pred = preds[best_name]

    cm_labels = np.unique(np.concatenate([y_test, best_pred]))
    cm_names = le.classes_[cm_labels].astype(str)
    cm_norm = confusion_matrix(y_test, best_pred, labels=cm_labels, normalize="true")

    step = max(1, len(cm_names) // 15)
    tick_pos = np.arange(0, len(cm_names), step)
    tick_lbl = cm_names[tick_pos]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [1.35, 1]})

    # Левая панель: матрица ошибок, синхронизированная с лучшей моделью из summary_df
    im = axes[0].imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
    fig.colorbar(im, ax=axes[0], label="Recall (доля в классе)")
    axes[0].set_xticks(tick_pos)
    axes[0].set_xticklabels(tick_lbl, rotation=45, ha="right")
    axes[0].set_yticks(tick_pos)
    axes[0].set_yticklabels(tick_lbl)
    axes[0].set_title(
        f"Матриця помилок — {best_name} "
        f"(F1_macro={best_row['F1_macro']:.4f}, Acc={best_row['Accuracy']:.4f})"
    )
    axes[0].set_xlabel("Передбачений клас")
    axes[0].set_ylabel("Справжній клас")

    # Правая панель: метрики всех моделей в том же порядке, что и в summary_df
    plot_df = summary_df.set_index("Модель")[["Accuracy", "F1_macro", "F1_weighted"]].iloc[::-1]
    plot_df.plot(kind="barh", ax=axes[1])
    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_title("Порівняння моделей (синхронізовано з таблицею)")
    axes[1].set_xlabel("Значення метрики")
    axes[1].grid(axis="x", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_pipeline()
