import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from imblearn.over_sampling import SMOTE

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
    cross_val_predict
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parent

INPUT_PATH = ROOT / "outputs" / "subscriber_features.csv"
OUTPUT_DIR = ROOT / "outputs"

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. FEATURE DEFINITIONS
# ============================================================

NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb"
]

CATEGORICAL_FEATURES = [
    "line",
    "contract"
]

CLEAN_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

LEAKAGE_FEATURES = [
    "retention_offer_declined",
    "cancellation_reason"
]


# ============================================================
# 3. GENERAL HELPERS
# ============================================================

def save_csv(data, filename):
    path = OUTPUT_DIR / filename
    data.to_csv(path, index=False)
    print(f"Saved: {path.name}")


def save_json(data, filename):
    path = OUTPUT_DIR / filename

    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)

    print(f"Saved: {path.name}")


def convert_target(series):
    """
    Convert churned target to integer values 0 and 1.
    """

    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)

    numeric = pd.to_numeric(series, errors="coerce")

    if numeric.notna().all():
        values = set(numeric.unique())

        if values.issubset({0, 1}):
            return numeric.astype(int)

    mapping = {
        "true": 1,
        "false": 0,
        "yes": 1,
        "no": 0,
        "1": 1,
        "0": 0
    }

    converted = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map(mapping)
    )

    if converted.isna().any():
        raise ValueError("Unexpected values in churned target column.")

    return converted.astype(int)


def make_pipeline_model(model):
    """
    Imputation and scaling are fitted only on training folds.
    """

    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        model
    )


def get_model(model):
    """
    Return a fresh pipeline for each model.
    """

    return make_pipeline_model(model)


def nonempty_indicator(series):
    """
    Convert a column into a 0/1 indicator.

    Boolean and numeric columns retain their meaning.
    Text columns are represented by whether they are nonempty.
    """

    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)

    numeric = pd.to_numeric(series, errors="coerce")

    if numeric.notna().all():
        return numeric.astype(float)

    text = series.fillna("").astype(str).str.strip()

    return text.ne("").astype(int)


def calculate_metrics(y_true, probabilities, predictions):
    return {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_true, probabilities)
    }


# ============================================================
# 4. LOAD AND PREPARE DATA
# ============================================================

def load_data():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Required input file not found: {INPUT_PATH}"
        )

    df = pd.read_csv(
        INPUT_PATH,
        dtype={"subscriber_id": str},
        keep_default_na=False
    )

    required_columns = (
        ["subscriber_id", "churned"]
        + CLEAN_FEATURES
        + LEAKAGE_FEATURES
    )

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # Preserve the original subscriber row order.
    df = df.copy()

    # Convert target.
    y = convert_target(df["churned"])

    # Convert numeric features.
    for column in NUMERIC_FEATURES:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Empty count values mean zero tickets.
    df["tickets_90d"] = df["tickets_90d"].fillna(0)
    df["high_priority_tickets"] = (
        df["high_priority_tickets"].fillna(0)
    )

    # Encoding happens before the train/test split,
    # exactly as specified in the assignment.
    X = pd.get_dummies(
        df[CLEAN_FEATURES],
        columns=["line", "contract"],
        drop_first=True
    ).astype(float)

    if X.shape[1] != 12:
        raise ValueError(
            f"Expected 12 encoded features, found {X.shape[1]}: "
            f"{X.columns.tolist()}"
        )

    print("Data loaded successfully.")
    print(f"Subscriber rows: {len(df)}")
    print(f"Encoded features: {X.shape[1]}")
    print(f"Churners: {int(y.sum())}")
    print(f"Non-churners: {int((y == 0).sum())}")

    return df, X, y


# ============================================================
# 5. TRAIN / TEST SPLIT AND BASELINE
# ============================================================


def split_and_baseline(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # Baseline: predict every subscriber as non-churn.
    lazy_predictions = np.zeros(len(y_test), dtype=int)

    lazy_accuracy = accuracy_score(
        y_test,
        lazy_predictions
    )

    lazy_recall = recall_score(
        y_test,
        lazy_predictions,
        zero_division=0
    )

    # Impute missing values using training data only.
    imputer = SimpleImputer(
        strategy="median",
        keep_empty_features=True
    )

    X_train_imputed = imputer.fit_transform(X_train)

    # Apply SMOTE only to the imputed training data.
    smote = SMOTE(random_state=RANDOM_STATE)

    X_smote, y_smote = smote.fit_resample(
        X_train_imputed,
        y_train
    )

    result = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": float(lazy_accuracy),
        "lazy_recall": float(lazy_recall),
        "smote_train_rows": int(len(X_smote)),
        "smote_train_churners": int(y_smote.sum())
    }

    save_json(result, "split_and_baseline.json")

    print("\nTrain/test split and baseline completed.")

    return X_train, X_test, y_train, y_test


# ============================================================
# 6. LEAKAGE SCAN
# ============================================================

def leakage_scan(df, X, y, X_train, X_test, y_train, y_test):

    scan_data = df[NUMERIC_FEATURES].copy()

    # Fill missing average resolution hours with its median
    # before the single-feature leakage scan.
    scan_data["avg_resolution_hours"] = (
        scan_data["avg_resolution_hours"].fillna(
            scan_data["avg_resolution_hours"].median()
        )
    )

    scan_data["retention_offer_declined"] = (
        nonempty_indicator(df["retention_offer_declined"])
    )

    scan_data["cancellation_reason"] = (
        nonempty_indicator(df["cancellation_reason"])
    )

    rows = []

    for feature in NUMERIC_FEATURES + LEAKAGE_FEATURES:

        values = scan_data[feature]

        auc = roc_auc_score(y, values)

        direction_free_auc = max(auc, 1 - auc)

        rows.append({
            "feature": feature,
            "single_feature_auc": direction_free_auc,
            "flagged": bool(direction_free_auc >= 0.90)
        })

    save_csv(
        pd.DataFrame(rows),
        "leakage_scan.csv"
    )

    # Train logistic regression with clean features.
    clean_model = get_model(
        LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        )
    )

    clean_model.fit(X_train, y_train)

    clean_probabilities = clean_model.predict_proba(X_test)[:, 1]

    clean_auc = roc_auc_score(
        y_test,
        clean_probabilities
    )

    clean_coefficients = np.abs(
        clean_model.named_steps["logisticregression"].coef_[0]
    )

    clean_largest = float(clean_coefficients.max())

    clean_other = np.delete(
        clean_coefficients,
        np.argmax(clean_coefficients)
    )

    clean_median_other = float(np.median(clean_other))

    # Add the two leakage indicators to clean features.
    leak_X = X.copy()

    leak_X["retention_offer_declined"] = (
        scan_data["retention_offer_declined"].values
    )

    leak_X["cancellation_reason"] = (
        scan_data["cancellation_reason"].values
    )

    leak_X_train = leak_X.loc[X_train.index]
    leak_X_test = leak_X.loc[X_test.index]

    leak_model = get_model(
        LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        )
    )

    leak_model.fit(leak_X_train, y_train)

    leak_probabilities = leak_model.predict_proba(
        leak_X_test
    )[:, 1]

    leak_auc = roc_auc_score(
        y_test,
        leak_probabilities
    )

    leak_coefficients = np.abs(
        leak_model.named_steps["logisticregression"].coef_[0]
    )

    leak_largest = float(leak_coefficients.max())

    leak_other = np.delete(
        leak_coefficients,
        np.argmax(leak_coefficients)
    )

    leak_median_other = float(np.median(leak_other))

    comparison = pd.DataFrame([
        {
            "variant": "clean",
            "test_auc": clean_auc,
            "largest_abs_coefficient": clean_largest,
            "median_abs_other_coefficients": clean_median_other
        },
        {
            "variant": "with_leaks",
            "test_auc": leak_auc,
            "largest_abs_coefficient": leak_largest,
            "median_abs_other_coefficients": leak_median_other
        }
    ])

    save_csv(
        comparison,
        "leakage_model_comparison.csv"
    )

    print("\nLeakage scan completed.")

    return clean_model


# ============================================================
# 7. COMPARE 16 MODEL FAMILIES
# ============================================================

def model_comparison(X_train, y_train):

    models = {
        "lr": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        ),

        "knn_k3": KNeighborsClassifier(n_neighbors=3),
        "knn_k5": KNeighborsClassifier(n_neighbors=5),
        "knn_k7": KNeighborsClassifier(n_neighbors=7),
        "knn_k9": KNeighborsClassifier(n_neighbors=9),
        "knn_k11": KNeighborsClassifier(n_neighbors=11),

        "knn_k7_manhattan": KNeighborsClassifier(
            n_neighbors=7,
            p=1
        ),

        "dt_entropy": DecisionTreeClassifier(
            criterion="entropy",
            random_state=RANDOM_STATE
        ),

        "dt_gini": DecisionTreeClassifier(
            criterion="gini",
            random_state=RANDOM_STATE
        ),

        "dt_entropy_d4": DecisionTreeClassifier(
            criterion="entropy",
            max_depth=4,
            random_state=RANDOM_STATE
        ),

        "rf_10": RandomForestClassifier(
            n_estimators=10,
            random_state=RANDOM_STATE
        ),

        "rf_20": RandomForestClassifier(
            n_estimators=20,
            random_state=RANDOM_STATE
        ),

        "rf_50": RandomForestClassifier(
            n_estimators=50,
            random_state=RANDOM_STATE
        ),

        "rf_100": RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE
        ),

        "gb_lr0.1": GradientBoostingClassifier(
            learning_rate=0.1,
            max_depth=3,
            n_estimators=100,
            random_state=RANDOM_STATE
        ),

        "gb_lr0.5": GradientBoostingClassifier(
            learning_rate=0.5,
            max_depth=3,
            n_estimators=100,
            random_state=RANDOM_STATE
        )
    }

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    scoring = {
        "f1": "f1",
        "auc": "roc_auc",
        "accuracy": "accuracy"
    }

    results = []

    print("\nStarting 16-model cross-validation...")

    for name, model in models.items():

        print(f"Evaluating {name}...")

        pipeline = get_model(clone(model))

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
            n_jobs=1
        )

        auc_mean = float(np.mean(scores["test_auc"]))

        auc_std = float(
            np.std(scores["test_auc"], ddof=1)
        )

        results.append({
            "model": name,
            "cv_f1_mean": float(np.mean(scores["test_f1"])),
            "cv_f1_std": float(
                np.std(scores["test_f1"], ddof=1)
            ),
            "cv_auc_mean": auc_mean,
            "cv_auc_std": auc_std,
            "cv_auc_low": auc_mean - 2 * auc_std,
            "cv_auc_high": auc_mean + 2 * auc_std,
            "cv_accuracy_mean": float(
                np.mean(scores["test_accuracy"])
            ),
            "train_accuracy_mean": float(
                np.mean(scores["train_accuracy"])
            ),
            "fit_seconds_mean": float(
                np.mean(scores["fit_time"])
            )
        })

    results_df = pd.DataFrame(results)

    save_csv(
        results_df,
        "model_comparison.csv"
    )

    print("\nModel comparison completed.")

    return results_df


# ============================================================
# 8. CLASS IMBALANCE COMPARISON
# ============================================================

def imbalance_comparison(
    X_train,
    X_test,
    y_train,
    y_test
):

    strategies = []

    # Fit preprocessing using training rows only.
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train_imputed = imputer.fit_transform(X_train)
    X_test_imputed = imputer.transform(X_test)

    X_train_scaled = scaler.fit_transform(X_train_imputed)
    X_test_scaled = scaler.transform(X_test_imputed)

    # Strategy A: No imbalance correction.
    none_model = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE
    )

    none_model.fit(X_train_scaled, y_train)

    none_prob = none_model.predict_proba(X_test_scaled)[:, 1]
    none_pred = (none_prob >= 0.5).astype(int)

    strategies.append({
        "strategy": "none",
        **calculate_metrics(y_test, none_prob, none_pred)
    })

    # Strategy B: Class-weight balancing.
    balanced_model = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
        class_weight="balanced"
    )

    balanced_model.fit(X_train_scaled, y_train)

    balanced_prob = balanced_model.predict_proba(
        X_test_scaled
    )[:, 1]

    balanced_pred = (balanced_prob >= 0.5).astype(int)

    strategies.append({
        "strategy": "class_weight_balanced",
        **calculate_metrics(
            y_test,
            balanced_prob,
            balanced_pred
        )
    })

    # Strategy C: SMOTE on scaled training rows only.
    smote = SMOTE(random_state=RANDOM_STATE)

    X_smote, y_smote = smote.fit_resample(
        X_train_scaled,
        y_train
    )

    smote_model = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE
    )

    smote_model.fit(X_smote, y_smote)

    smote_prob = smote_model.predict_proba(
        X_test_scaled
    )[:, 1]

    smote_pred = (smote_prob >= 0.5).astype(int)

    strategies.append({
        "strategy": "smote",
        **calculate_metrics(
            y_test,
            smote_prob,
            smote_pred
        )
    })

    results = pd.DataFrame(strategies)

    save_csv(
        results,
        "imbalance_comparison.csv"
    )

    print("\nClass imbalance comparison completed.")


# ============================================================
# 9. OUTREACH THRESHOLD AND FINANCIAL VALUE
# ============================================================

def threshold_analysis(
    y_test,
    probabilities
):

    thresholds = np.round(
        np.arange(0.10, 0.701, 0.05),
        2
    )

    CONTACT_COST = 500
    RETENTION_SUCCESS = 0.35
    RETAINED_VALUE = 4800

    rows = []

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tp = int(
            ((predictions == 1) & (y_test == 1)).sum()
        )

        fp = int(
            ((predictions == 1) & (y_test == 0)).sum()
        )

        fn = int(
            ((predictions == 0) & (y_test == 1)).sum()
        )

        precision = precision_score(
            y_test,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            zero_division=0
        )

        net_value = (
            tp * RETENTION_SUCCESS * RETAINED_VALUE
            - (tp + fp) * CONTACT_COST
        )

        rows.append({
            "threshold": float(threshold),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "net_value_inr": net_value
        })

    table = pd.DataFrame(rows)

    save_csv(
        table,
        "threshold_table.csv"
    )

    # Maximum net value. If tied, choose lower threshold.
    net_best = table.sort_values(
        ["net_value_inr", "threshold"],
        ascending=[False, True]
    ).iloc[0]

    # Maximum F1. If tied, choose lower threshold.
    f1_best = table.sort_values(
        ["f1", "threshold"],
        ascending=[False, True]
    ).iloc[0]

    chosen = {
        "threshold": float(net_best["threshold"]),
        "net_value_inr": float(net_best["net_value_inr"]),
        "f1_optimal_threshold": float(
            f1_best["threshold"]
        ),
        "net_value_at_f1_optimal_inr": float(
            f1_best["net_value_inr"]
        )
    }

    save_json(
        chosen,
        "chosen_threshold.json"
    )

    # Recalculate economics if contact cost doubles.
    doubled_cost = 1000

    table["net_value_doubled_cost"] = (
        table["tp"] * RETENTION_SUCCESS * RETAINED_VALUE
        - (table["tp"] + table["fp"]) * doubled_cost
    )

    doubled_best = table.sort_values(
        ["net_value_doubled_cost", "threshold"],
        ascending=[False, True]
    ).iloc[0]

    print("\nThreshold analysis completed.")
    print(f"Best financial threshold: {chosen['threshold']:.2f}")
    print(f"Best net value: INR {chosen['net_value_inr']:.2f}")
    print(
        "F1-optimal threshold: "
        f"{chosen['f1_optimal_threshold']:.2f}"
    )
    print(
        "Net value at F1-optimal threshold: "
        f"INR {chosen['net_value_at_f1_optimal_inr']:.2f}"
    )
    print(
        "Best threshold when contact cost doubles: "
        f"{doubled_best['threshold']:.2f}"
    )
    print(
        "Net value with doubled contact cost: "
        f"INR {doubled_best['net_value_doubled_cost']:.2f}"
    )

    return chosen


# ============================================================
# 10. LOGISTIC REGRESSION COEFFICIENTS
# ============================================================

def save_coefficients(X_train, y_train):

    model = get_model(
        LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        )
    )

    model.fit(X_train, y_train)

    logistic_model = model.named_steps[
        "logisticregression"
    ]

    coefficients = pd.DataFrame({
        "feature": X_train.columns,
        "coefficient": logistic_model.coef_[0]
    })

    save_csv(
        coefficients,
        "lr_coefficients.csv"
    )

    return model


# ============================================================
# 11. OUT-OF-FOLD CHURN SCORES
# ============================================================

def generate_churn_scores(X, y, subscriber_ids, threshold):

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    pipeline = get_model(
        LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        )
    )

    # Each subscriber is scored by a model that did not
    # train on that subscriber.
    probabilities = cross_val_predict(
        pipeline,
        X,
        y,
        cv=cv,
        method="predict_proba",
        n_jobs=1
    )[:, 1]

    # Risk bands use the unrounded probabilities.
    risk_bands = np.where(
        probabilities >= threshold,
        "High",
        np.where(
            probabilities >= threshold / 2,
            "Medium",
            "Low"
        )
    )

    scores = pd.DataFrame({
        "subscriber_id": subscriber_ids,
        "churn_probability": np.round(probabilities, 4),
        "risk_band": risk_bands
    })

    save_csv(
        scores,
        "churn_scores.csv"
    )

    summary = {
        "oof_roc_auc": float(
            roc_auc_score(y, probabilities)
        ),
        "threshold": float(threshold),
        "rows_per_band": {},
        "churn_rate_per_band": {}
    }

    for band in ["High", "Medium", "Low"]:

        mask = risk_bands == band

        summary["rows_per_band"][band] = int(mask.sum())

        if mask.sum() > 0:
            summary["churn_rate_per_band"][band] = float(
                y.iloc[np.where(mask)[0]].mean()
            )
        else:
            summary["churn_rate_per_band"][band] = 0.0

    save_json(
        summary,
        "churn_scores_summary.json"
    )

    print("\nOut-of-fold churn scoring completed.")


# ============================================================
# 12. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 60)
    print("PART D - AIRTel CHURN MODEL")
    print("=" * 60)

    start_time = time.time()

    df, X, y = load_data()

    # D1: Split and baseline.
    X_train, X_test, y_train, y_test = split_and_baseline(
        X, y
    )

    # D2: Leakage investigation.
    leakage_scan(
        df,
        X,
        y,
        X_train,
        X_test,
        y_train,
        y_test
    )

    # D3: Compare 16 models.
    model_comparison(
        X_train,
        y_train
    )

    # D4: Class imbalance strategies.
    imbalance_comparison(
        X_train,
        X_test,
        y_train,
        y_test
    )

    # D5: Financial threshold selection.
    plain_lr = get_model(
        LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        )
    )

    plain_lr.fit(X_train, y_train)

    test_probabilities = plain_lr.predict_proba(
        X_test
    )[:, 1]

    chosen = threshold_analysis(
        y_test,
        test_probabilities
    )

    # D6: Coefficients.
    save_coefficients(
        X_train,
        y_train
    )

    # D7: Out-of-fold subscriber churn scores.
    generate_churn_scores(
        X,
        y,
        df["subscriber_id"],
        chosen["threshold"]
    )

    elapsed = time.time() - start_time

    print("\n" + "=" * 60)
    print("PART D OUTPUTS GENERATED SUCCESSFULLY")
    print(f"Execution time: {elapsed:.2f} seconds")
    print("=" * 60)


if __name__ == "__main__":
    main()
