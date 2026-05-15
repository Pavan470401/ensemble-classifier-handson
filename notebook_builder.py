from pathlib import Path

import nbformat as nbf


def add_section(notebook_object, markdown_text, code_text):
    notebook_object.cells.append(nbf.v4.new_markdown_cell(markdown_text))
    notebook_object.cells.append(nbf.v4.new_code_cell(code_text))


def build_notebook():
    base_path = Path(__file__).resolve().parent
    notebook_path = base_path / "06_ensemble_classifier.ipynb"

    notebook_object = nbf.v4.new_notebook()
    notebook_object["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.x",
        },
    }

    sections = [
        (
            "# CELL 1\nCRISP-ML Business Understanding, Imports & MySQL Setup",
            """# CRISP-ML(Q) Business Problem:
# Build a movie classification system to predict whether a movie is likely to win an Oscar.
#
# CRISP-ML(Q) Objective:
# Create an end-to-end ensemble learning workflow with reproducible data loading, preprocessing, model training,
# evaluation, persistence, and explainability.
#
# CRISP-ML(Q) Constraint:
# The solution should be notebook-friendly, use the provided CSV dataset, and support optional MySQL persistence.
#
# CRISP-ML(Q) ML Success Criteria:
# Achieve strong validation and test classification performance, especially on F1 score for the target class.
#
# CRISP-ML(Q) Business Success Criteria:
# Deliver a reliable workflow that helps assess Oscar win likelihood from historical movie characteristics.

from pathlib import Path
from urllib.parse import quote_plus
import os
import warnings

import catboost
import dtale
import joblib
import lightgbm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymysql
import seaborn as sns
import sqlalchemy
import xgboost
from catboost import CatBoostClassifier
from feature_engine.outliers import Winsorizer
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from sqlalchemy import create_engine, text
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 200)
pd.set_option("display.width", 200)

PROJECT_NAME = "Ensemble Movie Classification"
AUTHOR = "Pavan"
VERSION = "1.0.0"
DATE = "2026-05-15"
DATASET_PATH = "data/raw/movies_classification.csv"
TARGET_COLUMN = "Oscar"
DB_NAME = "movies_classification_db"
MYSQL_HOST = "localhost"
MYSQL_PORT = 3306
MYSQL_USER = "root"
MYSQL_PASSWORD = "root"

PROJECT_ROOT = Path.cwd()
OUTPUT_PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"
OUTPUT_REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
MODEL_PREPROCESSOR_DIR = PROJECT_ROOT / "models" / "preprocessor"
MODEL_SELECTOR_DIR = PROJECT_ROOT / "models" / "feature_selector"
MODEL_FINAL_DIR = PROJECT_ROOT / "models" / "final"

for required_directory in [
    OUTPUT_PLOTS_DIR,
    OUTPUT_REPORTS_DIR,
    MODEL_PREPROCESSOR_DIR,
    MODEL_SELECTOR_DIR,
    MODEL_FINAL_DIR,
]:
    required_directory.mkdir(parents=True, exist_ok=True)


def create_mysql_database(db_name, host, port, user, password):
    connection = pymysql.connect(
        host=host,
        port=port,
        user=user,
        password=password,
        autocommit=True,
    )
    try:
        with connection.cursor() as cursor:
            cursor.execute(f"CREATE DATABASE IF NOT EXISTS `{db_name}`")
    finally:
        connection.close()


def build_sqlalchemy_engine(db_name, host, port, user, password):
    encoded_password = quote_plus(password)
    connection_url = f"mysql+pymysql://{user}:{encoded_password}@{host}:{port}/{db_name}"
    return create_engine(connection_url)


engine = None
connection_success = False
connection_message = "Not connected"

try:
    create_mysql_database(DB_NAME, MYSQL_HOST, MYSQL_PORT, MYSQL_USER, MYSQL_PASSWORD)
    engine = build_sqlalchemy_engine(DB_NAME, MYSQL_HOST, MYSQL_PORT, MYSQL_USER, MYSQL_PASSWORD)
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))
    connection_success = True
    connection_message = f"Connected successfully to MySQL database '{DB_NAME}'"
except Exception as error:
    engine = None
    connection_success = False
    connection_message = f"MySQL connection skipped/failed: {error}"
    print("MySQL error:", repr(error))

df = pd.read_csv(DATASET_PATH)

print("Project Metadata")
print(f"PROJECT_NAME   : {PROJECT_NAME}")
print(f"AUTHOR         : {AUTHOR}")
print(f"VERSION        : {VERSION}")
print(f"DATE           : {DATE}")
print(f"DATASET_PATH   : {DATASET_PATH}")
print(f"TARGET_COLUMN  : {TARGET_COLUMN}")
print(f"DB_NAME        : {DB_NAME}")
print(f"MYSQL_HOST     : {MYSQL_HOST}")
print(f"MYSQL_PORT     : {MYSQL_PORT}")
print(f"MYSQL_USER     : {MYSQL_USER}")
print(f"MYSQL_PASSWORD : {MYSQL_PASSWORD}")
print()
print("MySQL Status")
print(f"Connection Success: {connection_success}")
print(connection_message)
print()
print("Dataset Info")
print("Shape:", df.shape)
print(df.head(3))""",
        ),
        (
            "# CELL 2\nLoad Dataset, Push to MySQL, Read Back, Health Check",
            """def push_dataframe_to_mysql(input_df, table_name, sqlalchemy_engine):
    input_df.to_sql(name=table_name, con=sqlalchemy_engine, if_exists="replace", index=False)
    print(f"Data pushed to MySQL table: {table_name}")


def read_dataframe_from_mysql(table_name, sqlalchemy_engine):
    query = text(f"SELECT * FROM `{table_name}`")
    with sqlalchemy_engine.connect() as connection:
        return pd.read_sql(query, connection)


def dataset_health_check(input_df, target_column):
    print("Shape:", input_df.shape)
    print("\\nData Types")
    print(input_df.dtypes)
    print("\\nNull Counts")
    print(input_df.isnull().sum())
    print("\\nDuplicate Count")
    print(input_df.duplicated().sum())
    print("\\nTarget Distribution")
    if target_column in input_df.columns:
        print(input_df[target_column].value_counts(dropna=False))
    else:
        print(f"Target column '{target_column}' not found")


TABLE_NAME = "movies_raw"

if engine is None:
    raise RuntimeError("MySQL engine is not available. Fix CELL 1 before running CELL 2.")

push_dataframe_to_mysql(df, TABLE_NAME, engine)
df_sql = read_dataframe_from_mysql(TABLE_NAME, engine)

print("\\nRead Back Data")
print(df_sql.head(3))
print("\\nHealth Check Results")
dataset_health_check(df_sql, TARGET_COLUMN)""",
        ),
        (
            "# CELL 3\nAutoEDA using dtale",
            """def launch_dtale(input_df):
    dtale_instance = dtale.show(input_df, open_browser=False, subprocess=False)
    url_attribute = getattr(dtale_instance, "main_url", None)
    if callable(url_attribute):
        dtale_url = url_attribute()
    elif url_attribute:
        dtale_url = url_attribute
    else:
        dtale_url = "D-Tale URL not available; inspect the returned object manually."
    print("D-Tale URL:", dtale_url)
    return dtale_instance


def plot_class_distribution(input_df, target_column, save_path):
    plt.figure(figsize=(7, 5))
    sns.countplot(x=target_column, data=input_df, palette="Set2")
    plt.title("Class Distribution")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    return save_path


def plot_correlation_heatmap(input_df, save_path):
    numeric_df = input_df.select_dtypes(include=[np.number])
    plt.figure(figsize=(14, 10))
    sns.heatmap(numeric_df.corr(), cmap="coolwarm", annot=False)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    return save_path


dtale_instance = launch_dtale(df_sql)
class_distribution_path = plot_class_distribution(
    df_sql,
    TARGET_COLUMN,
    OUTPUT_PLOTS_DIR / "class_distribution.png",
)
correlation_heatmap_path = plot_correlation_heatmap(
    df_sql,
    OUTPUT_PLOTS_DIR / "correlation_heatmap.png",
)

print("Saved class distribution plot to:", class_distribution_path)
print("Saved correlation heatmap to:", correlation_heatmap_path)""",
        ),
        (
            "# CELL 4\nDefine Predictors, Target & Feature Types",
            """NUMERICAL_COLS = [
    "Marketing expense",
    "Production expense",
    "Multiplex coverage",
    "Budget",
    "Movie_length",
    "Lead_ Actor_Rating",
    "Lead_Actress_rating",
    "Director_rating",
    "Producer_rating",
    "Critic_rating",
    "Trailer_views",
    "Time_taken",
    "Twitter_hastags",
    "Avg_age_actors",
    "Num_multiplex",
    "Collection",
]

CATEGORICAL_COLS = ["3D_available", "Genre"]


def separate_features_and_target(input_df, target_column):
    X = input_df.drop(columns=[target_column]).copy()
    y = input_df[target_column].copy()
    return X, y


def encode_target(target_series):
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(target_series)
    class_mapping = {
        original_class: int(encoded_class)
        for encoded_class, original_class in enumerate(label_encoder.classes_)
    }
    encoded_series = pd.Series(y_encoded, index=target_series.index, name=target_series.name)
    print("Class Mapping:", class_mapping)
    print("Class Counts:")
    print(encoded_series.value_counts().sort_index())
    return label_encoder, encoded_series, class_mapping


X, y = separate_features_and_target(df_sql, TARGET_COLUMN)
label_encoder, y_encoded, class_mapping = encode_target(y)

print("\\nFeature Type Summary")
print("Numerical Columns:", len(NUMERICAL_COLS))
print(NUMERICAL_COLS)
print("\\nCategorical Columns:", len(CATEGORICAL_COLS))
print(CATEGORICAL_COLS)
print("\\nPredictor Shape:", X.shape)
print("Target Shape:", y_encoded.shape)""",
        ),
        (
            "# CELL 5\nTrain, Validation & Test Splits (60/20/20)",
            """def stratified_train_val_test_split(features_df, target_series, random_state=42):
    X_train, X_temp, y_train, y_temp = train_test_split(
        features_df,
        target_series,
        test_size=0.4,
        stratify=target_series,
        random_state=random_state,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.5,
        stratify=y_temp,
        random_state=random_state,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def print_split_distribution(split_name, target_series):
    distribution = target_series.value_counts(normalize=True).sort_index().mul(100).round(2)
    print(f"{split_name} class distribution (%)")
    print(distribution)


X_train, X_val, X_test, y_train, y_val, y_test = stratified_train_val_test_split(X, y_encoded)

print("X_train shape:", X_train.shape)
print("X_val shape  :", X_val.shape)
print("X_test shape :", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_val shape  :", y_val.shape)
print("y_test shape :", y_test.shape)
print()
print_split_distribution("Train", y_train)
print()
print_split_distribution("Validation", y_val)
print()
print_split_distribution("Test", y_test)""",
        ),
        (
            "# CELL 6\nBuild & Fit Preprocessing Pipeline (Train Only)",
            """def build_numerical_pipeline():
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("winsorizer", Winsorizer(capping_method="iqr", tail="both", fold=1.5)),
            ("scaler", StandardScaler()),
        ]
    )


def build_categorical_pipeline():
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    categories=[["NO", "YES"], ["Action", "Comedy", "Drama", "Thriller"]],
                    sparse_output=False,
                    handle_unknown="ignore",
                ),
            ),
        ]
    )


def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("num", build_numerical_pipeline(), NUMERICAL_COLS),
            ("cat", build_categorical_pipeline(), CATEGORICAL_COLS),
        ]
    )


preprocessor = build_preprocessor()
preprocessor.fit(X_train)

print("Preprocessor fitted on X_train only.")
print(preprocessor)""",
        ),
        (
            "# CELL 7\nTransform All Splits",
            """def get_explicit_transformed_column_names():
    categorical_names = [
        "3D_available_NO",
        "3D_available_YES",
        "Genre_Action",
        "Genre_Comedy",
        "Genre_Drama",
        "Genre_Thriller",
    ]
    return NUMERICAL_COLS + categorical_names


def transform_splits(fitted_preprocessor, X_train_df, X_val_df, X_test_df):
    transformed_columns = get_explicit_transformed_column_names()

    X_train_transformed = pd.DataFrame(
        fitted_preprocessor.transform(X_train_df),
        columns=transformed_columns,
        index=X_train_df.index,
    )
    X_val_transformed = pd.DataFrame(
        fitted_preprocessor.transform(X_val_df),
        columns=transformed_columns,
        index=X_val_df.index,
    )
    X_test_transformed = pd.DataFrame(
        fitted_preprocessor.transform(X_test_df),
        columns=transformed_columns,
        index=X_test_df.index,
    )
    return X_train_transformed, X_val_transformed, X_test_transformed


X_train_transformed, X_val_transformed, X_test_transformed = transform_splits(
    preprocessor,
    X_train,
    X_val,
    X_test,
)

print("X_train_transformed shape:", X_train_transformed.shape)
print("X_val_transformed shape  :", X_val_transformed.shape)
print("X_test_transformed shape :", X_test_transformed.shape)""",
        ),
        (
            "# CELL 8\nFeature Selection (Train Only)",
            """def select_features(train_df, val_df, test_df, train_target, k=15):
    k = min(k, train_df.shape[1])
    selector = SelectKBest(score_func=f_classif, k=k)
    train_selected = selector.fit_transform(train_df, train_target)
    val_selected = selector.transform(val_df)
    test_selected = selector.transform(test_df)
    selected_columns = train_df.columns[selector.get_support()].tolist()

    train_selected_df = pd.DataFrame(train_selected, columns=selected_columns, index=train_df.index)
    val_selected_df = pd.DataFrame(val_selected, columns=selected_columns, index=val_df.index)
    test_selected_df = pd.DataFrame(test_selected, columns=selected_columns, index=test_df.index)
    return selector, selected_columns, train_selected_df, val_selected_df, test_selected_df


selector, selected_columns, X_train_selected, X_val_selected, X_test_selected = select_features(
    X_train_transformed,
    X_val_transformed,
    X_test_transformed,
    y_train,
    k=15,
)

print("Features before selection:", X_train_transformed.shape[1])
print("Features after selection :", X_train_selected.shape[1])
print("Selected columns:")
print(selected_columns)""",
        ),
        (
            "# CELL 9\nSave Preprocessing Objects",
            """def save_object(object_to_save, save_path):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(object_to_save, save_path)
    file_size_kb = save_path.stat().st_size / 1024
    print(f"Saved: {save_path} | Size: {file_size_kb:.2f} KB")


save_object(preprocessor, MODEL_PREPROCESSOR_DIR / "preprocessor.pkl")
save_object(selector, MODEL_SELECTOR_DIR / "selector.pkl")
save_object(label_encoder, MODEL_PREPROCESSOR_DIR / "label_encoder.pkl")
save_object(selected_columns, MODEL_SELECTOR_DIR / "selected_columns.pkl")""",
        ),
        (
            "# CELL 10\nClass Balance Check & SMOTE (Train Only)",
            """# NOTE:
# SMOTE is applied only on training data when needed.
# It must never be applied on validation data, test data, or new/unseen production data,
# because those datasets should reflect the real-world class distribution.

def check_class_balance(target_series):
    class_percentages = target_series.value_counts(normalize=True).sort_index().mul(100)
    balance_difference = float(class_percentages.max() - class_percentages.min())
    return class_percentages, balance_difference


def apply_smote_if_needed(train_df, train_target, difference_threshold=10.0):
    class_percentages, balance_difference = check_class_balance(train_target)
    print("Training class percentages:")
    print(class_percentages.round(2))
    print(f"Class percentage difference: {balance_difference:.2f}%")

    if balance_difference <= difference_threshold:
        print("Classes are balanced within threshold. Skipping SMOTE.")
        return train_df.copy(), train_target.copy(), False

    print("Classes are imbalanced. Applying SMOTE on training data only.")
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(train_df, train_target)
    X_resampled_df = pd.DataFrame(X_resampled, columns=train_df.columns)
    y_resampled_series = pd.Series(y_resampled, name=train_target.name)
    return X_resampled_df, y_resampled_series, True


def plot_smote_comparison(before_target, after_target, save_path):
    before_counts = before_target.value_counts().sort_index()
    after_counts = after_target.value_counts().sort_index()
    comparison_df = pd.DataFrame({"Before_SMOTE": before_counts, "After_SMOTE": after_counts}).fillna(0)
    comparison_df.plot(kind="bar", figsize=(8, 5), color=["#1f77b4", "#ff7f0e"])
    plt.title("Class Distribution Before vs After SMOTE")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    return save_path


X_train_balanced, y_train_balanced, smote_applied = apply_smote_if_needed(X_train_selected, y_train)

if smote_applied:
    smote_plot_path = plot_smote_comparison(
        y_train,
        y_train_balanced,
        OUTPUT_PLOTS_DIR / "smote_comparison.png",
    )
    print("Saved SMOTE comparison plot to:", smote_plot_path)
else:
    print("SMOTE comparison plot not created because SMOTE was skipped.")""",
        ),
        (
            "# CELL 11\nBagging Classifier",
            """def evaluate_classifier(model, X_eval, y_eval, X_test_eval, y_test_eval):
    val_predictions = model.predict(X_eval)
    test_predictions = model.predict(X_test_eval)
    results = {
        "Val Accuracy": accuracy_score(y_eval, val_predictions),
        "Val F1": f1_score(y_eval, val_predictions, zero_division=0),
        "Val Precision": precision_score(y_eval, val_predictions, zero_division=0),
        "Val Recall": recall_score(y_eval, val_predictions, zero_division=0),
        "Val Confusion Matrix": confusion_matrix(y_eval, val_predictions),
        "Test Accuracy": accuracy_score(y_test_eval, test_predictions),
        "Test F1": f1_score(y_test_eval, test_predictions, zero_division=0),
    }
    return results


def train_bagging_model(X_train_df, y_train_series):
    param_grid = {
        "n_estimators": [50, 100],
        "max_samples": [0.7, 1.0],
    }
    grid_search = GridSearchCV(
        estimator=BaggingClassifier(random_state=42),
        param_grid=param_grid,
        cv=5,
        scoring="f1",
        n_jobs=-1,
    )
    grid_search.fit(X_train_df, y_train_series)
    return grid_search


bagging_grid = train_bagging_model(X_train_balanced, y_train_balanced)
bagging_metrics = evaluate_classifier(
    bagging_grid.best_estimator_,
    X_val_selected,
    y_val,
    X_test_selected,
    y_test,
)

print("Best Bagging Params:", bagging_grid.best_params_)
print("Validation Accuracy:", bagging_metrics["Val Accuracy"])
print("Validation F1:", bagging_metrics["Val F1"])
print("Validation Precision:", bagging_metrics["Val Precision"])
print("Validation Recall:", bagging_metrics["Val Recall"])
print("Validation Confusion Matrix:\\n", bagging_metrics["Val Confusion Matrix"])

bagging_results = {
    "Model": "Bagging",
    "best_estimator": bagging_grid.best_estimator_,
    "best_params": bagging_grid.best_params_,
    **bagging_metrics,
}""",
        ),
        (
            "# CELL 12\nRandom Forest Classifier",
            """def train_random_forest_model(X_train_df, y_train_series):
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [None, 8],
        "min_samples_split": [2, 5],
    }
    grid_search = GridSearchCV(
        estimator=RandomForestClassifier(random_state=42),
        param_grid=param_grid,
        cv=5,
        scoring="f1",
        n_jobs=-1,
    )
    grid_search.fit(X_train_df, y_train_series)
    return grid_search


rf_grid = train_random_forest_model(X_train_balanced, y_train_balanced)
rf_metrics = evaluate_classifier(
    rf_grid.best_estimator_,
    X_val_selected,
    y_val,
    X_test_selected,
    y_test,
)

print("Best Random Forest Params:", rf_grid.best_params_)
print("Validation Accuracy:", rf_metrics["Val Accuracy"])
print("Validation F1:", rf_metrics["Val F1"])
print("Validation Precision:", rf_metrics["Val Precision"])
print("Validation Recall:", rf_metrics["Val Recall"])
print("Validation Confusion Matrix:\\n", rf_metrics["Val Confusion Matrix"])

rf_results = {
    "Model": "Random Forest",
    "best_estimator": rf_grid.best_estimator_,
    "best_params": rf_grid.best_params_,
    **rf_metrics,
}""",
        ),
        (
            "# CELL 13\nAdaBoost Classifier",
            """def train_adaboost_model(X_train_df, y_train_series):
    param_grid = {
        "n_estimators": [50, 100],
        "learning_rate": [0.05, 0.1, 0.5],
    }
    grid_search = GridSearchCV(
        estimator=AdaBoostClassifier(random_state=42),
        param_grid=param_grid,
        cv=5,
        scoring="f1",
        n_jobs=-1,
    )
    grid_search.fit(X_train_df, y_train_series)
    return grid_search


ada_grid = train_adaboost_model(X_train_balanced, y_train_balanced)
ada_metrics = evaluate_classifier(
    ada_grid.best_estimator_,
    X_val_selected,
    y_val,
    X_test_selected,
    y_test,
)

print("Best AdaBoost Params:", ada_grid.best_params_)
print("Validation Accuracy:", ada_metrics["Val Accuracy"])
print("Validation F1:", ada_metrics["Val F1"])
print("Validation Precision:", ada_metrics["Val Precision"])
print("Validation Recall:", ada_metrics["Val Recall"])
print("Validation Confusion Matrix:\\n", ada_metrics["Val Confusion Matrix"])

ada_results = {
    "Model": "AdaBoost",
    "best_estimator": ada_grid.best_estimator_,
    "best_params": ada_grid.best_params_,
    **ada_metrics,
}""",
        ),
        (
            "# CELL 14\nGradient Boosting Classifier",
            """def train_gradient_boosting_model(X_train_df, y_train_series):
    param_grid = {
        "n_estimators": [100, 200],
        "learning_rate": [0.05, 0.1],
        "max_depth": [2, 3],
    }
    grid_search = GridSearchCV(
        estimator=GradientBoostingClassifier(random_state=42),
        param_grid=param_grid,
        cv=5,
        scoring="f1",
        n_jobs=-1,
    )
    grid_search.fit(X_train_df, y_train_series)
    return grid_search


gb_grid = train_gradient_boosting_model(X_train_balanced, y_train_balanced)
gb_metrics = evaluate_classifier(
    gb_grid.best_estimator_,
    X_val_selected,
    y_val,
    X_test_selected,
    y_test,
)

print("Best Gradient Boosting Params:", gb_grid.best_params_)
print("Validation Accuracy:", gb_metrics["Val Accuracy"])
print("Validation F1:", gb_metrics["Val F1"])
print("Validation Precision:", gb_metrics["Val Precision"])
print("Validation Recall:", gb_metrics["Val Recall"])
print("Validation Confusion Matrix:\\n", gb_metrics["Val Confusion Matrix"])

gb_results = {
    "Model": "Gradient Boosting",
    "best_estimator": gb_grid.best_estimator_,
    "best_params": gb_grid.best_params_,
    **gb_metrics,
}""",
        ),
        (
            "# CELL 15\nXGBoost Classifier",
            """def train_xgboost_model(X_train_df, y_train_series):
    param_grid = {
        "n_estimators": [100, 200],
        "learning_rate": [0.05, 0.1],
        "max_depth": [3, 5],
        "subsample": [0.8, 1.0],
    }
    base_model = XGBClassifier(
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1,
    )
    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=5,
        scoring="f1",
        n_jobs=-1,
    )
    grid_search.fit(X_train_df, y_train_series)
    return grid_search


xgb_grid = train_xgboost_model(X_train_balanced, y_train_balanced)
xgb_metrics = evaluate_classifier(
    xgb_grid.best_estimator_,
    X_val_selected,
    y_val,
    X_test_selected,
    y_test,
)

print("Best XGBoost Params:", xgb_grid.best_params_)
print("Validation Accuracy:", xgb_metrics["Val Accuracy"])
print("Validation F1:", xgb_metrics["Val F1"])
print("Validation Precision:", xgb_metrics["Val Precision"])
print("Validation Recall:", xgb_metrics["Val Recall"])
print("Validation Confusion Matrix:\\n", xgb_metrics["Val Confusion Matrix"])

xgb_results = {
    "Model": "XGBoost",
    "best_estimator": xgb_grid.best_estimator_,
    "best_params": xgb_grid.best_params_,
    **xgb_metrics,
}""",
        ),
        (
            "# CELL 16\nLightGBM Classifier",
            """def train_lightgbm_model(X_train_df, y_train_series):
    param_grid = {
        "n_estimators": [100, 200],
        "learning_rate": [0.05, 0.1],
        "num_leaves": [15, 31],
    }
    base_model = LGBMClassifier(random_state=42, verbose=-1)
    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=5,
        scoring="f1",
        n_jobs=-1,
    )
    grid_search.fit(X_train_df, y_train_series)
    return grid_search


lgbm_grid = train_lightgbm_model(X_train_balanced, y_train_balanced)
lgbm_metrics = evaluate_classifier(
    lgbm_grid.best_estimator_,
    X_val_selected,
    y_val,
    X_test_selected,
    y_test,
)

print("Best LightGBM Params:", lgbm_grid.best_params_)
print("Validation Accuracy:", lgbm_metrics["Val Accuracy"])
print("Validation F1:", lgbm_metrics["Val F1"])
print("Validation Precision:", lgbm_metrics["Val Precision"])
print("Validation Recall:", lgbm_metrics["Val Recall"])
print("Validation Confusion Matrix:\\n", lgbm_metrics["Val Confusion Matrix"])

lgbm_results = {
    "Model": "LightGBM",
    "best_estimator": lgbm_grid.best_estimator_,
    "best_params": lgbm_grid.best_params_,
    **lgbm_metrics,
}""",
        ),
        (
            "# CELL 17\nCatBoost Classifier",
            """def train_catboost_model(X_train_df, y_train_series):
    param_grid = {
        "iterations": [100, 200],
        "learning_rate": [0.05, 0.1],
        "depth": [4, 6],
    }
    base_model = CatBoostClassifier(verbose=0, random_state=42)
    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=5,
        scoring="f1",
        n_jobs=-1,
    )
    grid_search.fit(X_train_df, y_train_series)
    return grid_search


cat_grid = train_catboost_model(X_train_balanced, y_train_balanced)
cat_metrics = evaluate_classifier(
    cat_grid.best_estimator_,
    X_val_selected,
    y_val,
    X_test_selected,
    y_test,
)

print("Best CatBoost Params:", cat_grid.best_params_)
print("Validation Accuracy:", cat_metrics["Val Accuracy"])
print("Validation F1:", cat_metrics["Val F1"])
print("Validation Precision:", cat_metrics["Val Precision"])
print("Validation Recall:", cat_metrics["Val Recall"])
print("Validation Confusion Matrix:\\n", cat_metrics["Val Confusion Matrix"])

cat_results = {
    "Model": "CatBoost",
    "best_estimator": cat_grid.best_estimator_,
    "best_params": cat_grid.best_params_,
    **cat_metrics,
}""",
        ),
        (
            "# CELL 18\nSoft Voting Classifier",
            """def build_soft_voting_classifier():
    return VotingClassifier(
        estimators=[
            ("bagging", bagging_results["best_estimator"]),
            ("rf", rf_results["best_estimator"]),
            ("ada", ada_results["best_estimator"]),
            ("gb", gb_results["best_estimator"]),
            ("xgb", xgb_results["best_estimator"]),
            ("lgbm", lgbm_results["best_estimator"]),
            ("cat", cat_results["best_estimator"]),
        ],
        voting="soft",
    )


voting_model = build_soft_voting_classifier()
voting_cv_scores = cross_val_score(voting_model, X_train_balanced, y_train_balanced, cv=5, scoring="f1", n_jobs=-1)
voting_model.fit(X_train_balanced, y_train_balanced)
voting_metrics = evaluate_classifier(voting_model, X_val_selected, y_val, X_test_selected, y_test)

print("Voting CV F1 Scores:", voting_cv_scores)
print("Voting Mean CV F1:", voting_cv_scores.mean())
print("Validation Accuracy:", voting_metrics["Val Accuracy"])
print("Validation F1:", voting_metrics["Val F1"])
print("Validation Precision:", voting_metrics["Val Precision"])
print("Validation Recall:", voting_metrics["Val Recall"])
print("Validation Confusion Matrix:\\n", voting_metrics["Val Confusion Matrix"])

voting_results = {
    "Model": "Soft Voting",
    "best_estimator": voting_model,
    "best_params": {"cv_f1_mean": float(voting_cv_scores.mean())},
    **voting_metrics,
}""",
        ),
        (
            "# CELL 19\nStacking Classifier",
            """def build_stacking_classifier():
    return StackingClassifier(
        estimators=[
            ("bagging", bagging_results["best_estimator"]),
            ("rf", rf_results["best_estimator"]),
            ("ada", ada_results["best_estimator"]),
            ("gb", gb_results["best_estimator"]),
            ("xgb", xgb_results["best_estimator"]),
            ("lgbm", lgbm_results["best_estimator"]),
            ("cat", cat_results["best_estimator"]),
        ],
        final_estimator=LogisticRegression(max_iter=1000),
        cv=5,
        passthrough=False,
    )


stacking_model = build_stacking_classifier()
stacking_cv_scores = cross_val_score(
    stacking_model,
    X_train_balanced,
    y_train_balanced,
    cv=5,
    scoring="f1",
    n_jobs=-1,
)
stacking_model.fit(X_train_balanced, y_train_balanced)
stacking_metrics = evaluate_classifier(stacking_model, X_val_selected, y_val, X_test_selected, y_test)

print("Stacking CV F1 Scores:", stacking_cv_scores)
print("Stacking Mean CV F1:", stacking_cv_scores.mean())
print("Validation Accuracy:", stacking_metrics["Val Accuracy"])
print("Validation F1:", stacking_metrics["Val F1"])
print("Validation Precision:", stacking_metrics["Val Precision"])
print("Validation Recall:", stacking_metrics["Val Recall"])
print("Validation Confusion Matrix:\\n", stacking_metrics["Val Confusion Matrix"])

stacking_results = {
    "Model": "Stacking",
    "best_estimator": stacking_model,
    "best_params": {"cv_f1_mean": float(stacking_cv_scores.mean())},
    **stacking_metrics,
}""",
        ),
        (
            "# CELL 20\nCompare All 9 Models",
            """def build_model_comparison_dataframe(result_dicts):
    comparison_rows = []
    for result in result_dicts:
        comparison_rows.append(
            {
                "Model": result["Model"],
                "Val Accuracy": result["Val Accuracy"],
                "Val F1": result["Val F1"],
                "Val Precision": result["Val Precision"],
                "Val Recall": result["Val Recall"],
                "Test Accuracy": result["Test Accuracy"],
                "Test F1": result["Test F1"],
            }
        )
    comparison_df = pd.DataFrame(comparison_rows).sort_values("Val F1", ascending=False).reset_index(drop=True)
    return comparison_df


def plot_model_comparison(comparison_df, save_path):
    plot_df = comparison_df[["Model", "Val F1", "Test F1"]].set_index("Model")
    plot_df.plot(kind="bar", figsize=(12, 6))
    plt.title("Validation F1 vs Test F1 by Model")
    plt.ylabel("F1 Score")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    return save_path


all_results = [
    bagging_results,
    rf_results,
    ada_results,
    gb_results,
    xgb_results,
    lgbm_results,
    cat_results,
    voting_results,
    stacking_results,
]

comparison_df = build_model_comparison_dataframe(all_results)
comparison_csv_path = OUTPUT_REPORTS_DIR / "model_comparison.csv"
comparison_plot_path = OUTPUT_REPORTS_DIR / "model_comparison.png"
comparison_df.to_csv(comparison_csv_path, index=False)
plot_model_comparison(comparison_df, comparison_plot_path)

print(comparison_df)
print("\\nBest Model:", comparison_df.iloc[0]["Model"])
print("Saved comparison CSV to:", comparison_csv_path)
print("Saved comparison plot to:", comparison_plot_path)""",
        ),
        (
            "# CELL 21\nRetrain Best Model & Save Final Model",
            """def get_best_model_object(comparison_dataframe, result_dicts):
    best_model_name = comparison_dataframe.iloc[0]["Model"]
    for result in result_dicts:
        if result["Model"] == best_model_name:
            return best_model_name, result["best_estimator"]
    raise ValueError("Best model not found in result dictionaries.")


best_model_name, best_model = get_best_model_object(comparison_df, all_results)
X_combined = pd.concat([X_train_balanced, X_val_selected], axis=0)
y_combined = pd.concat([y_train_balanced, y_val], axis=0)

best_model.fit(X_combined, y_combined)
test_predictions = best_model.predict(X_test_selected)

print("Best model retrained:", best_model_name)
print(
    classification_report(
        y_test,
        test_predictions,
        target_names=["No Oscar", "Oscar Win"],
        zero_division=0,
    )
)

final_model_path = MODEL_FINAL_DIR / "final_model.pkl"
joblib.dump(best_model, final_model_path)
print("Saved final model to:", final_model_path)

final_model = best_model""",
        ),
        (
            "# CELL 22\nSHAP Explainability & Predict on New Data",
            """import shap


def generate_shap_summary_plot(model, background_df, sample_df, save_path):
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(sample_df)
    except Exception:
        background_sample = shap.sample(background_df, min(100, len(background_df)), random_state=42)
        explainer = shap.KernelExplainer(model.predict_proba, background_sample)
        shap_values = explainer.shap_values(sample_df, nsamples=100)

    values_to_plot = shap_values
    if isinstance(shap_values, list):
        values_to_plot = shap_values[-1]

    shap.summary_plot(values_to_plot, sample_df, show=False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    return save_path


def predict_new_samples(new_samples_df, fitted_preprocessor, fitted_selector, trained_model, fitted_label_encoder):
    transformed_new = fitted_preprocessor.transform(new_samples_df)
    transformed_new_df = pd.DataFrame(
        transformed_new,
        columns=get_explicit_transformed_column_names(),
    )
    selected_new = fitted_selector.transform(transformed_new_df)
    selected_new_df = pd.DataFrame(selected_new, columns=selected_columns)

    predicted_encoded = trained_model.predict(selected_new_df)
    predicted_labels = fitted_label_encoder.inverse_transform(predicted_encoded.astype(int))

    if hasattr(trained_model, "predict_proba"):
        predicted_probabilities = trained_model.predict_proba(selected_new_df).max(axis=1)
    else:
        predicted_probabilities = np.full(shape=len(new_samples_df), fill_value=np.nan)

    for index, (label, probability) in enumerate(zip(predicted_labels, predicted_probabilities), start=1):
        if pd.isna(probability):
            print(f"Sample {index}: Predicted Class = {label}")
        else:
            print(f"Sample {index}: Predicted Class = {label} | Confidence = {probability * 100:.2f}%")


shap_plot_path = generate_shap_summary_plot(
    final_model,
    X_train_balanced,
    X_test_selected.head(min(100, len(X_test_selected))),
    OUTPUT_PLOTS_DIR / "shap_summary.png",
)

new_samples = pd.DataFrame(
    [
        {
            "Marketing expense": 35.5,
            "Production expense": 65.2,
            "Multiplex coverage": 0.45,
            "Budget": 38000.0,
            "Movie_length": 142.0,
            "Lead_ Actor_Rating": 8.2,
            "Lead_Actress_rating": 8.0,
            "Director_rating": 8.1,
            "Producer_rating": 7.9,
            "Critic_rating": 8.3,
            "Trailer_views": 550000,
            "3D_available": "YES",
            "Time_taken": 110.0,
            "Twitter_hastags": 240.0,
            "Genre": "Thriller",
            "Avg_age_actors": 30,
            "Num_multiplex": 520,
            "Collection": 52000,
        },
        {
            "Marketing expense": 15.0,
            "Production expense": 42.5,
            "Multiplex coverage": 0.32,
            "Budget": 28000.0,
            "Movie_length": 128.0,
            "Lead_ Actor_Rating": 7.1,
            "Lead_Actress_rating": 7.3,
            "Director_rating": 7.0,
            "Producer_rating": 7.2,
            "Critic_rating": 6.8,
            "Trailer_views": 320000,
            "3D_available": "NO",
            "Time_taken": 125.0,
            "Twitter_hastags": 180.0,
            "Genre": "Comedy",
            "Avg_age_actors": 34,
            "Num_multiplex": 410,
            "Collection": 38000,
        },
        {
            "Marketing expense": 48.0,
            "Production expense": 75.0,
            "Multiplex coverage": 0.58,
            "Budget": 47000.0,
            "Movie_length": 150.0,
            "Lead_ Actor_Rating": 8.6,
            "Lead_Actress_rating": 8.4,
            "Director_rating": 8.5,
            "Producer_rating": 8.3,
            "Critic_rating": 8.7,
            "Trailer_views": 680000,
            "3D_available": "YES",
            "Time_taken": 105.0,
            "Twitter_hastags": 290.0,
            "Genre": "Action",
            "Avg_age_actors": 29,
            "Num_multiplex": 610,
            "Collection": 65000,
        },
    ]
)

print("Saved SHAP summary plot to:", shap_plot_path)
predict_new_samples(new_samples, preprocessor, selector, final_model, label_encoder)

# FastAPI deployment: next prompt
print("\\nPipeline complete.")""",
        ),
    ]

    for markdown_text, code_text in sections:
        add_section(notebook_object, markdown_text, code_text)

    nbf.write(notebook_object, str(notebook_path))
    print(f"Notebook written to: {notebook_path}")
    print(f"Notebook cell count: {len(notebook_object.cells)}")


if __name__ == "__main__":
    build_notebook()
