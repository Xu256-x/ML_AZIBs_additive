import os
import sys
import json
import warnings
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import r2_score, mean_squared_error

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor

warnings.filterwarnings("ignore")

try:
    from skopt import BayesSearchCV
    from skopt.space import Real, Integer, Categorical
    HAS_SKOPT = True
except Exception:
    HAS_SKOPT = False

try:
    from scipy.stats import loguniform, randint, uniform
    HAS_SCIPY_STATS = True
except Exception:
    HAS_SCIPY_STATS = False

try:
    from openpyxl import Workbook  # noqa
    HAS_OPENPYXL = True
except Exception:
    HAS_OPENPYXL = False

# =========================================================
# 字体设置：数字和英文字母用 Times New Roman 加粗，中文用 SimHei 回退
# =========================================================
import matplotlib.font_manager as fm
available_fonts = [f.name for f in fm.fontManager.ttflist]
chinese_font = None
for font_name in ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']:
    if font_name in available_fonts:
        chinese_font = font_name
        break
if chinese_font is None:
    chinese_font = 'sans-serif'

plt.rcParams['font.family'] = ['Times New Roman', chinese_font]
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['axes.unicode_minus'] = False

# =========================================================
# 0. 全局参数区（固定随机种子 33，只保留无加权方案）
# =========================================================
DATA_FILE_CANDIDATES = [
    r"D:/ML_AZIBs/data_f.xlsx",   # 请修改为您的实际路径
]

TARGET_COL = "bind_energy"

SELECTED_FEATURES = [
    "HOMO",
    "HBA",
    "Hirshfeld_q_min",
]

OPTIONAL_ID_COLS = ["NO", "name"]

TEST_SIZE = 0.30
RANDOM_SEED = 33

DESIRED_BINS = 5
CV_SPLITS = 5

BAYES_N_ITER_TREE = 60

POLY_DEGREES = [2, 3]
POLY_INTERACTION_ONLY = [True, False]

# 只保留无加权方案
WEIGHT_SCHEMES = {
    "none": {"low": 1.0, "mid": 1.0, "high": 1.0},
}

BIAS_BINS = 3

OUTPUT_DIR = "3特征_输出"
os.makedirs(OUTPUT_DIR, exist_ok=True)


class TeeLogger:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


def setup_logging(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(output_dir, f"运行日志_{timestamp}.log")
    log_file = open(log_path, "w", encoding="utf-8", buffering=1)
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    sys.stdout = TeeLogger(original_stdout, log_file)
    sys.stderr = TeeLogger(original_stderr, log_file)
    print("=" * 140)
    print("日志系统已启动（单种子版本，仅保留无加权方案，图例已精简）")
    print(f"日志文件：{log_path}")
    print("=" * 140)
    return log_path, log_file, original_stdout, original_stderr


# =========================================================
# 1. 基础工具函数
# =========================================================
def resolve_data_file(candidates):
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError("未找到数据文件，请修改 DATA_FILE_CANDIDATES 路径。")

def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

def make_binned_labels(y, desired_bins=5, min_count_per_bin=2):
    y = pd.Series(y).copy()
    for q in range(desired_bins, 1, -1):
        try:
            y_binned = pd.qcut(y, q=q, labels=False, duplicates="drop")
            counts = pd.Series(y_binned).value_counts().sort_index()
            if len(counts) < 2:
                continue
            if counts.min() >= min_count_per_bin:
                return y_binned, q, counts.to_dict()
        except Exception:
            continue
    return None, None, None

def make_stratified_cv_splits(X_train, y_train, desired_bins=5, n_splits=5, random_state=50):
    y_binned_cv, bins_used, bin_counts = make_binned_labels(y_train, desired_bins=desired_bins, min_count_per_bin=n_splits)
    if y_binned_cv is None:
        raise ValueError("训练集无法构造近似分层交叉验证。")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    cv_splits = list(skf.split(X_train, y_binned_cv))
    return cv_splits, y_binned_cv, bins_used, bin_counts

def safe_qcut_labels(y_series, q=3):
    y_series = pd.Series(y_series).copy()
    for qq in range(q, 1, -1):
        try:
            bins = pd.qcut(y_series, q=qq, duplicates="drop")
            if bins.nunique() >= 2:
                return bins
        except Exception:
            continue
    return pd.Series(["全部样本"] * len(y_series), index=y_series.index)

def build_sample_weights_from_y(y_train, scheme_name):
    # scheme_name 固定为 "none"，直接返回全1权重
    n = len(y_train)
    sample_weights = np.ones(n)
    # 构造虚拟分箱标签（仅用于兼容）
    bins = pd.Series(["全部"] * n, index=y_train.index)
    weight_map = {"全部": 1.0}
    return sample_weights, bins, weight_map

def make_fit_params(estimator, sample_weights):
    if sample_weights is None:
        return {}
    if isinstance(estimator, Pipeline):
        return {"model__sample_weight": sample_weights}
    return {"sample_weight": sample_weights}

def evaluate_cv(estimator, X_train, y_train, cv_splits, sample_weights=None):
    train_r2_scores, train_rmse_scores, cv_r2_scores, cv_rmse_scores = [], [], [], []
    for tr_idx, val_idx in cv_splits:
        X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train.iloc[tr_idx], y_train.iloc[val_idx]
        sw_tr = np.array(sample_weights)[tr_idx] if sample_weights is not None else None
        model = clone(estimator)
        fit_params = make_fit_params(model, sw_tr)
        model.fit(X_tr, y_tr, **fit_params)
        y_tr_pred, y_val_pred = model.predict(X_tr), model.predict(X_val)
        train_r2_scores.append(r2_score(y_tr, y_tr_pred))
        train_rmse_scores.append(rmse(y_tr, y_tr_pred))
        cv_r2_scores.append(r2_score(y_val, y_val_pred))
        cv_rmse_scores.append(rmse(y_val, y_val_pred))
    return {
        "train_cv_r2_mean": float(np.mean(train_r2_scores)),
        "train_cv_r2_std": float(np.std(train_r2_scores)),
        "train_cv_rmse_mean": float(np.mean(train_rmse_scores)),
        "train_cv_rmse_std": float(np.std(train_rmse_scores)),
        "cv_r2_mean": float(np.mean(cv_r2_scores)),
        "cv_r2_std": float(np.std(cv_r2_scores)),
        "cv_rmse_mean": float(np.mean(cv_rmse_scores)),
        "cv_rmse_std": float(np.std(cv_rmse_scores)),
    }

def evaluate_train_test(estimator, X_train, y_train, X_test, y_test, sample_weights=None):
    model = clone(estimator)
    fit_params = make_fit_params(model, sample_weights)
    model.fit(X_train, y_train, **fit_params)
    y_train_pred, y_test_pred = model.predict(X_train), model.predict(X_test)
    metrics = {
        "train_r2": float(r2_score(y_train, y_train_pred)),
        "train_rmse": float(rmse(y_train, y_train_pred)),
        "test_r2": float(r2_score(y_test, y_test_pred)),
        "test_rmse": float(rmse(y_test, y_test_pred)),
    }
    pred_df = pd.DataFrame({
        "set": ["train"] * len(y_train) + ["test"] * len(y_test),
        "true_value": np.concatenate([y_train.values, y_test.values]),
        "pred_value": np.concatenate([y_train_pred, y_test_pred]),
    })
    pred_df["residual"] = pred_df["pred_value"] - pred_df["true_value"]
    pred_df["abs_error"] = np.abs(pred_df["residual"])
    return metrics, pred_df, model


# =========================================================
# 2. 模型配置
# =========================================================
def get_model_configs(random_state):
    configs = []
    configs.append({
        "model_name": "LinearRegression_普通线性",
        "search_type": "direct",
        "search_method_text": "直接训练",
        "note": "标准化后直接做线性回归",
        "estimator": Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    })
    configs.append({
        "model_name": "PolynomialLinearRegression_交互增强",
        "search_type": "grid",
        "search_method_text": "网格搜索",
        "note": "多项式特征+线性回归",
        "estimator": Pipeline([("poly", PolynomialFeatures(include_bias=False)), ("scaler", StandardScaler()), ("model", LinearRegression())]),
        "param_space": {"poly__degree": POLY_DEGREES, "poly__interaction_only": POLY_INTERACTION_ONLY}
    })

    if not HAS_SKOPT and not HAS_SCIPY_STATS:
        raise ImportError("需要 scikit-optimize 或 scipy.")

    if HAS_SKOPT:
        gb_param_space = {
            "n_estimators": Integer(50, 800),
            "learning_rate": Real(0.005, 0.30, prior="log-uniform"),
            "max_depth": Integer(2, 6),
            "min_samples_split": Integer(2, 15),
            "min_samples_leaf": Integer(1, 8),
            "subsample": Real(0.50, 1.00),
            "max_features": Categorical([None, "sqrt", "log2", 0.5, 0.7, 1.0])
        }
        rf_param_space = {
            "n_estimators": Integer(200, 1500),
            "max_depth": Integer(2, 25),
            "min_samples_split": Integer(2, 15),
            "min_samples_leaf": Integer(1, 8),
            "max_features": Categorical(["sqrt", "log2", 0.5, 0.7, 1.0]),
            "bootstrap": Categorical([True, False])
        }
        et_param_space = {
            "n_estimators": Integer(200, 1500),
            "max_depth": Integer(2, 25),
            "min_samples_split": Integer(2, 15),
            "min_samples_leaf": Integer(1, 8),
            "max_features": Categorical(["sqrt", "log2", 0.5, 0.7, 1.0]),
            "bootstrap": Categorical([True, False])
        }
        tree_search_type = "bayes"
        tree_search_text = "贝叶斯优化"
    else:
        gb_param_space = {
            "n_estimators": randint(50, 801),
            "learning_rate": loguniform(0.005, 0.30),
            "max_depth": randint(2, 7),
            "min_samples_split": randint(2, 16),
            "min_samples_leaf": randint(1, 9),
            "subsample": uniform(0.50, 0.50),
            "max_features": [None, "sqrt", "log2", 0.5, 0.7, 1.0]
        }
        rf_param_space = {
            "n_estimators": randint(200, 1501),
            "max_depth": randint(2, 26),
            "min_samples_split": randint(2, 16),
            "min_samples_leaf": randint(1, 9),
            "max_features": ["sqrt", "log2", 0.5, 0.7, 1.0],
            "bootstrap": [True, False]
        }
        et_param_space = {
            "n_estimators": randint(200, 1501),
            "max_depth": randint(2, 26),
            "min_samples_split": randint(2, 16),
            "min_samples_leaf": randint(1, 9),
            "max_features": ["sqrt", "log2", 0.5, 0.7, 1.0],
            "bootstrap": [True, False]
        }
        tree_search_type = "random"
        tree_search_text = "随机搜索"

    configs.append({
        "model_name": "GradientBoosting",
        "search_type": tree_search_type,
        "search_method_text": tree_search_text,
        "note": "GBDT",
        "estimator": GradientBoostingRegressor(random_state=random_state),
        "param_space": gb_param_space,
        "n_iter": BAYES_N_ITER_TREE
    })
    configs.append({
        "model_name": "RandomForest",
        "search_type": tree_search_type,
        "search_method_text": tree_search_text,
        "note": "随机森林",
        "estimator": RandomForestRegressor(random_state=random_state, n_jobs=-1),
        "param_space": rf_param_space,
        "n_iter": BAYES_N_ITER_TREE
    })
    configs.append({
        "model_name": "ExtraTrees",
        "search_type": tree_search_type,
        "search_method_text": tree_search_text,
        "note": "极端随机树",
        "estimator": ExtraTreesRegressor(random_state=random_state, n_jobs=-1),
        "param_space": et_param_space,
        "n_iter": BAYES_N_ITER_TREE
    })
    return configs

def build_search_object(cfg, cv_splits, random_state):
    if cfg["search_type"] == "direct":
        return None
    if cfg["search_type"] == "grid":
        return GridSearchCV(estimator=cfg["estimator"], param_grid=cfg["param_space"], scoring="r2", cv=cv_splits, n_jobs=-1, refit=True)
    if cfg["search_type"] == "bayes":
        return BayesSearchCV(estimator=cfg["estimator"], search_spaces=cfg["param_space"], n_iter=cfg["n_iter"], scoring="r2", cv=cv_splits, n_jobs=-1, refit=True, random_state=random_state)
    if cfg["search_type"] == "random":
        return RandomizedSearchCV(estimator=cfg["estimator"], param_distributions=cfg["param_space"], n_iter=cfg["n_iter"], scoring="r2", cv=cv_splits, n_jobs=-1, refit=True, random_state=random_state)
    raise ValueError(f"未知搜索类型：{cfg['search_type']}")


# =========================================================
# 3. 单模型运行 + 绘图（图例已精简）
# =========================================================
def run_one_model_and_plot(cfg, X_train, y_train, X_test, y_test, cv_splits,
                           sample_weights_train, weight_scheme_name, output_subdir):
    model_name = cfg["model_name"]
    print("\n" + "=" * 130)
    print(f"开始运行模型：{model_name}  |  加权方案：{weight_scheme_name}")
    print("=" * 130)

    if cfg["search_type"] == "direct":
        best_estimator = clone(cfg["estimator"])
        fit_params = make_fit_params(best_estimator, sample_weights_train)
        best_estimator.fit(X_train, y_train, **fit_params)
        best_params = {}
        best_search_cv_r2 = np.nan
    else:
        searcher = build_search_object(cfg, cv_splits, random_state=RANDOM_SEED)
        fit_params = make_fit_params(cfg["estimator"], sample_weights_train)
        searcher.fit(X_train, y_train, **fit_params)
        best_estimator = searcher.best_estimator_
        best_params = searcher.best_params_
        best_search_cv_r2 = float(searcher.best_score_)

    cv_metrics = evaluate_cv(best_estimator, X_train, y_train, cv_splits, sample_weights_train)
    tt_metrics, pred_df, fitted_model = evaluate_train_test(best_estimator, X_train, y_train, X_test, y_test, sample_weights_train)

    config_id = f"{model_name}__权重方案={weight_scheme_name}"
    result_row = {
        "config_id": config_id, "模型": model_name, "加权方案": weight_scheme_name,
        "search_method": cfg["search_method_text"], "note": cfg["note"],
        "best_search_cv_r2": best_search_cv_r2,
        "train_cv_r2_mean": cv_metrics["train_cv_r2_mean"], "train_cv_r2_std": cv_metrics["train_cv_r2_std"],
        "cv_r2_mean": cv_metrics["cv_r2_mean"], "cv_r2_std": cv_metrics["cv_r2_std"],
        "train_r2": tt_metrics["train_r2"], "train_rmse": tt_metrics["train_rmse"],
        "test_r2": tt_metrics["test_r2"], "test_rmse": tt_metrics["test_rmse"],
        "best_params_json": json.dumps(best_params, ensure_ascii=False)
    }

    safe_name = config_id.replace("/", "_").replace("\\", "_").replace(":", "_")
    
    train_df = pred_df[pred_df["set"] == "train"].copy()
    test_df = pred_df[pred_df["set"] == "test"].copy()
    
    test_r2 = tt_metrics["test_r2"]
    test_rmse = tt_metrics["test_rmse"]
    
    # ★ 图例只显示模型名称，不显示加权方案
    legend_label = model_name
    
    fig1, ax1 = plt.subplots(figsize=(7, 7))
    
    min_v = min(pred_df["true_value"].min(), pred_df["pred_value"].min())
    max_v = max(pred_df["true_value"].max(), pred_df["pred_value"].max())
    line_handle = ax1.plot([min_v, max_v], [min_v, max_v], 'k--', linewidth=1.5, label=legend_label, zorder=1)
    
    train_scatter = ax1.scatter(train_df["true_value"], train_df["pred_value"], 
                                s=35, label="训练集", color='#B6E4EB', 
                                edgecolors='#5AA9B8', linewidth=0.8, zorder=2)
    test_scatter = ax1.scatter(test_df["true_value"], test_df["pred_value"], 
                               s=55, marker="^", label="测试集", color='#FCA8A8',
                               edgecolors='#D65B5B', linewidth=0.8, zorder=2)
    
    ax1.set_xlabel("真实值", fontsize=14, fontweight='bold')
    ax1.set_ylabel("预测值", fontsize=14, fontweight='bold')
    ax1.grid(alpha=0.3)
    
    handles = [train_scatter, test_scatter, line_handle[0]]
    labels = ["训练集", "测试集", legend_label]
    ax1.legend(handles, labels, loc='upper left', frameon=False, prop={'size': 12, 'weight': 'bold'})
    
    textstr = f'$R^2 = {test_r2:.4f}$\nRMSE = {test_rmse:.4f}'
    ax1.text(0.95, 0.05, textstr, transform=ax1.transAxes,
             fontsize=12, fontweight='bold',
             verticalalignment='bottom', horizontalalignment='right',
             bbox=None)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_subdir, f"{safe_name}_真实值预测值散点图.png"), dpi=300, bbox_inches="tight")
    plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(7, 5))
    ax2.scatter(test_df["true_value"], test_df["residual"], s=55, color='#FCA8A8',
                edgecolors='#D65B5B', linewidth=0.8)
    ax2.axhline(0, linestyle="--", linewidth=1.5, color='black')
    ax2.set_xlabel("真实值", fontsize=14, fontweight='bold')
    ax2.set_ylabel("残差 (预测值 - 真实值)", fontsize=14, fontweight='bold')
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_subdir, f"{safe_name}_测试集残差图.png"), dpi=300, bbox_inches="tight")
    plt.close(fig2)

    bias_df = analyze_prediction_bias(pred_df, bias_bins=BIAS_BINS)
    if len(bias_df) > 0:
        bias_df.insert(0, "config_id", config_id)
        bias_df.to_csv(os.path.join(output_subdir, f"{safe_name}_区间偏差分析.csv"), index=False, encoding="utf-8-sig")

    print(f"完成模型 {model_name} | test R2 = {test_r2:.6f} | test RMSE = {test_rmse:.6f}")
    return result_row, pred_df, fitted_model, cv_metrics, tt_metrics

def analyze_prediction_bias(pred_df, bias_bins=3):
    test_df = pred_df[pred_df["set"] == "test"].copy().reset_index(drop=True)
    if len(test_df) == 0:
        return pd.DataFrame()
    test_df["能量区间"] = safe_qcut_labels(test_df["true_value"], q=bias_bins).astype(str)
    rows = []
    for rng, sub in test_df.groupby("能量区间", sort=False):
        mean_residual = sub["residual"].mean()
        rows.append({
            "能量区间": rng, "样本数": len(sub), "该区间真实值均值": sub["true_value"].mean(),
            "该区间预测值均值": sub["pred_value"].mean(), "平均残差_pred减true": mean_residual,
            "平均绝对误差": sub["abs_error"].mean(), "区间RMSE": rmse(sub["true_value"], sub["pred_value"]),
            "偏差判断": "整体预测偏高" if mean_residual > 0 else ("整体预测偏低" if mean_residual < 0 else "无明显偏差")
        })
    return pd.DataFrame(rows)

def extract_top_errors(pred_df, original_test_df, top_n=10):
    test_pred_df = pred_df[pred_df["set"] == "test"].copy().reset_index(drop=True)
    if len(test_pred_df) == 0:
        return pd.DataFrame()
    merged = pd.concat([original_test_df.reset_index(drop=True), test_pred_df], axis=1)
    top_df = merged.sort_values("abs_error", ascending=False).head(top_n).copy()
    return top_df


# =========================================================
# 4. 集成模型（图例已精简）
# =========================================================
def build_ensemble_and_plot(models_info_dict, X_train, y_train, X_test, y_test,
                           weight_scheme_name, output_subdir, original_test_df):
    required_models = ["GradientBoosting", "RandomForest", "ExtraTrees"]
    if not all(m in models_info_dict for m in required_models):
        return [], pd.DataFrame()

    results = []
    pred_rows = []
    train_preds = {}
    test_preds = {}
    cv_scores = {}
    for m in required_models:
        model = models_info_dict[m]["fitted_model"]
        train_preds[m] = model.predict(X_train)
        test_preds[m] = model.predict(X_test)
        cv_scores[m] = models_info_dict[m]["cv_r2_mean"]

    simple_weights = {m: 1.0/len(required_models) for m in required_models}
    ensemble_defs = [
        ("TreeEnsemble_简单平均", simple_weights),
        ("TreeEnsemble_CV加权平均", {m: max(float(cv_scores[m]), 1e-8) for m in required_models})
    ]
    for name, w in ensemble_defs:
        if name == "TreeEnsemble_CV加权平均":
            total = sum(w.values())
            if total > 0:
                w = {k: v/total for k, v in w.items()}
            else:
                w = {k: 1.0/len(required_models) for k in required_models}
            ensemble_defs[1] = (name, w)

    for ensemble_name, weight_map in ensemble_defs:
        train_pred = np.zeros(len(X_train))
        test_pred = np.zeros(len(X_test))
        for m in required_models:
            train_pred += weight_map[m] * train_preds[m]
            test_pred += weight_map[m] * test_preds[m]

        train_r2 = r2_score(y_train, train_pred)
        train_rmse = rmse(y_train, train_pred)
        test_r2 = r2_score(y_test, test_pred)
        test_rmse = rmse(y_test, test_pred)

        config_id = f"{ensemble_name}__权重方案={weight_scheme_name}"
        result_row = {
            "config_id": config_id, "模型": ensemble_name, "加权方案": weight_scheme_name,
            "search_method": "无搜索", "note": f"基于三树集成；权重={json.dumps(weight_map, ensure_ascii=False)}",
            "best_search_cv_r2": np.nan, "train_cv_r2_mean": np.nan, "train_cv_r2_std": np.nan,
            "cv_r2_mean": float(sum(weight_map[m] * cv_scores[m] for m in required_models)),
            "train_r2": float(train_r2), "train_rmse": float(train_rmse),
            "test_r2": float(test_r2), "test_rmse": float(test_rmse),
            "best_params_json": json.dumps(weight_map, ensure_ascii=False)
        }
        results.append(result_row)

        pred_df = pd.DataFrame({
            "set": ["train"] * len(y_train) + ["test"] * len(y_test),
            "true_value": np.concatenate([y_train.values, y_test.values]),
            "pred_value": np.concatenate([train_pred, test_pred]),
        })
        pred_df["residual"] = pred_df["pred_value"] - pred_df["true_value"]
        pred_df["abs_error"] = np.abs(pred_df["residual"])

        safe_name = config_id.replace("/", "_").replace("\\", "_").replace(":", "_")
        train_df_plot = pred_df[pred_df["set"] == "train"]
        test_df_plot = pred_df[pred_df["set"] == "test"]
        
        # ★ 图例只显示集成名称
        legend_label = ensemble_name
        
        fig1, ax1 = plt.subplots(figsize=(7, 7))
        min_v = min(pred_df["true_value"].min(), pred_df["pred_value"].min())
        max_v = max(pred_df["true_value"].max(), pred_df["pred_value"].max())
        line_handle = ax1.plot([min_v, max_v], [min_v, max_v], 'k--', linewidth=1.5, label=legend_label, zorder=1)
        
        train_scatter = ax1.scatter(train_df_plot["true_value"], train_df_plot["pred_value"], 
                                    s=35, label="训练集", color='#B6E4EB',
                                    edgecolors='#5AA9B8', linewidth=0.8, zorder=2)
        test_scatter = ax1.scatter(test_df_plot["true_value"], test_df_plot["pred_value"], 
                                   s=55, marker="^", label="测试集", color='#FCA8A8',
                                   edgecolors='#D65B5B', linewidth=0.8, zorder=2)
        
        ax1.set_xlabel("真实值", fontsize=14, fontweight='bold')
        ax1.set_ylabel("预测值", fontsize=14, fontweight='bold')
        ax1.grid(alpha=0.3)
        
        handles = [train_scatter, test_scatter, line_handle[0]]
        labels = ["训练集", "测试集", legend_label]
        ax1.legend(handles, labels, loc='upper left', frameon=False, prop={'size': 12, 'weight': 'bold'})
        
        textstr = f'$R^2 = {test_r2:.4f}$\nRMSE = {test_rmse:.4f}'
        ax1.text(0.95, 0.05, textstr, transform=ax1.transAxes,
                 fontsize=12, fontweight='bold',
                 verticalalignment='bottom', horizontalalignment='right',
                 bbox=None)
        plt.tight_layout()
        plt.savefig(os.path.join(output_subdir, f"{safe_name}_真实值预测值散点图.png"), dpi=300, bbox_inches="tight")
        plt.close(fig1)

        fig2, ax2 = plt.subplots(figsize=(7, 5))
        ax2.scatter(test_df_plot["true_value"], test_df_plot["residual"], s=55, color='#FCA8A8',
                    edgecolors='#D65B5B', linewidth=0.8)
        ax2.axhline(0, linestyle="--", linewidth=1.5, color='black')
        ax2.set_xlabel("真实值", fontsize=14, fontweight='bold')
        ax2.set_ylabel("残差 (预测值 - 真实值)", fontsize=14, fontweight='bold')
        ax2.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_subdir, f"{safe_name}_测试集残差图.png"), dpi=300, bbox_inches="tight")
        plt.close(fig2)

        bias_df = analyze_prediction_bias(pred_df, bias_bins=BIAS_BINS)
        if len(bias_df) > 0:
            bias_df.insert(0, "config_id", config_id)
            bias_df.to_csv(os.path.join(output_subdir, f"{safe_name}_区间偏差分析.csv"), index=False, encoding="utf-8-sig")

        top_error_df = extract_top_errors(pred_df, original_test_df, top_n=10)
        if len(top_error_df) > 0:
            top_error_df.insert(0, "config_id", config_id)
            top_error_df.to_csv(os.path.join(output_subdir, f"{safe_name}_最大误差样本Top10.csv"), index=False, encoding="utf-8-sig")

        pred_rows.append(pred_df)
        print(f"完成集成 {ensemble_name} | test R2 = {test_r2:.6f} | test RMSE = {test_rmse:.6f}")

    return results, pd.concat(pred_rows, ignore_index=True) if pred_rows else pd.DataFrame()


# =========================================================
# 5. 主函数
# =========================================================
def main():
    print("=" * 140)
    print("单种子（33）全面建模，仅保留无加权方案，图例已精简（不显示加权方案）")
    print("=" * 140)

    data_file = resolve_data_file(DATA_FILE_CANDIDATES)
    df = pd.read_excel(data_file)

    required_cols = SELECTED_FEATURES + [TARGET_COL]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"缺少列：{missing}")

    use_cols = SELECTED_FEATURES + [TARGET_COL]
    for c in OPTIONAL_ID_COLS:
        if c in df.columns:
            use_cols.append(c)

    data = df[use_cols].copy().dropna(subset=SELECTED_FEATURES + [TARGET_COL]).reset_index(drop=True)
    X_all = data[SELECTED_FEATURES].copy()
    y_all = data[TARGET_COL].copy()

    print(f"数据文件：{data_file}")
    print(f"样本数：{len(data)}")
    print(f"固定特征：{SELECTED_FEATURES}")
    print(f"固定随机种子：{RANDOM_SEED}")

    y_binned_split, _, _ = make_binned_labels(y_all, desired_bins=DESIRED_BINS, min_count_per_bin=2)
    if y_binned_split is None:
        raise ValueError("无法完成近似分层划分。")
    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y_binned_split
    )
    test_original_df = data.loc[X_test.index].copy()
    print(f"训练集：{len(X_train)}，测试集：{len(X_test)}")

    cv_splits, _, _, _ = make_stratified_cv_splits(X_train, y_train, desired_bins=DESIRED_BINS, n_splits=CV_SPLITS, random_state=RANDOM_SEED)

    all_result_rows = []
    all_pred_dfs = []

    for weight_scheme_name in WEIGHT_SCHEMES.keys():
        print("\n" + "-" * 140)
        print(f"当前加权方案：{weight_scheme_name}")
        print("-" * 140)

        sample_weights_train, _, weight_map = build_sample_weights_from_y(y_train, weight_scheme_name)
        print(f"训练集权重映射：{weight_map}")

        subdir = os.path.join(OUTPUT_DIR, f"加权方案_{weight_scheme_name}")
        os.makedirs(subdir, exist_ok=True)

        model_configs = get_model_configs(random_state=RANDOM_SEED)
        tree_models_info = {}

        for cfg in model_configs:
            result_row, pred_df, fitted_model, cv_metrics, tt_metrics = run_one_model_and_plot(
                cfg, X_train, y_train, X_test, y_test, cv_splits,
                sample_weights_train, weight_scheme_name, subdir
            )
            all_result_rows.append(result_row)
            all_pred_dfs.append(pred_df)

            if cfg["model_name"] in ["GradientBoosting", "RandomForest", "ExtraTrees"]:
                tree_models_info[cfg["model_name"]] = {
                    "fitted_model": fitted_model,
                    "cv_r2_mean": cv_metrics["cv_r2_mean"]
                }

        if len(tree_models_info) == 3:
            ensemble_results, ensemble_pred_df = build_ensemble_and_plot(
                tree_models_info, X_train, y_train, X_test, y_test,
                weight_scheme_name, subdir, test_original_df
            )
            all_result_rows.extend(ensemble_results)
            if len(ensemble_pred_df) > 0:
                all_pred_dfs.append(ensemble_pred_df)

    results_df = pd.DataFrame(all_result_rows)
    results_df.to_csv(os.path.join(OUTPUT_DIR, "所有模型结果明细.csv"), index=False, encoding="utf-8-sig")
    if all_pred_dfs:
        pd.concat(all_pred_dfs, ignore_index=True).to_csv(os.path.join(OUTPUT_DIR, "所有预测明细.csv"), index=False, encoding="utf-8-sig")

    print("\n" + "=" * 140)
    print("运行完成！所有模型的结果和诊断图已保存。")
    print(f"主输出目录：{OUTPUT_DIR}")
    for ws in WEIGHT_SCHEMES.keys():
        print(f"  加权方案 '{ws}' 的输出位于：{os.path.join(OUTPUT_DIR, f'加权方案_{ws}')}")
    print("=" * 140)


if __name__ == "__main__":
    log_path, log_file, original_stdout, original_stderr = setup_logging(OUTPUT_DIR)
    try:
        main()
        print(f"\n日志文件已保存：{log_path}")
    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        log_file.close()