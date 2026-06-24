import os
import math
import itertools
import warnings
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.feature_selection import RFECV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error


# =========================================================
# 基本参数设置
# =========================================================
DATA_FILE = "D:/ML_AZIBs/data_f.xlsx"
TARGET_COL = "bind_energy"
EXCLUDE_COLS = ["NO", "name"]

TEST_SIZE = 0.3
RANDOM_STATE = 50
DESIRED_BINS = 5
CV_SPLITS = 5

PEARSON_THRESHOLD = 0.7
PRINT_EVERY_N_COMBOS = 100

OUTPUT_DIR = "full_scheme_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# matplotlib 中文显示（如果服务器没有中文字体，图片标题可能显示不完整，但不影响程序运行）
plt.rcParams["font.sans-serif"] = ["SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# =========================================================
# 构建随机森林模型
# =========================================================
def build_rf_model():
    return RandomForestRegressor(
        random_state=RANDOM_STATE,
        n_jobs=-1
    )


# =========================================================
# 对连续型 y 做分箱，用于“近似分层”
# =========================================================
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

        except Exception as e:
            warnings.warn(f"分箱 q={q} 失败：{e}")

    return None, None, None


# =========================================================
# 绘制相关性热图
# =========================================================
def plot_correlation_heatmap(df_features, title, output_path):
    if df_features.shape[1] == 0:
        warnings.warn(f"{title}：没有可绘制的特征。")
        return

    corr = df_features.corr()

    n = corr.shape[0]
    fig_size = max(8, n * 0.45)

    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="coolwarm")

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))

    ax.set_xticklabels(corr.columns, rotation=90, fontsize=8)
    ax.set_yticklabels(corr.index, fontsize=8)

    ax.set_title(title, fontsize=12)

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel("Pearson r", rotation=270, labelpad=15)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =========================================================
# Pearson 去冗余（在整个数据集上执行）
# 规则：对于任意两个特征，如果 |r| > threshold，
# 则保留与目标变量 y 的绝对相关性更高的那个特征
# =========================================================
def pearson_filter(X, y, threshold=0.7):
    print("\n" + "=" * 100)
    print("步骤 1：在全数据集上进行 Pearson 去冗余")
    print("=" * 100)
    print(f"Pearson 阈值: {threshold}")

    corr_matrix = X.corr().abs()

    target_corr = {}
    for col in X.columns:
        try:
            c = X[col].corr(y)
            target_corr[col] = abs(c) if pd.notna(c) else -np.inf
        except Exception as e:
            warnings.warn(f"特征 {col} 与目标变量计算相关系数失败：{e}")
            target_corr[col] = -np.inf

    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

    to_drop = set()
    high_corr_pairs = []

    for col in upper_tri.columns:
        high_corr_features = upper_tri.index[upper_tri[col] > threshold].tolist()

        for feat in high_corr_features:
            if feat in to_drop or col in to_drop:
                continue

            pair_corr = upper_tri.loc[feat, col]
            high_corr_pairs.append({
                "feature_1": feat,
                "feature_2": col,
                "abs_corr": pair_corr,
                "target_corr_feature_1": target_corr.get(feat, np.nan),
                "target_corr_feature_2": target_corr.get(col, np.nan)
            })

            if target_corr[col] >= target_corr[feat]:
                to_drop.add(feat)
            else:
                to_drop.add(col)

    kept_features = [col for col in X.columns if col not in to_drop]
    X_filtered = X[kept_features].copy()

    print(f"全数据集进入 Pearson 前特征数: {X.shape[1]}")
    print(f"检测到高相关特征对数量: {len(high_corr_pairs)}")

    if len(high_corr_pairs) > 0:
        print("\n高相关特征对（最多显示前 20 对）：")
        for i, row in enumerate(high_corr_pairs[:20], 1):
            print(
                f"  {i:2d}. {row['feature_1']}  <->  {row['feature_2']}   "
                f"|r| = {row['abs_corr']:.4f}"
            )

    print(f"\n被删除特征数: {len(to_drop)}")
    if len(to_drop) > 0:
        print("被删除的特征：")
        for feat in sorted(to_drop):
            print(f"  - {feat}")

    print(f"\nPearson 去冗余后剩余特征数: {len(kept_features)}")
    print("保留的特征：")
    for feat in kept_features:
        print(f"  - {feat}")

    high_corr_pairs_df = pd.DataFrame(high_corr_pairs)
    dropped_features_df = pd.DataFrame({"dropped_feature": sorted(list(to_drop))})
    kept_features_df = pd.DataFrame({"kept_feature": kept_features})

    return X_filtered, kept_features, high_corr_pairs_df, dropped_features_df, kept_features_df


# =========================================================
# 构造训练集内部“近似分层”的交叉验证切分
# =========================================================
def make_stratified_cv_splits(X_train, y_train, desired_bins=5, n_splits=5):
    print("\n" + "=" * 100)
    print("步骤 4：构造训练集内部的近似分层交叉验证切分")
    print("=" * 100)

    y_binned_cv, bins_used, bin_counts = make_binned_labels(
        y_train,
        desired_bins=desired_bins,
        min_count_per_bin=n_splits
    )

    if y_binned_cv is None:
        raise ValueError("训练集无法构造近似分层交叉验证，请减少分箱数或减少折数。")

    print(f"训练集内部交叉验证实际使用分箱数: {bins_used}")
    print(f"各分箱样本数: {bin_counts}")
    print(f"交叉验证折数: {n_splits}")

    skf = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    cv_splits = list(skf.split(X_train, y_binned_cv))
    print("近似分层交叉验证切分已生成。")

    return cv_splits, y_binned_cv, bins_used, bin_counts


# =========================================================
# 运行 RFECV
# =========================================================
def run_rfecv_for_scheme(X_train, y_train, cv_splits, scheme_name):
    print("\n" + "=" * 100)
    print(f"步骤 5：运行 RFECV | 方案 = {scheme_name}")
    print("=" * 100)

    selector = RFECV(
        estimator=build_rf_model(),
        step=1,
        cv=cv_splits,
        scoring="r2",
        min_features_to_select=1,
        n_jobs=-1
    )

    selector.fit(X_train, y_train)
    selected_features = list(X_train.columns[selector.support_])

    ranking_df = pd.DataFrame({
        "feature": X_train.columns,
        "selected": selector.support_,
        "ranking": selector.ranking_
    }).sort_values(
        by=["selected", "ranking", "feature"],
        ascending=[False, True, True]
    ).reset_index(drop=True)

    if hasattr(selector, "cv_results_"):
        mean_scores = selector.cv_results_["mean_test_score"]
        std_scores = selector.cv_results_["std_test_score"]

        if "n_features" in selector.cv_results_:
            feature_counts = selector.cv_results_["n_features"]
        else:
            feature_counts = list(range(1, len(mean_scores) + 1))

        score_df = pd.DataFrame({
            "num_features": feature_counts,
            "cv_r2_mean": mean_scores,
            "cv_r2_std": std_scores
        }).sort_values("num_features").reset_index(drop=True)

    else:
        grid_scores = selector.grid_scores_
        score_df = pd.DataFrame({
            "num_features": list(range(1, len(grid_scores) + 1)),
            "cv_r2_mean": grid_scores,
            "cv_r2_std": np.nan
        })

    best_cv_r2 = score_df["cv_r2_mean"].max()

    print(f"该方案进入 RFECV 的特征数: {X_train.shape[1]}")
    print(f"RFECV 最终选择的特征数: {len(selected_features)}")
    print("RFECV 选择的最终特征：")
    for feat in selected_features:
        print(f"  - {feat}")

    print("\nRFECV：不同特征数下的平均 CV R2")
    print(score_df.to_string(index=False))

    return selected_features, ranking_df, score_df, best_cv_r2


# =========================================================
# 评估一个特征组合（训练集内部共享 CV）
# =========================================================
def evaluate_feature_subset(X_train, y_train, feature_subset, cv_splits):
    X_sub = X_train[list(feature_subset)].copy()

    train_r2_scores = []
    train_rmse_scores = []
    cv_r2_scores = []
    cv_rmse_scores = []

    for train_idx, val_idx in cv_splits:
        X_tr = X_sub.iloc[train_idx]
        X_val = X_sub.iloc[val_idx]
        y_tr = y_train.iloc[train_idx]
        y_val = y_train.iloc[val_idx]

        model = build_rf_model()
        model.fit(X_tr, y_tr)

        y_tr_pred = model.predict(X_tr)
        y_val_pred = model.predict(X_val)

        train_r2_scores.append(r2_score(y_tr, y_tr_pred))
        train_rmse_scores.append(np.sqrt(mean_squared_error(y_tr, y_tr_pred)))

        cv_r2_scores.append(r2_score(y_val, y_val_pred))
        cv_rmse_scores.append(np.sqrt(mean_squared_error(y_val, y_val_pred)))

    return {
        "num_features": len(feature_subset),
        "features": ", ".join(feature_subset),

        "train_cv_r2_mean": np.mean(train_r2_scores),
        "train_cv_r2_std": np.std(train_r2_scores),
        "train_cv_rmse_mean": np.mean(train_rmse_scores),
        "train_cv_rmse_std": np.std(train_rmse_scores),

        "cv_r2_mean": np.mean(cv_r2_scores),
        "cv_r2_std": np.std(cv_r2_scores),
        "cv_rmse_mean": np.mean(cv_rmse_scores),
        "cv_rmse_std": np.std(cv_rmse_scores),
    }


# =========================================================
# 运行全组合搜索（仅对 A 方案）
# =========================================================
def run_exhaustive_for_scheme(X_train, y_train, cv_splits, scheme_name):
    print("\n" + "=" * 100)
    print(f"步骤 6：运行全组合搜索 | 方案 = {scheme_name}")
    print("=" * 100)

    feature_names = list(X_train.columns)
    n_features = len(feature_names)
    total_combinations = (2 ** n_features) - 1

    print(f"该方案特征池大小: {n_features}")
    print(f"需要遍历的总组合数: {total_combinations}")

    if total_combinations > 50000:
        warnings.warn(f"{scheme_name}：组合数超过 50000，运行时间可能较长。")
    if total_combinations > 200000:
        warnings.warn(f"{scheme_name}：组合数超过 200000，运行时间可能非常长。")

    combo_results = []
    combo_counter = 0

    for k in range(1, n_features + 1):
        num_k = math.comb(n_features, k)
        print(f"\n当前正在遍历 {k} 个特征的组合，共 {num_k} 个...")

        for subset in itertools.combinations(feature_names, k):
            combo_counter += 1

            result = evaluate_feature_subset(
                X_train=X_train,
                y_train=y_train,
                feature_subset=subset,
                cv_splits=cv_splits
            )
            combo_results.append(result)

            if combo_counter % PRINT_EVERY_N_COMBOS == 0 or combo_counter == total_combinations:
                print(f"  进度：{combo_counter} / {total_combinations}")

    combo_results_df = pd.DataFrame(combo_results).sort_values(
        by=["cv_r2_mean", "cv_rmse_mean", "num_features"],
        ascending=[False, True, True]
    ).reset_index(drop=True)

    best_row = combo_results_df.iloc[0]
    best_features = [x.strip() for x in best_row["features"].split(",")]

    best_by_feature_count_df = (
        combo_results_df
        .sort_values(by=["num_features", "cv_r2_mean", "cv_rmse_mean"],
                     ascending=[True, False, True])
        .groupby("num_features", as_index=False)
        .first()
        .sort_values("num_features")
        .reset_index(drop=True)
    )

    print("\n按训练集内部 CV 排序后的前 20 个组合：")
    print(combo_results_df.head(20).to_string(index=False))

    print("\n全组合搜索得到的最佳组合：")
    print(f"  特征数: {best_row['num_features']}")
    print(f"  特征: {best_row['features']}")
    print(f"  平均 CV R2: {best_row['cv_r2_mean']:.4f}")
    print(f"  平均 CV RMSE: {best_row['cv_rmse_mean']:.6f}")

    return combo_results_df, best_by_feature_count_df, best_features, best_row


# =========================================================
# 在测试集上评估最终方案
# =========================================================
def evaluate_on_test(X_train, y_train, X_test, y_test, feature_subset, label_name, scheme_name):
    X_train_sub = X_train[list(feature_subset)].copy()
    X_test_sub = X_test[list(feature_subset)].copy()

    model = build_rf_model()
    model.fit(X_train_sub, y_train)

    y_train_pred = model.predict(X_train_sub)
    y_test_pred = model.predict(X_test_sub)

    train_r2 = r2_score(y_train, y_train_pred)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))

    test_r2 = r2_score(y_test, y_test_pred)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))

    pred_df = pd.DataFrame({
        "scheme": scheme_name,
        "label": label_name,
        "set": ["train"] * len(y_train) + ["test"] * len(y_test),
        "true_value": np.concatenate([y_train.values, y_test.values]),
        "pred_value": np.concatenate([y_train_pred, y_test_pred])
    })

    result = {
        "scheme": scheme_name,
        "method": label_name,
        "num_features": len(feature_subset),
        "selected_features": ", ".join(feature_subset),
        "train_r2": train_r2,
        "train_rmse": train_rmse,
        "test_r2": test_r2,
        "test_rmse": test_rmse
    }

    return result, pred_df


# =========================================================
# 主程序
# =========================================================
def main():
    print("=" * 100)
    print("开始执行：全数据集 Pearson 去冗余 + 单方案 A (全部保留特征) + RFECV + 全组合搜索 + 测试集评估")
    print("=" * 100)

    # -----------------------------------------------------
    # 步骤 0：读取数据
    # -----------------------------------------------------
    print("\n步骤 0：读取数据")
    df = pd.read_excel(DATA_FILE)
    print(f"数据文件: {DATA_FILE}")
    print(f"数据维度: {df.shape[0]} 行 × {df.shape[1]} 列")

    exclude_cols = [TARGET_COL] + [c for c in EXCLUDE_COLS if c in df.columns]
    feature_cols = [c for c in df.columns if c not in exclude_cols]

    X_raw = df[feature_cols].copy()
    y = df[TARGET_COL].copy()

    print(f"目标变量列: {TARGET_COL}")
    print(f"原始特征数: {len(feature_cols)}")
    print("原始特征列表：")
    for feat in feature_cols:
        print(f"  - {feat}")

    # -----------------------------------------------------
    # 步骤 1：在全数据集上执行 Pearson 去冗余
    # -----------------------------------------------------
    X_filtered, kept_features, high_corr_pairs_df, dropped_features_df, kept_features_df = pearson_filter(
        X_raw,
        y,
        threshold=PEARSON_THRESHOLD
    )

    # -----------------------------------------------------
    # 步骤 2：输出 Pearson 前后的相关性热图（基于全数据集）
    # -----------------------------------------------------
    print("\n" + "=" * 100)
    print("步骤 2：输出 Pearson 前后的相关性热图（全数据集）")
    print("=" * 100)

    heatmap_before_path = os.path.join(OUTPUT_DIR, "pearson_heatmap_before.png")
    heatmap_after_path = os.path.join(OUTPUT_DIR, "pearson_heatmap_after.png")

    plot_correlation_heatmap(
        X_raw,
        title="Pearson去冗余前（全数据集特征相关性热图）",
        output_path=heatmap_before_path
    )
    plot_correlation_heatmap(
        X_filtered,
        title="Pearson去冗余后（全数据集特征相关性热图）",
        output_path=heatmap_after_path
    )

    print(f"已保存热图：{heatmap_before_path}")
    print(f"已保存热图：{heatmap_after_path}")

    # 保存 Pearson 中间结果
    high_corr_pairs_df.to_csv(
        os.path.join(OUTPUT_DIR, "pearson_high_corr_pairs.csv"),
        index=False,
        encoding="utf-8-sig"
    )
    dropped_features_df.to_csv(
        os.path.join(OUTPUT_DIR, "pearson_dropped_features.csv"),
        index=False,
        encoding="utf-8-sig"
    )
    kept_features_df.to_csv(
        os.path.join(OUTPUT_DIR, "pearson_kept_features.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    # -----------------------------------------------------
    # 步骤 3：训练集 / 测试集划分（基于保留的特征）
    # -----------------------------------------------------
    print("\n" + "=" * 100)
    print("步骤 3：划分训练集和测试集（近似分层抽样）")
    print("=" * 100)

    y_binned_split, bins_used_split, bin_counts_split = make_binned_labels(
        y,
        desired_bins=DESIRED_BINS,
        min_count_per_bin=2
    )

    if y_binned_split is None:
        raise ValueError("无法完成分层抽样，请检查样本量或目标变量分布。")

    print(f"train/test 划分使用的实际分箱数: {bins_used_split}")
    print(f"各分箱样本数: {bin_counts_split}")
    print(f"测试集比例: {TEST_SIZE}")
    print(f"随机种子: {RANDOM_STATE}")

    X_train, X_test, y_train, y_test = train_test_split(
        X_filtered,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_binned_split
    )

    print(f"训练集样本数: {X_train.shape[0]}")
    print(f"测试集样本数: {X_test.shape[0]}")

    train_bins = pd.Series(y_binned_split.loc[X_train.index]).value_counts().sort_index().to_dict()
    test_bins = pd.Series(y_binned_split.loc[X_test.index]).value_counts().sort_index().to_dict()
    print(f"训练集各分箱样本数: {train_bins}")
    print(f"测试集各分箱样本数: {test_bins}")

    # -----------------------------------------------------
    # 步骤 4：构造训练集内部近似分层 CV 切分
    # -----------------------------------------------------
    cv_splits, y_binned_cv, bins_used_cv, bin_counts_cv = make_stratified_cv_splits(
        X_train,
        y_train,
        desired_bins=DESIRED_BINS,
        n_splits=CV_SPLITS
    )

    # -----------------------------------------------------
    # 步骤 5-6：对 A 方案分别运行 RFECV 和全组合搜索
    # -----------------------------------------------------
    scheme_name = "A_all_pearson"

    # ----- RFECV -----
    rfecv_selected_features, ranking_df, rfecv_scores_df, rfecv_best_cv_r2 = run_rfecv_for_scheme(
        X_train=X_train,
        y_train=y_train,
        cv_splits=cv_splits,
        scheme_name=scheme_name
    )

    rfecv_eval, rfecv_pred_df = evaluate_on_test(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        feature_subset=rfecv_selected_features,
        label_name="RFECV",
        scheme_name=scheme_name
    )
    rfecv_eval["cv_r2_mean"] = rfecv_best_cv_r2

    ranking_df.to_csv(
        os.path.join(OUTPUT_DIR, f"{scheme_name}_rfecv_feature_ranking.csv"),
        index=False,
        encoding="utf-8-sig"
    )
    rfecv_scores_df.to_csv(
        os.path.join(OUTPUT_DIR, f"{scheme_name}_rfecv_cv_scores.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    # ----- 全组合搜索 -----
    combo_results_df, best_by_feature_count_df, exhaustive_best_features, exhaustive_best_row = run_exhaustive_for_scheme(
        X_train=X_train,
        y_train=y_train,
        cv_splits=cv_splits,
        scheme_name=scheme_name
    )

    exhaustive_eval, exhaustive_pred_df = evaluate_on_test(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        feature_subset=exhaustive_best_features,
        label_name="ExhaustiveBest",
        scheme_name=scheme_name
    )
    exhaustive_eval["cv_r2_mean"] = exhaustive_best_row["cv_r2_mean"]

    combo_results_df.to_csv(
        os.path.join(OUTPUT_DIR, f"{scheme_name}_all_combinations_cv_results.csv"),
        index=False,
        encoding="utf-8-sig"
    )
    combo_results_df.head(100).to_csv(
        os.path.join(OUTPUT_DIR, f"{scheme_name}_top100_combinations_cv_results.csv"),
        index=False,
        encoding="utf-8-sig"
    )
    best_by_feature_count_df.to_csv(
        os.path.join(OUTPUT_DIR, f"{scheme_name}_best_by_feature_count.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    # -----------------------------------------------------
    # 步骤 7：全局最终对比（仅 A 方案的两个子方法）
    # -----------------------------------------------------
    print("\n" + "=" * 100)
    print("步骤 7：全局最终对比")
    print("=" * 100)

    final_compare_df = pd.DataFrame([rfecv_eval, exhaustive_eval]).sort_values(
        by=["test_r2", "cv_r2_mean", "test_rmse"],
        ascending=[False, False, True]
    ).reset_index(drop=True)

    all_predictions_df = pd.concat([rfecv_pred_df, exhaustive_pred_df], ignore_index=True)

    print("最终测试集对比表：")
    print(final_compare_df.to_string(index=False))

    # -----------------------------------------------------
    # 步骤 8：保存所有结果
    # -----------------------------------------------------
    print("\n" + "=" * 100)
    print("步骤 8：保存所有结果文件")
    print("=" * 100)

    final_compare_df.to_csv(
        os.path.join(OUTPUT_DIR, "final_test_comparison.csv"),
        index=False,
        encoding="utf-8-sig"
    )
    all_predictions_df.to_csv(
        os.path.join(OUTPUT_DIR, "all_predictions.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    workflow_info_df = pd.DataFrame([{
        "data_file": DATA_FILE,
        "target_col": TARGET_COL,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "desired_bins": DESIRED_BINS,
        "cv_splits": CV_SPLITS,
        "pearson_threshold": PEARSON_THRESHOLD,
        "rf_note": "default_parameters_except_random_state_and_n_jobs",
        "pearson_performed_on": "full_dataset"
    }])
    workflow_info_df.to_csv(
        os.path.join(OUTPUT_DIR, "workflow_info.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    print("已保存的文件：")
    print(f"  - {os.path.join(OUTPUT_DIR, 'pearson_high_corr_pairs.csv')}")
    print(f"  - {os.path.join(OUTPUT_DIR, 'pearson_dropped_features.csv')}")
    print(f"  - {os.path.join(OUTPUT_DIR, 'pearson_kept_features.csv')}")
    print(f"  - {os.path.join(OUTPUT_DIR, 'pearson_heatmap_before.png')}")
    print(f"  - {os.path.join(OUTPUT_DIR, 'pearson_heatmap_after.png')}")
    print(f"  - {os.path.join(OUTPUT_DIR, f'{scheme_name}_rfecv_feature_ranking.csv')}")
    print(f"  - {os.path.join(OUTPUT_DIR, f'{scheme_name}_rfecv_cv_scores.csv')}")
    print(f"  - {os.path.join(OUTPUT_DIR, f'{scheme_name}_all_combinations_cv_results.csv')}")
    print(f"  - {os.path.join(OUTPUT_DIR, f'{scheme_name}_top100_combinations_cv_results.csv')}")
    print(f"  - {os.path.join(OUTPUT_DIR, f'{scheme_name}_best_by_feature_count.csv')}")
    print(f"  - {os.path.join(OUTPUT_DIR, 'final_test_comparison.csv')}")
    print(f"  - {os.path.join(OUTPUT_DIR, 'all_predictions.csv')}")
    print(f"  - {os.path.join(OUTPUT_DIR, 'workflow_info.csv')}")

    print("\n全部流程结束。")


if __name__ == "__main__":
    main()