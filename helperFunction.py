import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

def get_column_types(df):
    numerical_cols = df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=np.number).columns.tolist()

    # Remove targets from feature lists
    if "Target_severity_score" in numerical_cols:
        numerical_cols.remove("Target_severity_score")
    if "Cancer_type" in categorical_cols:
        categorical_cols.remove("Cancer_type")

    print(f"Numerical Features ({len(numerical_cols)}):")
    for i, col in enumerate(numerical_cols, 1):
        print(f"  {i}. {col}")

    print(f"\nCategorical Features ({len(categorical_cols)}):")
    for i, col in enumerate(categorical_cols, 1):
        print(f"  {i}. {col}")

###############################################################################
def unique_summary(df, max_display=15, type=None):
    summary = []

    numerical_cols = df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    for col in df.columns:
        unique_vals = df[col].dropna().unique()
        n_unique = len(unique_vals)
        counts = df[col].value_counts(dropna=True)

        if col in numerical_cols:
            col_type = "Numerical"
        elif col in categorical_cols:
            col_type = "Categorical"
        else:
            col_type = "Other"

        if type == "n" and col_type != "Numerical":
            continue
        if type == "c" and col_type != "Categorical":
            continue

        if n_unique > max_display:
            values_str = (
                ", ".join(
                    [f"{val}({counts[val]})" for val in counts.index[:max_display]]
                )
                + ", ...... (and more)"
            )
        else:
            values_str = ", ".join([f"{val}({counts[val]})" for val in counts.index])

        summary.append(
            {
                "Column": col,
                "Type": col_type,
                "Unique_Count": n_unique,
                "Values": values_str,
            }
        )

    summary_df = pd.DataFrame(
        summary, columns=["Column", "Type", "Unique_Count", "Values"]
    )

    def color_type(val):
        if val == "Numerical":
            return "color: #80ff80; background-color: #111;"
        elif val == "Categorical":
            return "color: #4db8ff; background-color: #111;"
        else:
            return ""

    styled = summary_df.style.applymap(color_type, subset=["Type"]).set_properties(
        **{
            "background-color": "#111",
            "color": "#ddd",
            "border-color": "#444",
            "border-width": "1px",
            "border-style": "solid",
            "font-family": "monospace",
        }
    )

    if type == "n":
        return styled, numerical_cols
    elif type == "c":
        return styled, categorical_cols
    else:
        return styled, numerical_cols, categorical_cols

###############################################################################
def corr_matrix(
    df,
    targets=None,
    thr=0.3,
    width=1200,
    height=None,
    show=True,
    filter=False,
    filter_threshold=0.8,
):
    """
    Comprehensive correlation analyzer and visualizer.

    - Displays target and feature correlations.
    - Optionally filters out highly correlated features.
    - Visualizes correlation heatmap in dark mode (Plotly).

    Parameters
    ----------
    df               : pd.DataFrame          → Input DataFrame.
    targets          : str or list, optional → Target column(s) to analyze correlation with.
    thr              : float, default=0.3    → Threshold for displaying strong correlations.
    width            : int, default=1200     → Width of the heatmap figure.
    height           : int, optional         → Height of the heatmap (auto-calculated if None).
    show             : bool, default=True    → Whether to display the heatmap.
    filter           : bool, default=False   → If True, remove highly correlated features (>|filter_threshold|).
    filter_threshold : float, default=0.8    → Threshold for correlation filtering when `filter=True`.

    Returns
    -------
    results : dict
        {
            "summary_df"  : pd.DataFrame,
            "corr_matrix" : pd.DataFrame,
            "filtered_df" : pd.DataFrame or None
        }
    """

    # Handle targets input
    if targets is None:
        targets = []
    elif isinstance(targets, str):
        targets = [targets]

    # Select numerical columns
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    corr_matrix = df[num_cols].corr()
    results = {}
    rows = []

    print("-" * 80)
    print(f" Strong Correlations (|r| ≥ {thr}) ")
    print("-" * 80)

    # --- Target correlations ---
    if targets:
        for target in targets:
            if target in corr_matrix.columns:
                target_corr = corr_matrix[target].drop(target).dropna()
                strong_target_corr = target_corr[abs(target_corr) >= thr]
                if not strong_target_corr.empty:
                    print(f"🔹 Target: {target}")
                    for feat, val in strong_target_corr.items():
                        rows.append(["Feature ←→ Target", feat, target, val])
                        print(f"{feat:<30} ←→ {target:<25} : {val:.3f}")
                    print("-" * 30)
    else:
        print("No targets provided for target-feature correlation analysis.")

    # --- Feature-to-feature correlations ---
    high_corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i + 1, len(corr_matrix.columns)):
            col1, col2 = corr_matrix.columns[i], corr_matrix.columns[j]
            if col1 in targets or col2 in targets:
                continue
            val = corr_matrix.iloc[i, j]
            if abs(val) >= thr:
                rows.append(["Feature ←→ Feature", col1, col2, val])
                high_corr_pairs.append((col1, col2, val))

    if high_corr_pairs:
        print("🔹 Feature ←→ Feature:")
        for col1, col2, val in sorted(
            high_corr_pairs, key=lambda x: abs(x[2]), reverse=True
        ):
            print(f"{col1:<30} ←→ {col2:<30} : {val:.3f}")
    else:
        print("No strong feature-feature correlations found.")

    # --- Create summary dataframe ---
    summary_df = pd.DataFrame(
        rows, columns=["Type", "Feature 1", "Feature 2", "Correlation"]
    )
    results["summary_df"] = summary_df
    results["corr_matrix"] = corr_matrix

    # --- Optional filtering ---
    if filter:
        print("\n[INFO] Running correlation filter ...")
        feature_cols = [c for c in num_cols if c not in targets]
        corr_abs = df[feature_cols].corr().abs()
        upper = corr_abs.where(np.triu(np.ones(corr_abs.shape), k=1).astype(bool))
        to_drop = [col for col in upper.columns if any(upper[col] > filter_threshold)]
        df_filtered = df.drop(columns=to_drop, errors="ignore")

        print(f"[INFO] Dropped {len(to_drop)} highly correlated features: {to_drop}")
        print(f"[INFO] New shape: {df_filtered.shape}")
        results["filtered_df"] = df_filtered
    else:
        results["filtered_df"] = None

    # --- Visualization ---
    if show:
        n = len(num_cols)
        if height is None:
            height = max(600, int(22 * n))
        fig = px.imshow(
            corr_matrix,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
            width=width,
            height=height,
        )
        fig.update_layout(
            title=dict(
                text="Feature Correlation Matrix",
                font=dict(size=22, color="white"),
                x=0.5,
                xanchor="center",
            ),
            paper_bgcolor="#111111",
            plot_bgcolor="#111111",
            font=dict(color="white"),
            coloraxis_colorbar=dict(
                title="Correlation",
                tickfont=dict(color="white"),
                titlefont=dict(color="white"),
            ),
        )
        fig.update_xaxes(tickangle=-90)
        fig.show()
    return results
