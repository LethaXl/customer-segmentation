"""Cluster wholesale customers by annual spending and compare partition stability."""

from itertools import combinations
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
FEATURES = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]
CATEGORIES = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents\n& paper", "Delicatessen"]
SEGMENTS = ["Fresh and Frozen-oriented", "Grocery and household-oriented"]
COLORS = ["#006B82", "#B74A18"]
SEED, TRIALS = 42, 20
EPS_VALUES = (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6, 1.8, 2.1)
PRIMARY = "K-Means k=2"
EXPLORATORY = ["K-Means k=3", "Ward k=3", "DBSCAN"]


def load_data():
    data = pd.read_csv(ROOT / "Wholesale customers data.csv")
    required = set(FEATURES + ["Channel", "Region"])
    if not required.issubset(data.columns) or len(data) != 440:
        raise ValueError("Expected the 440-row Wholesale Customers dataset with all eight columns.")
    missing = data.isna().sum().sum()
    if missing or not data.Channel.isin([1, 2]).all() or not data.Region.isin([1, 2, 3]).all():
        raise ValueError("Check missing values and Channel or Region codes.")
    spending = data[FEATURES].apply(pd.to_numeric)
    if not np.isfinite(spending).all().all() or (spending < 0).any().any():
        raise ValueError("Spending must be finite and nonnegative.")

    logged = np.log1p(spending)
    stats = spending.describe().T
    low, high = stats["25%"], stats["75%"]
    margin = 1.5 * (high - low)
    flags = (spending < low - margin) | (spending > high + margin)
    stats["outliers"] = flags.sum()
    stats["missing"] = spending.isna().sum()
    stats["skew_raw"] = spending.skew()
    stats["skew_log1p"] = logged.skew()
    stats.to_csv(RESULTS / "dataset_summary.csv", index_label="feature")
    data["iqr_flag"] = flags.any(axis=1)
    data["duplicate"] = data.duplicated()
    print(f"{len(data)} customers, {missing} missing values, {data.duplicate.sum()} duplicates, "
          f"{data.iqr_flag.sum()} with IQR flags. All retained.")
    return data, spending, logged


def kmeans(k, seed=SEED):
    return KMeans(n_clusters=k, random_state=seed, n_init=10)


def cluster_counts(labels):
    sizes = np.bincount(labels[labels != -1]).tolist()
    noise = int((labels == -1).sum())
    return dict(clusters=len(sizes), sizes=sizes, noise_count=noise, noise_pct=100 * noise / len(labels),
                covered=len(labels) - noise, coverage_pct=100 * (len(labels) - noise) / len(labels))


def score(values, labels):
    # Noise is excluded only from internal scores. Leave invalid scores blank.
    counts = cluster_counts(labels)
    if 2 <= counts["clusters"] < counts["covered"]:
        if counts["noise_count"]:
            keep = labels != -1
            values, labels = values[keep], labels[keep]
        counts["silhouette"] = silhouette_score(values, labels)
        counts["davies_bouldin"] = davies_bouldin_score(values, labels)
    return counts


def evaluate(scaled, raw_scaled):
    rows, assignments = [], {}
    for name in ("K-Means", "Ward"):
        for method, values, ks in [("Log1p", scaled, range(2, 11)), ("Raw", raw_scaled, [3])]:
            for k in ks:
                model = kmeans(k) if name == "K-Means" else AgglomerativeClustering(k, linkage="ward")
                labels = model.fit_predict(values)
                key = f"{name} k={k}"
                role = "primary" if key == PRIMARY else "comparison"
                rows.append(dict(model=name, method=method, k=k, role=role,
                                 sse=getattr(model, "inertia_", None), **score(values, labels)))
                if method == "Log1p" and k in (2, 3):
                    assignments[key] = labels

    # Among valid DBSCAN partitions maximize coverage, then silhouette.
    best = None
    best_rank = (-1, -1)
    for m in (5, 8, 12):
        for eps in EPS_VALUES:
            labels = DBSCAN(eps=eps, min_samples=m).fit_predict(scaled)
            row = dict(model="DBSCAN", method="Log1p", eps=eps, min_samples=m,
                       role="search", **score(scaled, labels))
            rows.append(row)
            if "silhouette" not in row:
                continue
            rank = row["covered"], row["silhouette"]
            if rank > best_rank:
                best_rank = rank
                best = row
                assignments["DBSCAN"] = labels
    if best is None:
        raise ValueError("No DBSCAN fit supports internal scoring.")
    best["role"] = "selected DBSCAN"
    evaluation = pd.DataFrame(rows).astype({"k": "Int64", "min_samples": "Int64"})
    evaluation.to_csv(RESULTS / "cluster_evaluation.csv", index=False)
    return evaluation, assignments, DBSCAN(eps=best["eps"], min_samples=best["min_samples"])


def agreement(assignments, channel):
    references = {name: assignments[name] for name in EXPLORATORY}
    references["Channel"] = channel.to_numpy()
    rows = []
    for left, right in combinations(references, 2):
        masks = {"full": np.ones(len(channel), dtype=bool)}
        if "DBSCAN" in (left, right):
            masks["non_noise"] = assignments["DBSCAN"] != -1
        for scope, mask in masks.items():
            ari = adjusted_rand_score(references[left][mask], references[right][mask])
            rows.append(dict(left=left, right=right, scope=scope, customers=mask.sum(), ari=ari))
    pd.DataFrame(rows).to_csv(RESULTS / "ari_comparisons.csv", index=False)


def stability(logged, scaled, assignments, dbscan):
    trials = []
    for seed in range(TRIALS):
        for k in (2, 3):
            name = f"K-Means k={k}"
            labels = kmeans(k, seed).fit_predict(scaled)
            trials.append(dict(test="seed", model=name, seed=seed, customers=len(labels),
                               ari=adjusted_rand_score(assignments[name], labels)))

    models = {PRIMARY: kmeans(2), "K-Means k=3": kmeans(3),
              "Ward k=3": AgglomerativeClustering(3, linkage="ward"), "DBSCAN": dbscan}
    rng = np.random.default_rng(SEED)
    size = round(len(logged) * .8)
    full = cluster_counts(assignments["DBSCAN"])
    for trial in range(1, TRIALS + 1):
        idx = np.sort(rng.choice(len(logged), size, replace=False))
        # The log is pointwise. Refit the scaler on each shared subsample.
        subset = StandardScaler().fit_transform(logged.iloc[idx])
        for name, model in models.items():
            labels = model.fit_predict(subset)
            reference = assignments[name][idx]
            row = dict(test="subsample", model=name, trial=trial, customers=size,
                       ari=adjusted_rand_score(reference, labels), **cluster_counts(labels))
            if name == "DBSCAN":
                shared = (labels != -1) & (reference != -1)
                row["cluster_change"] = row["clusters"] - full["clusters"]
                row["noise_change_pp"] = row["noise_pct"] - full["noise_pct"]
                row["shared_non_noise"] = shared.sum()
                row["shared_reference_clusters"] = np.unique(reference[shared]).size
                row["shared_trial_clusters"] = np.unique(labels[shared]).size
                if shared.sum() >= 2:
                    row["shared_non_noise_ari"] = adjusted_rand_score(reference[shared], labels[shared])
            trials.append(row)

    trials = pd.DataFrame(trials).astype({"seed": "Int64", "trial": "Int64"})
    trials.to_csv(RESULTS / "stability_trials.csv", index=False)
    summary = trials.groupby(["test", "model"]).ari.agg(["count", "min", "max", "mean", "std"])
    summary.to_csv(RESULTS / "stability_summary.csv")
    print(summary.round(4))
    return trials


def profiles(data, spending, assignments):
    totals = spending.sum(axis=1)
    overall = spending.median()
    medians = spending.groupby(assignments[PRIMARY]).median()
    # Name segments by their spending patterns rather than numeric label order.
    order = medians.Fresh.sort_values(ascending=False).index
    names = dict(zip(order, SEGMENTS))
    customers = data[["Channel", "Region", "iqr_flag", "duplicate"]].assign(
        total_annual_spending=totals, **assignments)
    customers["segment"] = customers[PRIMARY].map(names) + " customers"
    customers.index = pd.RangeIndex(1, len(data) + 1, name="customer_row")
    customers.to_csv(RESULTS / "customer_assignments.csv")

    summary, categories = [], []
    for model, labels in assignments.items():
        for cluster, group in spending.groupby(labels):
            amounts = totals.loc[group.index]
            row = dict(model=model, cluster=cluster, customers=len(group),
                       customer_pct=100 * len(group) / len(data), mean_annual_total=amounts.mean(),
                       median_annual_total=amounts.median(), spending_sum=amounts.sum(),
                       spending_share_pct=100 * amounts.sum() / totals.sum())
            if model == PRIMARY:
                row["segment"] = names[cluster] + " customers"
            if cluster == -1:
                row["segment"] = "Noise"
            for field, codes in [("Channel", (1, 2)), ("Region", (1, 2, 3))]:
                counts = data.loc[group.index, field].value_counts()
                for code in codes:
                    key = f"{field.lower()}_{code}"
                    row[key + "_count"] = counts.get(code, 0)
                    row[key + "_pct"] = 100 * row[key + "_count"] / len(group)
            summary.append(row)
            stats = group.agg(["mean", "median"]).T
            stats["relative_median"] = stats["median"] / overall
            categories.append(stats.rename_axis("category").reset_index().assign(model=model, cluster=cluster))

    summary = pd.DataFrame(summary)
    summary.to_csv(RESULTS / "segment_profiles.csv", index=False)
    pd.concat(categories).to_csv(RESULTS / "segment_spending.csv", index=False)
    primary = summary[summary.model == PRIMARY].set_index("cluster").loc[order]
    return primary, medians.loc[order] / overall


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


def plot_spending(spending, logged):
    fig, axes = plt.subplots(6, 2, figsize=(8, 9), layout="constrained")
    for i, feature in enumerate(FEATURES):
        for ax, values, color in zip(axes[i], [spending, logged], ["#536E85", COLORS[0]]):
            ax.hist(values[feature], bins=30, color=color, rwidth=.93)
            ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
            ax.xaxis.set_major_formatter("{x:,.0f}")
            ax.yaxis.set_major_locator(MaxNLocator(3, integer=True))
        axes[i, 0].set_ylabel(CATEGORIES[i], rotation=0, ha="right", va="center")
    axes[0, 0].set_title("Annual spending (monetary units)")
    axes[0, 1].set_title("Log spending, ln(1 + x)")
    fig.supylabel("Customer count", fontsize=10)
    save(fig, "spending_distributions")

    fig, ax = plt.subplots(figsize=(8, 5.4))
    sns.heatmap(spending.corr(), annot=True, fmt=".2f", cmap="vlag_r", vmin=-1, vmax=1,
                xticklabels=CATEGORIES, yticklabels=CATEGORIES, linewidths=1, ax=ax)
    ax.tick_params(labelrotation=0)
    for text in ax.texts:
        if abs(float(text.get_text())) < .8:
            text.set_color("black")
    ax.set_title("Pearson correlations of annual spending")
    save(fig, "correlation_heatmap")


def plot_evaluation(evaluation):
    baseline = evaluation[evaluation.model != "DBSCAN"]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.4), layout="constrained")
    for ax, field, title in zip(axes, ["silhouette", "davies_bouldin", "sse"],
                                ["Silhouette ↑", "Davies–Bouldin ↓", "K-Means inertia"]):
        for model, rows in baseline[baseline.method == "Log1p"].groupby("model"):
            if model == "Ward" and field == "sse":
                continue
            style = "o-" if model == "K-Means" else "s--"
            ax.plot(rows.k, rows[field], style, ms=4, label=model)
        ax.set(title=title, xlabel="Clusters (k)", xticks=range(2, 11))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_formatter("{x:,.0f}" if field == "sse" else "{x:.2f}")
    axes[0].legend(fontsize=9)
    save(fig, "cluster_count_evaluation")

    fig, ax = plt.subplots(figsize=(8, 3.2))
    rows = baseline[baseline.k == 3]
    for i, row in enumerate(rows.itertuples()):
        sizes = sorted(row.sizes, reverse=True)
        left = 0
        for size, color in zip(sizes, ["#48637B", "#ADC4D3", "#D18438"]):
            ax.barh(i, size, left=left, height=.58, color=color, linewidth=0)
            left += size
        ax.text(left + 7, i, " / ".join(map(str, sizes)), va="center", fontsize=9)
    ax.set_yticks(range(len(rows)), rows.model + " · " + rows.method)
    ax.set(title="Cluster sizes after standardization (exploratory k = 3)",
           xlabel="Customers, ordered by cluster size within each fit", xlim=(0, left))
    ax.invert_yaxis()
    ax.grid(False)
    save(fig, "preprocessing_comparison")


def plot_stability(trials):
    fig, axes = plt.subplots(2, 1, figsize=(8, 4.6), height_ratios=[1, 2], layout="constrained")
    for ax, (test, rows) in zip(axes, trials.groupby("test")):
        for i, (model, group) in enumerate(rows.groupby("model", sort=False)):
            color = COLORS[0] if model == PRIMARY else "#586C85"
            ax.scatter(group.ari, i + np.linspace(-.21, .21, len(group)), s=16, alpha=.65, color=color)
            ax.scatter(group.ari.mean(), i, s=50, color="black", marker="D", edgecolor="white")
        ax.set_yticks(range(rows.model.nunique()), rows.model.unique())
        ax.set_ylim(rows.model.nunique() - .5, -.5)
        ax.set_xlim(.25, 1.025)
        ax.set_title("20 random seeds" if test == "seed" else "20 subsamples of 80% (noise included)")
        ax.grid(False)
        ax.grid(axis="x")
    axes[1].set_xlabel("Adjusted Rand index vs. full fit (diamonds show means)")
    save(fig, "clustering_stability")


def plot_pca(scaled, assignments, order):
    pca = PCA(n_components=2, random_state=SEED)
    points = pca.fit_transform(scaled)
    ratios = pca.explained_variance_ratio_
    pd.DataFrame({"component": ["PC1", "PC2"], "explained_variance": pca.explained_variance_,
                  "explained_variance_ratio": ratios}).to_csv(RESULTS / "pca_explained_variance.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(9, 7.6), sharex=True, sharey=True, layout="constrained")
    for ax, name in zip(axes.flat, [PRIMARY, *EXPLORATORY]):
        labels = assignments[name]
        primary = name == PRIMARY
        groups = order if primary else np.unique(labels)
        palette = {
            PRIMARY: COLORS, "K-Means k=3": ["#506985", "#9362A1", "#AA791F"],
            "Ward k=3": ["#367458", "#6652A3", "#AB5437"], "DBSCAN": ["#375E7A", "#A3325F"],
        }[name]
        for i, label in enumerate(groups):
            subset = points[labels == label]
            noise = label == -1
            legend = SEGMENTS[i] if primary else f"{name[0]}{label}"
            marker = ["o", "^"][i] if primary else "o"
            ax.scatter(*subset.T, s=17, alpha=.8, marker="x" if noise else marker,
                       linewidths=.9 if noise else .25, edgecolors=None if noise else "white",
                       color="#454545" if noise else palette[i if primary else label],
                       label="Noise" if noise else legend)
        ax.set_title(("Primary · " if primary else "Exploratory · ") + name,
                     weight="bold" if primary else "normal")
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.10), ncol=1 if primary else 3,
                  fontsize=9, handlelength=1, columnspacing=1)
        ax.tick_params(labelbottom=True)
    fig.supxlabel(f"PC1 ({ratios[0]:.1%} variance)", fontsize=10)
    fig.supylabel(f"PC2 ({ratios[1]:.1%} variance)", fontsize=10)
    save(fig, "pca_comparison")


def plot_segments(summary, relative):
    fig, ax = plt.subplots(figsize=(8, 2.3))
    sns.heatmap(np.log2(relative), annot=relative, fmt=".2f", cmap="vlag_r", vmin=-2.5, vmax=2.5,
                xticklabels=CATEGORIES, yticklabels=[s.replace(" and ", " and\n") for s in SEGMENTS],
                linewidths=1, cbar=False, ax=ax)
    ax.set(title="Segment median / overall median (1 = parity)", ylabel="")
    for text in ax.texts:
        if .3 < float(text.get_text()) < 4:
            text.set_color("black")
    ax.tick_params(labelrotation=0)
    for tick, color in zip(ax.get_yticklabels(), COLORS):
        tick.set_color(color)
    save(fig, "primary_relative_spending")

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.7), sharey=True)
    for ax, fields, labels, title in [
        (axes[0], ["customer_pct", "spending_share_pct"], ["Customers", "Spending"], "Share of sample totals"),
        (axes[1], ["channel_1_pct", "channel_2_pct"], ["Horeca", "Retail"], "Channel within segment"),
    ]:
        for i, (_, row) in enumerate(summary.iterrows()):
            bars = ax.bar(np.arange(2) + (i - .5) * .38, row[fields], .36, color=COLORS[i], label=SEGMENTS[i])
            ax.bar_label(bars, fmt="%.1f%%", padding=2, fontsize=9)
        ax.set(title=title, xticks=[0, 1], xticklabels=labels, ylim=(0, 110))
    axes[0].set_ylabel("Share (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=10)
    fig.subplots_adjust(bottom=.22)
    save(fig, "primary_segment_composition")


def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    data, spending, logged = load_data()
    scaled = StandardScaler().fit_transform(logged)
    evaluation, assignments, dbscan = evaluate(scaled, StandardScaler().fit_transform(spending))
    agreement(assignments, data.Channel)
    trials = stability(logged, scaled, assignments, dbscan)
    summary, relative = profiles(data, spending, assignments)
    print(f"Recommended model: {PRIMARY}")
    print(summary[["segment", "customers", "spending_share_pct"]].round(2))

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1,
                  rc={"axes.spines.top": False, "axes.spines.right": False,
                      "axes.grid.axis": "y", "grid.color": "#E1E6EA", "axes.titlepad": 10,
                      "legend.frameon": False})
    plot_spending(spending, logged)
    plot_evaluation(evaluation)
    plot_stability(trials)
    plot_pca(scaled, assignments, summary.index)
    plot_segments(summary, relative)


if __name__ == "__main__":
    main()
