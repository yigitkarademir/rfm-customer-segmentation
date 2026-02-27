# ======================================================
# 1. Import Required Libraries
# ======================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import datetime as dt


# ======================================================
# 2. Load Dataset and Initial Exploration
# ======================================================
df = pd.read_csv("flo_data_20K.csv")
pd.set_option("display.max_columns", None)

print(df.head())
print(df.info())
print(df.describe())


# ======================================================
# 3. Combine Online and Offline Values
# ======================================================
df["order_num_total"] = (
    df["order_num_total_ever_online"] +
    df["order_num_total_ever_offline"]
)

df["customer_value_total"] = (
    df["customer_value_total_ever_online"] +
    df["customer_value_total_ever_offline"]
)

print(df[["order_num_total", "customer_value_total"]].head())


# ======================================================
# 4. Convert Date Variables
# ======================================================
date_cols = [
    "first_order_date",
    "last_order_date",
    "last_order_date_online",
    "last_order_date_offline"
]

for col in date_cols:
    df[col] = pd.to_datetime(df[col])

today_date = dt.datetime(2021, 6, 1)
print("Reference date:", today_date)


# ======================================================
# 5. Build RFM Table
# ======================================================
rfm = df.groupby("master_id").agg({
    "last_order_date": lambda x: (today_date - x.max()).days,
    "order_num_total": "sum",
    "customer_value_total": "sum"
})

rfm.columns = ["Recency", "Frequency", "Monetary"]

print(rfm.head())
print(rfm.describe().T)


# ======================================================
# 6. Outlier Inspection (Box Plots)
# ======================================================
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
sns.boxplot(y=rfm["Recency"])
plt.title("Recency Distribution")

plt.subplot(1, 3, 2)
sns.boxplot(y=rfm["Frequency"])
plt.title("Frequency Distribution")

plt.subplot(1, 3, 3)
sns.boxplot(y=rfm["Monetary"])
plt.title("Monetary Distribution")

plt.tight_layout()
plt.savefig("01_rfm_raw_boxplots.png", dpi=300)
plt.show()


# ======================================================
# 7. Outlier Capping (Winsorization)
# ======================================================
Q1_F, Q3_F = rfm["Frequency"].quantile([0.05, 0.95])
rfm.loc[rfm["Frequency"] < Q1_F, "Frequency"] = Q1_F
rfm.loc[rfm["Frequency"] > Q3_F, "Frequency"] = Q3_F

Q1_M, Q3_M = rfm["Monetary"].quantile([0.05, 0.95])
rfm.loc[rfm["Monetary"] < Q1_M, "Monetary"] = Q1_M
rfm.loc[rfm["Monetary"] > Q3_M, "Monetary"] = Q3_M

print(rfm.describe().T)


# ======================================================
# 8. Distribution and Skewness Check (Before Transformation)
# ======================================================
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
sns.histplot(rfm["Recency"], kde=True)
plt.title("Recency Distribution")

plt.subplot(1, 3, 2)
sns.histplot(rfm["Frequency"], kde=True)
plt.title("Frequency Distribution")

plt.subplot(1, 3, 3)
sns.histplot(rfm["Monetary"], kde=True)
plt.title("Monetary Distribution")

plt.tight_layout()
plt.savefig("02_rfm_pre_transform_distributions.png", dpi=300)
plt.show()

print("Skewness values (before transformation):")
print(rfm.skew())


# ======================================================
# 9. Skewness Reduction via Transformations
# Recency  → square root  (moderate right skew)
# Frequency → log1p       (strong right skew)
# Monetary  → log1p       (strong right skew)
# ======================================================
rfm_transformed = rfm.copy()

rfm_transformed["Recency"]   = np.sqrt(rfm_transformed["Recency"])
rfm_transformed["Frequency"] = np.log1p(rfm_transformed["Frequency"])
rfm_transformed["Monetary"]  = np.log1p(rfm_transformed["Monetary"])

print("Skewness values (after transformation):")
print(rfm_transformed.skew())

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
sns.histplot(rfm_transformed["Recency"], kde=True)
plt.title("Recency (Square-Root Transformation)")

plt.subplot(1, 3, 2)
sns.histplot(rfm_transformed["Frequency"], kde=True)
plt.title("Frequency (Log Transformation)")

plt.subplot(1, 3, 3)
sns.histplot(rfm_transformed["Monetary"], kde=True)
plt.title("Monetary (Log Transformation)")

plt.tight_layout()
plt.savefig("03_rfm_post_transform_distributions.png", dpi=300)
plt.show()


# ======================================================
# 10. Standardization (Required for K-Means)
# ======================================================
scaler = StandardScaler()
rfm_scaled = pd.DataFrame(
    scaler.fit_transform(rfm_transformed),
    columns=rfm_transformed.columns,
    index=rfm_transformed.index
)

print(rfm_scaled.describe().T)


# ======================================================
# 11. Elbow Method — Optimal Number of Clusters
# ======================================================
wcss = []

for k in range(2, 11):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(rfm_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(10, 6))
plt.plot(range(2, 11), wcss, marker="o")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.title("K-Means Elbow Method")
plt.grid(alpha=0.3)
plt.savefig("04_kmeans_elbow.png", dpi=300)
plt.show()


# ======================================================
# 12. K-Means Clustering (K = 4)
# ======================================================
k_final = 4
kmeans = KMeans(n_clusters=k_final, random_state=42, n_init=10)
clusters = kmeans.fit_predict(rfm_scaled)

rfm["Cluster"] = clusters + 1


# ======================================================
# 13. Silhouette Score
# ======================================================
sil_score = silhouette_score(rfm_scaled, clusters)
print(f"Silhouette Score (K={k_final}): {sil_score:.3f}")


# ======================================================
# 14. Cluster Summary
# ======================================================
cluster_summary = rfm.groupby("Cluster").agg({
    "Recency":   ["mean", "count"],
    "Frequency": "mean",
    "Monetary":  "mean"
}).round(2)

print(cluster_summary)


# ======================================================
# 15. Segment Naming
# ======================================================
segment_map = {
    1: "Champions (VIP)",
    2: "Lost Customers",
    3: "At-Risk Customers",
    4: "Active Customers"
}

rfm["Segment_Name"] = rfm["Cluster"].map(segment_map)

print("\nSegment assignments:")
print(rfm.groupby("Segment_Name")[["Recency", "Frequency", "Monetary"]].mean().round(2))


# ======================================================
# 16. 3D Segment Visualization
# ======================================================
rfm_scaled["Cluster"] = clusters + 1
rfm_scaled["Segment_Name"] = rfm_scaled["Cluster"].map(segment_map)

segment_colors = {
    "Champions (VIP)":    "#1F77B4",   # Blue
    "Active Customers":   "#2CA02C",   # Green
    "At-Risk Customers":  "#D62728",   # Red
    "Lost Customers":     "#7F7F7F"    # Grey
}

fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(111, projection="3d")

for segment, color in segment_colors.items():
    subset = rfm_scaled[rfm_scaled["Segment_Name"] == segment]
    ax.scatter(
        subset["Recency"],
        subset["Frequency"],
        subset["Monetary"],
        c=color,
        label=segment,
        s=35,
        alpha=0.6,
        edgecolors="white",
        linewidth=0.3
    )

ax.set_xlabel("Recency (scaled)")
ax.set_ylabel("Frequency (scaled)")
ax.set_zlabel("Monetary (scaled)")
ax.set_title("RFM K-Means Customer Segmentation (K=4)", pad=20)
ax.view_init(elev=20, azim=135)
ax.legend(bbox_to_anchor=(1.15, 0.9))

plt.tight_layout()
plt.savefig("05_rfm_kmeans_3D.png", dpi=300)
plt.show()


# ======================================================
# 17. Business Recommendations per Segment
# ======================================================
recommendations = {
    "Champions (VIP)": [
        "Launch exclusive loyalty / reward programs.",
        "Offer early access to new collections.",
        "Collect product reviews and testimonials."
    ],
    "Active Customers": [
        "Send personalized cross-sell and upsell offers.",
        "Introduce a tiered membership program.",
        "Increase purchase frequency with targeted campaigns."
    ],
    "At-Risk Customers": [
        "Run win-back campaigns with time-limited discounts.",
        "Send re-engagement emails highlighting new arrivals.",
        "Conduct surveys to understand why engagement dropped."
    ],
    "Lost Customers": [
        "Evaluate cost-effectiveness before heavy remarketing spend.",
        "Try a single high-value reactivation offer.",
        "If unresponsive, shift budget to higher-value segments."
    ]
}

print("\n" + "=" * 60)
print("BUSINESS RECOMMENDATIONS BY SEGMENT")
print("=" * 60)

for segment, actions in recommendations.items():
    count = rfm[rfm["Segment_Name"] == segment].shape[0]
    means = rfm[rfm["Segment_Name"] == segment][["Recency", "Frequency", "Monetary"]].mean().round(1)
    print(f"\n[{segment}]  |  Customers: {count}")
    print(f"  Avg Recency: {means['Recency']} days  |  Avg Frequency: {means['Frequency']}  |  Avg Monetary: {means['Monetary']}")
    for action in actions:
        print(f"  → {action}")

print("\n" + "=" * 60)

# Save final RFM table with segments
rfm.drop(columns=["Cluster"], inplace=True)
rfm.to_csv("rfm_segments_final.csv")
print("Final RFM segment table saved to: rfm_segments_final.csv")