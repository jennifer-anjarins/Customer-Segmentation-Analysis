
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Step 1: Load the dataset
df = pd.read_csv("dataset/Mall_Customers.csv")

print("CUSTOMER DATA")
print(df.head())

# Step 2: Check the dataset
print("\nDataset Shape:", df.shape)
print("\nMissing Values:")
print(df.isnull().sum())

# Step 3: Select features
features = df[["Annual Income (k$)",
               "Spending Score (1-100)"]]

# Step 4: Scale the data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(features)

# Step 5: Apply K-Means clustering
kmeans = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(scaled_data)

# Step 6: Create customer groups
df["Segment"] = df["Cluster"].apply(
    lambda x: f"Customer Group {x + 1}"
)

# Step 7: Display customer segment summary
print("\nCUSTOMER SEGMENT SUMMARY")

summary = df.groupby("Segment")[
    ["Age", "Annual Income (k$)",
     "Spending Score (1-100)"]
].mean().round(2)

print(summary)

# Step 8: Visualize customer segments
plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    hue="Segment",
    palette="bright",
    s=80
)

plt.title("Customer Segmentation Analysis")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score")
plt.tight_layout()
import os
os.makedirs("visualizations", exist_ok=True)
plt.savefig("visualizations/customer_segments.png")
plt.show()

# Step 9: Save the results
df.to_csv("customer_segments.csv", index=False)

print("\nCustomer Segmentation Completed Successfully!")
print("Results saved successfully.")
