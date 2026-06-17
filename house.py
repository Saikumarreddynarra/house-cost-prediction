import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

# ==========================
# LOAD DATASET
# ==========================
df = pd.read_csv("house_price.csv")

print("\nDataset:")
print(df)

# ==========================
# LINEAR REGRESSION
# ==========================
X = df[['area', 'bedrooms', 'bathrooms']]
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

# Test Accuracy
y_pred = model.predict(X_test)

print("\nR2 Score:", r2_score(y_test, y_pred))

# Predict New House Price
new_house = [[2200, 4, 3]]

predicted_price = model.predict(new_house)

print("\nPredicted House Price: ₹", round(predicted_price[0], 2))

# ==========================
# K-MEANS CLUSTERING
# ==========================

# Use area, bedrooms, bathrooms, price
cluster_data = df[['area', 'bedrooms', 'bathrooms', 'price']]

# Scale data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(cluster_data)

# Create KMeans model
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

# Fit model
df['cluster'] = kmeans.fit_predict(scaled_data)

print("\nDataset with Clusters:")
print(df)

# Predict cluster of new house
new_house_cluster = [[2200, 4, 3, predicted_price[0]]]

scaled_new_house = scaler.transform(new_house_cluster)

cluster = kmeans.predict(scaled_new_house)

print("\nHouse belongs to Cluster:", cluster[0])

# Category Meaning
if cluster[0] == 0:
    print("Category: Budget House")
elif cluster[0] == 1:
    print("Category: Mid-Range House")
else:
    print("Category: Premium House")

# ==========================
# CLUSTER CENTERS
# ==========================

print("\nCluster Centers:")
print(kmeans.cluster_centers_)

# ==========================
# VISUALIZATION
# ==========================

plt.figure(figsize=(8, 6))
plt.scatter(
    df['area'],
    df['price'],
    c=df['cluster']
)

plt.xlabel("Area")
plt.ylabel("Price")
plt.title("House Clusters using K-Means")

plt.show()