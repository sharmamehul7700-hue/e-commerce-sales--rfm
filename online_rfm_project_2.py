import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
# import seaborn as sns  # Commented out to avoid import issues
from scipy import stats
from statistics import mean, median, multimode, stdev
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, roc_auc_score

tx = pd.read_csv("ecommerce_customer_segmentation_cleaned_dataset.csv", parse_dates=["transaction_date"])
rfm = pd.read_csv("rfm_dataset.csv", parse_dates=["transaction_date"])

if "Unnamed: 0" in rfm.columns:
    rfm.drop(columns=["Unnamed: 0"], inplace=True)

tx["YearMonth"] = tx["transaction_date"].dt.to_period("M").astype(str)

print(tx.shape)
print(rfm.shape)
print(tx.describe())
print(rfm.describe())

print("Mean Order Value:", mean(tx["Order_Value"]))
print("Median Order Value:", median(tx["Order_Value"]))
print("Mode Quantity:", multimode(tx["Quantity"]))
print("Std Dev Order Value:", stdev(tx["Order_Value"]))

male_orders = tx.loc[tx["Gender"] == "Male", "Order_Value"]
female_orders = tx.loc[tx["Gender"] == "Female", "Order_Value"]
print(stats.ttest_ind(male_orders, female_orders, equal_var=False))

monthly_revenue = tx.groupby("YearMonth")["Order_Value"].sum().reset_index()
plt.plot(monthly_revenue["YearMonth"], monthly_revenue["Order_Value"], marker="o")
plt.xticks(rotation=45)
plt.title("Monthly Revenue Trend")
plt.savefig("monthly_revenue_trend.png")
plt.close()

plt.hist(tx["Order_Value"], bins=30, density=True, alpha=0.7)
plt.title("Order Value Distribution")
plt.savefig("order_value_distribution.png")
plt.close()

category_revenue = tx.groupby("Product_Category")["Order_Value"].sum().sort_values(ascending=False)
plt.bar(category_revenue.index, category_revenue.values)
plt.xticks(rotation=45)
plt.title("Revenue by Product Category")
plt.savefig("revenue_by_category.png")
plt.close()
plt.close()

plt.scatter(tx["Age"], tx["Order_Value"], c=tx["Gender"].map({"Male": "blue", "Female": "red"}), alpha=0.5)
plt.title("Age vs Order Value")
plt.xlabel("Age")
plt.ylabel("Order_Value")
plt.savefig("age_vs_order_value.png")
plt.close()

device_counts = tx["Device_Used"].value_counts()
plt.pie(device_counts.values, labels=device_counts.index, autopct="%1.1f%%")
plt.title("Device Usage Share")
plt.savefig("device_usage_share.png")
plt.close()

corr = tx.select_dtypes(include=np.number).corr()
plt.figure(figsize=(10, 8))
plt.imshow(corr, cmap='coolwarm', aspect='auto')
plt.colorbar()
plt.xticks(range(len(corr.columns)), corr.columns, rotation=45)
plt.yticks(range(len(corr.index)), corr.index)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.close()

best_cluster = rfm.groupby("Clusters")["Monetary"].mean().idxmax()
rfm["High_Value_Segment"] = (rfm["Clusters"] == best_cluster).astype(int)

X = rfm[["Recency", "Frequency", "Monetary"]]
y = rfm["High_Value_Segment"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("Accuracy:", accuracy_score(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_prob))
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.plot(fpr, tpr, label=f"AUC={roc_auc_score(y_test, y_prob):.4f}")
plt.plot([0, 1], [0, 1], "--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.savefig("roc_curve.png")
plt.close()