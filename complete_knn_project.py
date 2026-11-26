import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
import matplotlib.pyplot as plt

data = pd.read_csv("customer_purchase_tree_data.csv")

print("Loaded dataset shape:", data.shape)

print("\nFirst five customers:")
print(data.head())

print("\nDataset information:")
data.info()

print("\nMissing values:")
print(data.isna().sum())

print("\nDuplicate rows:", data.duplicated().sum())

print("\nPurchase counts:")
print(data["Purchased"].value_counts())

features = [
    "Age",
    "Income",
    "Website_Visits",
    "Time_Spent",
    "Previous_Purchases",
    "Product_Views"
]

target = "Purchased"

X = data[features]
y = data[target]

print("\nFeatures:", features)
print("Target:", target)
print("X shape:", X.shape)
print("y shape:", y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)

print("\nClass distribution:")
print(pd.DataFrame({
    "Train": y_train.value_counts().sort_index(),
    "Test": y_test.value_counts().sort_index()
}))


k_values = [1, 3, 5, 7, 9, 11]
cv_results = []

for k in k_values:
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(
            n_neighbors=k,
            metric="euclidean"
        ))
    ])

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5,
        scoring="accuracy"
    )

    cv_results.append({
        "K Value": k,
        "Mean CV Accuracy (%)": round(scores.mean() * 100, 2)
    })

cv_table = pd.DataFrame(cv_results)

print("\nK-value cross-validation results:")
print(cv_table.to_string(index=False))

best_row = cv_table.loc[
    cv_table["Mean CV Accuracy (%)"].idxmax()
]

best_k = int(best_row["K Value"])

print("\nSelected K:", best_k)
print("Best mean CV accuracy:", best_row["Mean CV Accuracy (%)"], "%")


final_model = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(
        n_neighbors=best_k,
        metric="euclidean"
    ))
])

final_model.fit(X_train, y_train)

test_predictions = final_model.predict(X_test)

print("\nFinal model evaluation")
print("Selected K:", best_k)

print(
    "Accuracy:",
    round(accuracy_score(y_test, test_predictions) * 100, 2),
    "%"
)

print(
    "Precision:",
    round(precision_score(y_test, test_predictions), 3)
)

print(
    "Recall:",
    round(recall_score(y_test, test_predictions), 3)
)

print(
    "F1-score:",
    round(f1_score(y_test, test_predictions), 3)
)

print("\nClassification report:")
print(classification_report(
    y_test,
    test_predictions,
    target_names=["Not Purchased", "Purchased"]
))

print("Confusion matrix:")
print(confusion_matrix(y_test, test_predictions))

class_counts = data["Purchased"].value_counts().sort_index()

plt.figure(figsize=(6, 4))
plt.bar(
    ["Not Purchased", "Purchased"],
    class_counts,
    color=["steelblue", "darkorange"]
)
plt.title("Customer Purchase Distribution")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.show()

# K-value comparison chart
plt.figure(figsize=(7, 4))
plt.plot(
    cv_table["K Value"],
    cv_table["Mean CV Accuracy (%)"],
    marker="o"
)
plt.title("K Value vs Cross-Validation Accuracy")
plt.xlabel("K Value")
plt.ylabel("Mean CV Accuracy (%)")
plt.xticks(k_values)
plt.grid(True)
plt.tight_layout()
plt.show()

# New customer predictions
new_customers = pd.DataFrame({
    "Age": [22, 34, 45, 29, 58, 41, 25, 63, 37, 50],
    "Income": [30000, 70000, 110000, 45000, 130000,
               85000, 25000, 95000, 60000, 140000],
    "Website_Visits": [2, 10, 18, 5, 19, 12, 3, 15, 8, 20],
    "Time_Spent": [8, 25, 50, 12, 55, 35, 10, 45, 20, 60],
    "Previous_Purchases": [0, 3, 7, 1, 9, 4, 0, 6, 2, 10],
    "Product_Views": [3, 12, 25, 7, 28, 18, 5, 22, 10, 30]
})

new_predictions = final_model.predict(new_customers)

new_customers["Predicted"] = new_predictions
new_customers["Purchase_Result"] = [
    "Purchased" if prediction == 1 else "Not Purchased"
    for prediction in new_predictions
]

print("\nPredictions for new customers:")
print(new_customers.to_string(index=False))