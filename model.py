import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC

# Load dataset
df = pd.read_csv("car_evaluation.csv")

# Rename columns if needed
df.columns = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]

# Encode categorical features
encoders = {}
for col in df.columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

X = df.drop("class", axis=1)
y = df["class"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train SVM
model = SVC(
    kernel="rbf",
    probability=True,
    random_state=42
)
model.fit(X_train_scaled, y_train)

# Save artifacts
joblib.dump(model, "svm_car_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(encoders, "encoders.pkl")
joblib.dump(X.columns.tolist(), "feature_names.pkl")