import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

# 🔹 Step 1: Dummy dataset (replace with real crop dataset if available)
data = {
    "N": np.random.randint(0, 100, 200),
    "P": np.random.randint(0, 100, 200),
    "K": np.random.randint(0, 100, 200),
    "temperature": np.random.uniform(15, 35, 200),
    "humidity": np.random.uniform(30, 90, 200),
    "ph": np.random.uniform(4, 9, 200),
    "rainfall": np.random.uniform(20, 200, 200),
    "label": np.random.choice(
        ["Rice", "Wheat", "Maize", "Cotton", "Sugarcane", "Soybean"], 200
    ),
}
df = pd.DataFrame(data)

# 🔹 Step 2: Split data
X = df.drop("label", axis=1)
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 🔹 Step 3: Train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# 🔹 Step 4: Evaluate
acc = accuracy_score(y_test, model.predict(X_test))
print(f"✅ Model trained with accuracy: {acc*100:.2f}%")

# 🔹 Step 5: Save model
joblib.dump(model, "crop_model.pkl")
print("📂 Model saved as crop_model.pkl")
