import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# -------------------------------
# Load Dataset
# -------------------------------
df = pd.read_csv("gesture_dataset.csv")

# -------------------------------
# Features and Target
# -------------------------------
X = df[[
    "thumb_x", "thumb_y",
    "index_x", "index_y",
    "middle_x", "middle_y",
    "ring_x", "ring_y",
    "pinky_x", "pinky_y"
]]

y = df["gesture"]

# -------------------------------
# Split Dataset
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# -------------------------------
# Train Model
# -------------------------------
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# -------------------------------
# Test Accuracy
# -------------------------------
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print(f"Model Accuracy: {accuracy:.2f}")

# -------------------------------
# Save Model
# -------------------------------
with open("gesture_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("gesture_model.pkl created successfully!")