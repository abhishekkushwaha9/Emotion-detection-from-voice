import os
import numpy as np
import joblib
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from features import extract_features   # Make sure this file exists with extract_features function

# Dataset folder
DATASET = "dataset/"  # Yaha apna RAVDESS dataset ka path daalna

# RAVDESS emotion mapping
emotion_map = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

X, y = [], []

# Traverse actor folders
for actor_folder in os.listdir(DATASET):
    actor_path = os.path.join(DATASET, actor_folder)
    if os.path.isdir(actor_path):
        for file in os.listdir(actor_path):
            if file.endswith(".wav"):
                file_path = os.path.join(actor_path, file)
                features = extract_features(file_path)
                if features is not None:
                    X.append(features)
                    label_number = file.split("-")[2]  # 3rd part of filename
                    label = emotion_map[label_number]
                    y.append(label)

X, y = np.array(X), np.array(y)

# Encode labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# Model pipeline
clf = make_pipeline(StandardScaler(), SVC(kernel="linear", probability=True))
clf.fit(X_train, y_train)

# Evaluate
y_pred = clf.predict(X_test)
print(classification_report(y_test, y_pred, target_names=le.classes_))

# Save models
os.makedirs("saved_models", exist_ok=True)
joblib.dump(clf, "saved_models/voice_emotion_svm.joblib")
joblib.dump(le, "saved_models/label_encoder.joblib")

print("✅ Model trained & saved successfully!")
