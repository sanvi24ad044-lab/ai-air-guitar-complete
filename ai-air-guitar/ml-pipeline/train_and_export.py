import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

df = pd.read_csv('chord_landmarks.csv')
X = df.drop('label', axis=1).values.astype(np.float32)
y = df['label'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

clf = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500, random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred))
print("=== Confusion Matrix ===")
print(confusion_matrix(y_test, y_pred))

os.makedirs('../web-app/public/models', exist_ok=True)
initial_type = [('float_input', FloatTensorType([None, 63]))]
onnx_model = convert_sklearn(clf, initial_types=initial_type, options={id(clf): {'zipmap': False}})

output_path = '../web-app/public/models/chord_model.onnx'
with open(output_path, 'wb') as f:
    f.write(onnx_model.SerializeToString())

print(f"\nExported ONNX model successfully to: {output_path}")
