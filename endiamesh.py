import numpy as np
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from tensorflow.keras.datasets import cifar100
import matplotlib.pyplot as plt

(X_train, y_train), (X_test, y_test) = cifar100.load_data(label_mode='fine')
y_train = y_train.flatten()
y_test = y_test.flatten()

N_train = 10000
N_test = 2000

X_train = X_train[:N_train]
y_train = y_train[:N_train]

X_test = X_test[:N_test]
y_test = y_test[:N_test]

X_train_flat = X_train.reshape(N_train, -1).astype("float32") / 255.0
X_test_flat = X_test.reshape(N_test, -1).astype("float32") / 255.0

knn1 = KNeighborsClassifier(n_neighbors=1)
knn3 = KNeighborsClassifier(n_neighbors=3)
nc = NearestCentroid()

knn1.fit(X_train_flat, y_train)
knn3.fit(X_train_flat, y_train)
nc.fit(X_train_flat, y_train)

y_pred_knn1 = knn1.predict(X_test_flat)
y_pred_knn3 = knn3.predict(X_test_flat)
y_pred_nc = nc.predict(X_test_flat)

acc_knn1 = accuracy_score(y_test, y_pred_knn1)
acc_knn3 = accuracy_score(y_test, y_pred_knn3)
acc_nc = accuracy_score(y_test, y_pred_nc)

print("Αποτελέσματα Απόδοσης στο CIFAR-100:")
print("-----------------------------------------------")
print(f"KNN (k=1): {acc_knn1:.4f}")
print(f"KNN (k=3): {acc_knn3:.4f}")
print(f"Nearest Centroid: {acc_nc:.4f}")

models = ['KNN (k=1)', 'KNN (k=3)', 'Nearest Centroid']
accuracies = [acc_knn1, acc_knn3, acc_nc]

plt.bar(models, accuracies)
plt.ylim(0, 1)
plt.title("Σύγκριση Απόδοσης στο CIFAR-100")
plt.ylabel("Ακρίβεια")
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()
