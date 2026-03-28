import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

print("Завантаження MNIST (це може зайняти хвилину)...")
mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='liac-arff')
X, y = mnist["data"], mnist["target"]

X = X.reshape(-1, 28, 28) / 255.0

X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=2000, test_size=500, random_state=42)

def get_fourier_features(images):
    f_features = []
    for img in images:
        f_transform = np.fft.fft2(img)
        f_shift = np.fft.fftshift(f_transform)
        magnitude_spectrum = np.abs(f_shift)
        f_features.append(magnitude_spectrum.flatten())
    return np.array(f_features)

X_train_fft = get_fourier_features(X_train)
X_test_fft = get_fourier_features(X_test)

knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train_fft, y_train)

y_pred = knn.predict(X_test_fft)
acc = accuracy_score(y_test, y_pred)
print(f"Точність на основі Фур'є-ознак: {acc:.4f}")
print(f"Помилка: {1 - acc:.4f}")

N = 64
n = np.arange(N)
k = n.reshape((N, 1))

C = np.cos(2 * np.pi * k * n / N)
S = -np.sin(2 * np.pi * k * n / N)

dot_product = np.sum(C * S)

ortho_matrix = np.dot(C, S.T)

print(f"Матриця C побудована: {C.shape}")
print(f"Матриця S побудована: {S.shape}")
print(f"Скалярний добуток C·S (сума всіх елементів): {dot_product:.15e}")
print(f"Максимальне відхилення від нуля в матриці добутків: {np.max(np.abs(ortho_matrix)):.15e}")

if np.allclose(dot_product, 0, atol=1e-10):
    print("\nВисновок: Матриці C та S є ортогональними одна одній.")