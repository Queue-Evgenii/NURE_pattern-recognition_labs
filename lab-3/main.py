import numpy as np
from scipy import ndimage
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

print("Завантаження MNIST (це може зайняти хвилину)...")
mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='liac-arff')
X, y = mnist["data"], mnist["target"].astype(int)

x_train_orig = X[:2000].reshape(-1, 28, 28)
y_train = y[:2000]
x_test_orig = X[2000:2500].reshape(-1, 28, 28)
y_test = y[2000:2500]

def binarize(image):
    return (image > 0).astype(int)

def process_image(img):
    # --- Завдання 1: Центрування ---
    cy, cx = ndimage.center_of_mass(img)
    if np.isnan(cx) or np.isnan(cy): cx, cy = 14, 14
    
    shift_y, shift_x = 14 - cy, 14 - cx
    img_shifted = ndimage.shift(img, shift=[shift_y, shift_x])
    
    # --- Завдання 2: Бінаризація та моменти ---
    img_bin = binarize(img_shifted)
    y_coords, x_coords = np.where(img_bin > 0)
    
    if len(x_coords) == 0: return img_shifted.flatten()

    x_rel, y_rel = x_coords - 14, y_coords - 14
    Sxx = np.sum(x_rel**2)
    Syy = np.sum(y_rel**2)
    Sxy = np.sum(x_rel * y_rel)
    
    # --- Завдання 4: Виправлення нахилу (Shear) ---
    lmbda = - Sxy / Syy if Syy != 0 else 0
    
    affine_mat = np.array([[1, 0], [lmbda, 1]])
    
    img_deskewed = ndimage.affine_transform(
        img_shifted, 
        matrix=affine_mat, 
        offset=[0, -lmbda*14]
    )

    # --- Завдання 3: Власні значення та обертання ---
    C = np.array([[Sxx, Sxy], [Sxy, Syy]])
    eigenvalues, eigenvectors = np.linalg.eigh(C)
    
    idx_max = np.argmax(eigenvalues)
    vmax = eigenvectors[:, idx_max]
    
    angle_rad = np.arctan2(vmax[1], vmax[0])
    angle_deg = np.rad2deg(angle_rad)
    
    final_img = ndimage.rotate(img_deskewed, angle_deg - 90, reshape=False)
    
    return final_img.flatten()

print("Обробка зображень за алгоритмом...")
x_train_proc = np.array([process_image(img) for img in x_train_orig])
x_test_proc = np.array([process_image(img) for img in x_test_orig])

# --- Завдання 5: Візуалізація та KNN ---
plt.figure(figsize=(10, 4))
for i in range(5):
    plt.subplot(2, 5, i+1); plt.imshow(x_test_orig[i], cmap='gray'); plt.axis('off')
    plt.subplot(2, 5, i+6); plt.imshow(x_test_proc[i].reshape(28,28), cmap='gray'); plt.axis('off')
plt.show()

print("Класифікація KNN...")
knn = KNeighborsClassifier(n_neighbors=1)
knn.fit(x_train_proc, y_train)
y_pred = knn.predict(x_test_proc)

print(f"Помилка класифікатора: {1 - accuracy_score(y_test, y_pred):.4f}")