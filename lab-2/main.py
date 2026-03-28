import numpy as np
import matplotlib.pyplot as plt
import time
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score

print("Завантаження MNIST через sklearn...")
mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='liac-arff')
X, y = mnist["data"], mnist["target"].astype(np.int8)

x_train_raw, x_test_raw, y_train_raw, y_test_raw = train_test_split(
    X, y, test_size=10000, random_state=42
)

x_train_flat = x_train_raw.astype('float32') / 255.0
x_test_flat = x_test_raw.astype('float32') / 255.0

def evaluate(clf_func, x_train, y_train, x_test, y_test):
    start_train = time.time()
    model = clf_func.fit(x_train, y_train)
    train_time = time.time() - start_train
    
    start_test = time.time()
    y_pred = clf_func.predict(x_test)
    test_time = time.time() - start_test
    
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    return acc, cm, train_time, test_time



# --- ЗАВДАННЯ 1: Класифікатор найближчого сусіда (1-NN) ---
class NearestNeighbor:
    def fit(self, x, y):
        self.x_train = x
        self.y_train = y
        return self
    
    def predict(self, x_test):
        preds = []
        for x in x_test:
            distances = np.sqrt(np.sum((self.x_train - x)**2, axis=1))
            preds.append(self.y_train[np.argmin(distances)])
        return np.array(preds)

# --- ЗАВДАННЯ 2: Параметричний класифікатор (за середніми) ---
class CentroidClassifier:
    def fit(self, x, y):
        self.means = []
        for i in range(10):
            self.means.append(np.mean(x[y == i], axis=0))
        self.means = np.array(self.means)
        return self
    
    def predict(self, x_test):
        preds = []
        for x in x_test:
            distances = np.sqrt(np.sum((self.means - x)**2, axis=1))
            preds.append(np.argmin(distances))
        return np.array(preds)

# --- ЗАВДАННЯ 3: Персептрон (для "3" та "6") ---
class PerceptronCustom:
    def fit(self, x, y, epochs=10):
        y_gen = np.where(y == 3, -1, 1)
        self.w = np.zeros(x.shape[1] + 1) # +1 для b (bias)
        x_gen = np.c_[np.ones(x.shape[0]), x] 
        
        for _ in range(epochs):
            for xi, target in zip(x_gen, y_gen):
                if target * np.dot(self.w, xi) <= 0:
                    self.w += target * xi
        return self

    def predict(self, x_test):
        x_gen = np.c_[np.ones(x_test.shape[0]), x_test]
        prod = np.dot(x_gen, self.w)
        return np.where(prod <= 0, 3, 6)

# --- ЗАВДАННЯ 4: K-means ---
def kmeans(data, k, max_iter=10):
    idx = np.random.choice(len(data), k, replace=False)
    means = data[idx]
    
    for _ in range(max_iter):
        clusters = [[] for _ in range(k)]
        for x in data:
            dist = np.sum((means - x)**2, axis=1)
            clusters[np.argmin(dist)].append(x)
        
        new_means = []
        for i in range(k):
            if clusters[i]:
                new_means.append(np.mean(clusters[i], axis=0))
            else:
                new_means.append(means[i])
        new_means = np.array(new_means)
        
        if np.allclose(means, new_means):
            break
        means = new_means
    return means




sizes = [100, 1000, 5000]

print("\n--- Результати Завдань 1 та 2 ---")
for s in sizes:
    xt, yt = x_train_flat[:s], y_train_raw[:s]
    xtest, ytest = x_test_flat[:500], y_test_raw[:500]
    
    # 1-NN
    nn = NearestNeighbor()
    acc, cm, tr_t, te_t = evaluate(nn, xt, yt, xtest, ytest)
    print(f"Size {s} | 1-NN Acc: {acc:.2f}, Test Time: {te_t:.2f}s")
    
    # Centroid
    cc = CentroidClassifier()
    acc_c, cm_c, tr_tc, te_tc = evaluate(cc, xt, yt, xtest, ytest)
    print(f"Size {s} | Centroid Acc: {acc_c:.2f}, Test Time: {te_tc:.2f}s")

cc.fit(x_train_flat[:10000], y_train_raw[:10000])
plt.figure(figsize=(10, 2))
for i in range(10):
    plt.subplot(1, 10, i+1)
    plt.imshow(cc.means[i].reshape(28, 28), cmap='gray')
    plt.axis('off')
plt.suptitle("Середні значення класів (Завдання 2)")
plt.show()

mask_train = (y_train_raw == 3) | (y_train_raw == 6)
mask_test = (y_test_raw == 3) | (y_test_raw == 6)
xp_train, yp_train = x_train_flat[mask_train][:1000], y_train_raw[mask_train][:1000]
xp_test, yp_test = x_test_flat[mask_test][:200], y_test_raw[mask_test][:200]

percept = PerceptronCustom()
acc_p, _, _, _ = evaluate(percept, xp_train, yp_train, xp_test, yp_test)
print(f"\n--- Завдання 3 (Perceptron 3 vs 6) ---")
print(f"Accuracy: {acc_p:.2f}")

plt.imshow(percept.w[1:].reshape(28, 28), cmap='coolwarm')
plt.title("Вектор ваг персептрона")
plt.colorbar()
plt.show()

print("\n--- Завдання 4 (K-means) ---")
k_val = 10
found_means = kmeans(x_train_flat[:5000], k_val)
plt.figure(figsize=(10, 2))
for i in range(k_val):
    plt.subplot(1, k_val, i+1)
    plt.imshow(found_means[i].reshape(28, 28), cmap='binary')
    plt.axis('off')
plt.suptitle("Кластери K-means")
plt.show()