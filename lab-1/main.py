from modules import *
import numpy as np


# --- Завдання 1 & 2 ---
class ManualClassifier:
    def __init__(self):
        self.reference = SevenSegments().vs

    def train(self, v, c):
        pass

    def classify(self, v):
        best_class = 0
        min_dist = float('inf')
        for idx, ref_v in enumerate(self.reference):
            dist = np.linalg.norm(v - ref_v)
            if dist < min_dist:
                min_dist = dist
                best_class = idx
        return best_class



# --- Завдання 3 & 4 ---
class SevenSegmentTrainedClassifier:
    def __init__(self):
        self.class_sums = [np.zeros(7) for _ in range(10)]
        self.class_counts = [0] * 10
        self.centroids = [np.zeros(7) for _ in range(10)]

    def train(self, v, c):
        self.class_sums[c] += v
        self.class_counts[c] += 1
        self.centroids[c] = self.class_sums[c] / self.class_counts[c]

    def classify(self, v):
        if sum(self.class_counts) == 0:
            return np.random.randint(0, 10)
        distances = [np.linalg.norm(v - c) for c in self.centroids]
        return np.argmin(distances)



# --- Завдання 5 ---
class MixtureClassifier:
    def __init__(self):
        self.centers = [np.zeros(2) for _ in range(2)]
        self.counts = [0, 0]

    def train(self, v, c):
        self.centers[c] = (self.centers[c] * self.counts[c] + v) / (self.counts[c] + 1)
        self.counts[c] += 1

    def classify(self, v):
        if sum(self.counts) < 2:
            return np.random.randint(0, 2)
        dist0 = np.linalg.norm(v - self.centers[0])
        dist1 = np.linalg.norm(v - self.centers[1])
        return 0 if dist0 < dist1 else 1



if __name__ == "__main__":
    print("=== Результати лабораторної роботи ===")

    # Завдання 1: ManualClassifier на чистих даних
    err1 = evaluate(SevenSegments, ManualClassifier)
    print(f"Завдання 1: Помилка ManualClassifier (чисті дані): {err1}")

    # Завдання 2: ManualClassifier на зашумлених даних
    err2 = evaluate(NoisySevenSegments, ManualClassifier)
    print(f"Завдання 2: Помилка ManualClassifier (шум 0.2): {err2}")

    # Завдання 4: SevenSegmentTrainedClassifier на зашумлених даних
    err4 = evaluate(NoisySevenSegments, SevenSegmentTrainedClassifier)
    print(f"Завдання 4: Помилка TrainedClassifier (шум 0.2): {err4}")

    # Завдання 5: MixtureClassifier
    err5 = evaluate(Mixture, MixtureClassifier)
    print(f"Завдання 5: Помилка MixtureClassifier: {err5}")