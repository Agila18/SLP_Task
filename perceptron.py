"""
=============================================================
  Single Layer Perceptron - Scholarship Eligibility Predictor
  Problem   : Classify students as Eligible (1) / Not Eligible (0)
  Features  : CGPA, Attendance, Family Income, Extracurricular, Entrance Exam
  Dataset   : 100 synthetic records (numpy-generated)
  Libs      : numpy, matplotlib ONLY (no sklearn)
=============================================================
"""

import numpy as np
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────────────────────
# SECTION 1 — DATASET LOADING (Balanced Dataset from CSV)
# ─────────────────────────────────────────────────────────────

try:
    # Load dataset from CSV (skip header line)
    # columns: CGPA, Attendance, FamilyIncome, Extracurricular, EntranceExam, Eligible
    data = np.genfromtxt('students.csv', delimiter=',', skip_header=1)
    
    # Features (first 5 columns)
    X_raw = data[:, :-1]
    # Labels (last column)
    y_raw = data[:, -1].astype(int)
    
    N = len(X_raw)
    
    print("=" * 60)
    print("  DATASET SUMMARY (Loaded from students.csv)")
    print("=" * 60)
    print(f"  Total samples   : {N}")
    print(f"  Eligible   (1)  : {y_raw.sum()}")
    print(f"  Not Eligible (0): {(y_raw == 0).sum()}")
    print(f"  Features        : CGPA | Attendance | FamilyIncome | "
          f"Extracurricular | EntranceExam\n")

except FileNotFoundError:
    print("Error: 'students.csv' not found. Please ensure the file exists in the same directory.")
    exit(1)

# Shuffle so eligible and not-eligible are interleaved
np.random.seed(42)
shuffle_idx = np.random.permutation(N)
X_raw = X_raw[shuffle_idx]
y_raw = y_raw[shuffle_idx]



# ─────────────────────────────────────────────────────────────
# SECTION 2 — FEATURE NORMALISATION
# Normalise each feature to [0, 1] using Min-Max scaling.
# This is critical: family_income is in lakhs while CGPA is 0–10.
# Without normalisation, income would dominate the weighted sum
# and the perceptron would fail to learn good weights.
#
#   x_norm = (x − x_min) / (x_max − x_min)
# ─────────────────────────────────────────────────────────────
X_min = X_raw.min(axis=0)   # min of each feature column
X_max = X_raw.max(axis=0)   # max of each feature column
X_norm = (X_raw - X_min) / (X_max - X_min)   # shape: (100, 5)


# ─────────────────────────────────────────────────────────────
# SECTION 3 — TRAIN / TEST SPLIT  (80% train, 20% test)
# We shuffle the indices and slice — no sklearn used.
# ─────────────────────────────────────────────────────────────
indices   = np.arange(N)
np.random.shuffle(indices)          # in-place shuffle

split     = int(0.8 * N)            # 80 train, 20 test
train_idx = indices[:split]
test_idx  = indices[split:]

X_train, y_train = X_norm[train_idx], y_raw[train_idx]
X_test,  y_test  = X_norm[test_idx],  y_raw[test_idx]

print(f"  Train samples   : {len(X_train)}")
print(f"  Test  samples   : {len(X_test)}\n")


# ─────────────────────────────────────────────────────────────
# SECTION 4 — PERCEPTRON CLASS
# ─────────────────────────────────────────────────────────────
class Perceptron:
    """
    Single-Layer Perceptron for binary classification.

    Learns a hyperplane  w·x + b = 0  in n-dimensional feature space.
    For 5 features, this hyperplane lives in 5D space.

    Parameters
    ----------
    learning_rate : float  — controls step size of weight updates
    epochs        : int    — number of full passes over training data
    """

    def __init__(self, learning_rate=0.1, epochs=30):
        self.lr      = learning_rate
        self.epochs  = epochs
        self.weights = None   # shape: (n_features,)
        self.bias    = None   # scalar

        # Track misclassifications per epoch for plotting
        self.misclassifications_per_epoch = []

    # ── Step Activation ─────────────────────────────────────
    def _activation(self, z):
        """
        Heaviside step function.
          z >= 0  →  Class 1  (eligible)
          z <  0  →  Class 0  (not eligible)
        """
        return 1 if z >= 0 else 0

    # ── Training ─────────────────────────────────────────────
    def fit(self, X, y):
        """
        Train using the Perceptron Learning Rule.

        Algorithm per epoch:
          For each (xi, yi):
            z      = w · xi + b           ← weighted sum (hyperplane score)
            ŷ      = activation(z)        ← step function → 0 or 1
            error  = yi − ŷ              ← +1 (missed eligible)
                                            -1 (false positive)
                                             0 (correct)
            w ← w + lr * error * xi      ← rotate/move the hyperplane
            b ← b + lr * error           ← shift the hyperplane
        """
        n_samples, n_features = X.shape

        # ── Random Weight Initialisation ────────────────────
        # Using small random values (not zeros) speeds up convergence.
        # Initialised from a uniform distribution in [-0.5, 0.5].
        self.weights = np.random.uniform(-0.5, 0.5, n_features)
        self.bias    = np.random.uniform(-0.5, 0.5)

        print("=" * 75)
        print(f"  Training started | {n_samples} samples | "
              f"LR={self.lr} | Epochs={self.epochs}")
        print("=" * 75)
        print(f"  Initial weights : {np.round(self.weights, 4)}")
        print(f"  Initial bias    : {self.bias:.4f}\n")
        print(f"  {'Epoch':<6} {'w_CGPA':>9} {'w_Att':>9} "
              f"{'w_Inc':>9} {'w_Extra':>9} {'w_Exam':>9} "
              f"{'Bias':>8}  {'Misclf'}")
        print("  " + "-" * 72)

        for epoch in range(1, self.epochs + 1):
            n_errors = 0   # reset misclassification counter each epoch

            for xi, yi in zip(X, y):

                # Step 1: Weighted sum  z = w · x + b
                z = np.dot(self.weights, xi) + self.bias

                # Step 2: Step activation → predicted label
                y_pred = self._activation(z)

                # Step 3: Error
                error = yi - y_pred

                # Step 4: Update weights and bias only when wrong
                if error != 0:
                    n_errors += 1
                    self.weights += self.lr * error * xi
                    self.bias    += self.lr * error

            # Record misclassifications for plotting
            self.misclassifications_per_epoch.append(n_errors)

            # Print epoch summary
            w = self.weights
            print(f"  {epoch:<6} "
                  f"{w[0]:>9.4f} {w[1]:>9.4f} {w[2]:>9.4f} "
                  f"{w[3]:>9.4f} {w[4]:>9.4f} {self.bias:>8.4f}  "
                  f"{n_errors}")

            # Early stop if perfectly converged
            if n_errors == 0:
                print(f"\n  ✅ Converged at epoch {epoch} — "
                      f"zero misclassifications on training set!\n")
                # Fill remaining epochs with 0 for clean plot
                remaining = self.epochs - epoch
                self.misclassifications_per_epoch.extend([0] * remaining)
                break

        print("=" * 75)
        print(f"\n  Final Learned Weights:")
        labels = ["CGPA", "Attendance", "FamilyIncome",
                  "Extracurricular", "EntranceExam"]
        for label, w in zip(labels, self.weights):
            print(f"    w_{label:<18} = {w:.6f}")
        print(f"    bias               = {self.bias:.6f}\n")

    # ── Prediction ───────────────────────────────────────────
    def predict(self, X):
        """
        Predict labels for all rows in X.
        Vectorised over all samples at once for efficiency.
        """
        return np.array([
            self._activation(np.dot(self.weights, xi) + self.bias)
            for xi in X
        ])

    # ── Accuracy ─────────────────────────────────────────────
    def accuracy(self, X, y):
        """Returns percentage of correctly classified samples."""
        preds   = self.predict(X)
        correct = np.sum(preds == y)
        return (correct / len(y)) * 100


# ─────────────────────────────────────────────────────────────
# SECTION 5 — TRAIN THE MODEL
# ─────────────────────────────────────────────────────────────
model = Perceptron(learning_rate=0.1, epochs=30)
model.fit(X_train, y_train)


# ─────────────────────────────────────────────────────────────
# SECTION 6 — TEST ACCURACY
# ─────────────────────────────────────────────────────────────
train_acc = model.accuracy(X_train, y_train)
test_acc  = model.accuracy(X_test,  y_test)

print("=" * 55)
print("  MODEL PERFORMANCE")
print("=" * 55)
print(f"  Train Accuracy : {train_acc:.2f}%")
print(f"  Test  Accuracy : {test_acc:.2f}%\n")

# Detailed test set predictions
test_preds = model.predict(X_test)
print("  Test Set Prediction Detail:")
print(f"  {'#':<4} {'CGPA':>6} {'Att%':>6} {'Income(Rs.)':>14} "
      f"{'Extra':>7} {'Exam':>6}  {'True':>5} {'Pred':>5}  {'OK?'}")
print("  " + "-" * 65)
for i, (idx, yp) in enumerate(zip(test_idx, test_preds), start=1):
    xi  = X_raw[idx]          # original (un-normalised) values for display
    yi  = y_raw[idx]
    ok  = "✓" if yi == yp else "✗"
    print(f"  {i:<4} {xi[0]:>6.2f} {xi[1]:>6.1f} {xi[2]:>14,.0f} "
          f"{xi[3]:>7.1f} {xi[4]:>6.1f}  {int(yi):>5} {int(yp):>5}  {ok}")
print()


# ─────────────────────────────────────────────────────────────
# SECTION 7 — PLOT: Misclassifications vs Epoch
# ─────────────────────────────────────────────────────────────
def plot_misclassifications(model):
    epochs = range(1, len(model.misclassifications_per_epoch) + 1)
    errors = model.misclassifications_per_epoch

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, errors, marker='o')
    plt.xlabel('Epoch')
    plt.ylabel('Number of misclassifications')
    plt.title('Perceptron - Learning Curve')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("learning_curve.png", dpi=150)
    plt.show()
    print("  Learning curve plot saved as 'learning_curve.png'\n")


plot_misclassifications(model)


# ─────────────────────────────────────────────────────────────
# SECTION 8 — TEST ON 3 CUSTOM NEW STUDENTS
# ─────────────────────────────────────────────────────────────
# Each student is defined using the ORIGINAL feature scale.
# We must apply the SAME normalisation as training before predicting.
#
# Normalise:  x_norm = (x - X_min) / (X_max - X_min)
# (X_min and X_max come from the training dataset, not the new sample)
# ─────────────────────────────────────────────────────────────
print("=" * 60)
print("  CUSTOM STUDENT PREDICTION")
print("=" * 60)

custom_students_raw = np.array([
    # CGPA   Att%   Income(Rs.)  Extra  Exam
    [8.5,   88.0,  450000,    72.0,  78.0],   # S-A: strong candidate
    [5.5,   60.0,  950000,    30.0,  45.0],   # S-B: weak candidate
    [7.2,   79.0,  380000,    55.0,  65.0],   # S-C: borderline
])

# Normalise using the same min/max from training data
custom_students_norm = (custom_students_raw - X_min) / (X_max - X_min)

custom_preds   = model.predict(custom_students_norm)
labels_map     = {1: "✅ ELIGIBLE", 0: "❌ NOT ELIGIBLE"}
feature_labels = ["CGPA", "Attendance", "Family Income (Rs.)",
                  "Extracurricular", "Entrance Exam"]

for i, (raw, pred) in enumerate(zip(custom_students_raw, custom_preds), 1):
    print(f"\n  Student {i}:")
    for fname, fval in zip(feature_labels, raw):
        print(f"    {fname:<22}: {fval:>10,.1f}")

    # Show the full equation  z = w·x + b
    x_norm = custom_students_norm[i - 1]
    z      = np.dot(model.weights, x_norm) + model.bias
    print(f"    {'Weighted sum z':<22}: {z:>10.4f}")
    print(f"    {'Decision (z>=0?)':<22}: {z >= 0}")
    print(f"  >> Scholarship Prediction : {labels_map[pred]}")

print()
