# Single Layer Perceptron — Scholarship Eligibility Predictor

A Single Layer Perceptron built **from scratch** using only `numpy` and `matplotlib`.  
No `sklearn`. No external ML libraries. Pure math.

---

## Problem Statement

Predict whether a student is **eligible for a scholarship** based on 5 academic features.

| Label | Meaning |
|-------|---------|
| `1`   | Eligible |
| `0`   | Not Eligible |

---
## How It Works

```
Input (5 features)
       ↓
  Normalise (Min-Max scaling to [0,1])
       ↓
  z = w₁·CGPA + w₂·Att + w₃·Income + w₄·Extra + w₅·Exam + b
       ↓
  Step Activation:  z >= 0 → Eligible (1)
                    z <  0 → Not Eligible (0)
       ↓
  Weight Update: w = w + lr * error * x
                 b = b + lr * error
```

The perceptron learns a **hyperplane in 5D space** that separates eligible from non-eligible students.

---

## Features

| Feature | Range | Description |
|---|---|---|
| `CGPA` | 4.0 – 10.0 | Cumulative GPA |
| `Attendance` | 50 – 100 % | Class attendance percentage |
| `Family Income` | Rs. 1L – 12L | Annual family income |
| `Extracurricular` | 0 – 100 | Activity/achievement score |
| `Entrance Exam` | 30 – 100 | Marks in entrance test |

---

## Requirements

```bash
git clone https://github.com/Agila18/SLP_Task.git
cd "SLP_Task"
```

Install dependencies:
```bash
pip install -r requirements.txt
```

---

## Run

```bash
python perceptron.py
```

---

## Output

| Output | Description |
|---|---|
| **Dataset summary** | Class distribution, train/test split sizes |
| **Epoch table** | Weights, bias, and misclassification count per epoch |
| **Final weights** | Learned `w` values for each feature |
| **Test accuracy** | Accuracy on held-out 20% test set |
| **Test detail table** | Per-sample predictions vs true labels |
| **Custom predictions** | Eligibility for 3 hand-crafted student profiles |
| `learning_curve.png` | Plot of misclassifications vs epoch (auto-saved in `SLP_Task/`) |

### Sample Results
```
Train Accuracy : 97.50%
Test  Accuracy : 95.00%

Final Weights:
  w_CGPA            =  0.3291   (higher CGPA = more eligible)
  w_Attendance      =  0.3886   (higher attendance = more eligible)
  w_FamilyIncome    = -0.5139   (higher income = LESS eligible, need-based)
  w_Extracurricular =  0.2336
  w_EntranceExam    =  0.3074
  bias              = -0.8024
```

---

## Project Structure

```
Third Eye/
└── SLP_Task/
    ├── perceptron.py        # Main implementation
    ├── requirements.txt     # Python dependencies
    ├── learning_curve.png   # Auto-generated after running
    └── README.md            # This file
```

---

## Key Concepts

### Why Normalise?
Family income is in lakhs while CGPA is 0–10. Without scaling, income would dwarf all other features in the weighted sum. Min-Max normalisation brings all features to [0, 1].

### Why Only Works on Linearly Separable Data?
The perceptron can only learn a **flat hyperplane**. If the decision boundary is curved (e.g., "eligible only if CGPA is between 6.5 and 8"), a single layer perceptron will fail to converge.

### What's Next?
| Upgrade | Benefit |
|---|---|
| **Logistic Regression** | Outputs probability, not just 0/1 |
| **MLP (Neural Network)** | Learns non-linear boundaries via hidden layers |
| **SVM** | Maximises separation margin |
| **Random Forest** | Handles any boundary shape, no normalisation needed |
