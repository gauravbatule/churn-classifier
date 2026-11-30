# Understanding Your Churn Classifier — From Zero to Every Line of Code

> **Who this is for**: You. Assumes you know absolutely nothing about Python, programming, or machine learning. Every word, symbol, and concept is explained.

---

## Table of Contents

1. [What Does This Project Do? (Plain English)](#1-what-does-this-project-do-plain-english)
2. [The Big Picture: How the 3 Files Work Together](#2-the-big-picture-how-the-3-files-work-together)
3. [Core Python Concepts You Must Know First](#3-core-python-concepts-you-must-know-first)
4. [File 1 — `requirements.txt` Explained Line by Line](#4-file-1--requirementstxt-explained-line-by-line)
5. [File 2 — `train.py` Explained Line by Line](#5-file-2--trainpy-explained-line-by-line)
6. [File 3 — `app.py` Explained Line by Line](#6-file-3--apppy-explained-line-by-line)
7. [File 4 — `metrics.json` Explained](#7-file-4--metricsjson-explained)
8. [How to Run It: Step-by-Step](#8-how-to-run-it-step-by-step)
9. [Glossary of Every Term Used](#9-glossary-of-every-term-used)

---

## 1. What Does This Project Do? (Plain English)

Imagine you run a phone company. Every month, some customers cancel their subscription — this is called **churn** (from "churning out" — leaving).

You want to **predict in advance** which customers are likely to leave, so you can offer them a discount or call them before they cancel.

This project builds:

1. **A brain (the model)** — a program that studies 2,000 fake customers and learns the pattern: "customers with lots of support complaints and short contracts tend to leave."
2. **A website-like service (the API)** — you give it one customer's details, and it tells you: "This customer will probably leave" or "This customer will probably stay."

That's it. Train a brain → Deploy the brain as a service.

---

## 2. The Big Picture: How the 3 Files Work Together

```
STEP 1 — requirements.txt
You tell Python: "Go download these tools I need."

STEP 2 — train.py
You run this once. It:
  → Creates 2,000 fake customers with realistic data
  → Learns from 1,400 of them (training)
  → Tests itself on 300 of them (testing)
  → Saves the learned brain to disk: model.joblib + scaler.joblib
  → Saves its score report to:  metrics.json

STEP 3 — app.py
You run this after training. It:
  → Loads the saved brain from disk
  → Opens a web server on your computer at http://localhost:5000
  → Waits for anyone to send customer details
  → Responds: "will_churn" or "will_stay"
```

---

## 3. Core Python Concepts You Must Know First

Before reading the code, understand these building blocks. Every programming concept you need is explained here from scratch.

---

### 3.1 Variables

A variable is a **named box that stores a value**. You name it, you assign something to it, and later you can use that name to retrieve the value.

```python
age = 25          # A box named "age" containing the number 25
name = "Gaurav"   # A box named "name" containing the text Gaurav
is_student = True # A box named "is_student" containing True (yes/no value)
```

The `=` sign is NOT "equals" in the math sense. It means **"put this value into this box"**.

---

### 3.2 Data Types — What Kind of Value Is in the Box?

| Type | Python Name | Example | What It Is |
|------|-------------|---------|------------|
| Whole number | `int` | `42`, `0`, `-5` | Integer — no decimals |
| Decimal number | `float` | `3.14`, `99.5` | Floating-point — has decimals |
| Text | `str` | `"hello"`, `"churn"` | String — text in quotes |
| True/False | `bool` | `True`, `False` | Boolean — a yes/no value |
| Nothing | `NoneType` | `None` | Absence of a value |

---

### 3.3 Lists — Ordered Collections

A **list** is a box that can hold multiple values in order, separated by commas, wrapped in square brackets `[ ]`.

```python
fruits = ["apple", "banana", "mango"]
numbers = [10, 20, 30, 40]

# Access by position (positions start at 0, not 1!)
print(fruits[0])   # prints "apple"
print(fruits[2])   # prints "mango"
print(len(fruits)) # prints 3 — how many items
```

---

### 3.4 Dictionaries — Key-Value Stores

A **dictionary** is like a real dictionary: you look up a **key** and get its **value**. Uses curly braces `{ }`.

```python
customer = {
    "name": "Gaurav",
    "age": 25,
    "monthly_bill": 799.0
}

print(customer["name"])         # prints "Gaurav"
print(customer["monthly_bill"]) # prints 799.0
```

---

### 3.5 Functions — Reusable Sets of Instructions

A **function** is a named block of code you can run by calling its name. You define it once with `def`, then call it many times.

```python
# DEFINING a function
def greet(name):
    message = "Hello, " + name
    return message        # "return" sends a value back to whoever called this

# CALLING the function
result = greet("Gaurav")
print(result)  # prints "Hello, Gaurav"
```

- `def` = "define a new function"
- `(name)` = the function's **input(s)** (called parameters)
- `return` = what the function sends back as its **output**

---

### 3.6 If / Else — Making Decisions

```python
age = 20

if age >= 18:
    print("You can vote")
else:
    print("Too young to vote")
```

Python uses **indentation** (spaces/tabs at the start of a line) to know what belongs inside an `if`. This is critical — wrong indentation = broken code.

---

### 3.7 Loops — Repeating Actions

```python
# For loop — repeat for each item in a list
for fruit in ["apple", "banana", "mango"]:
    print(fruit)
# prints: apple, then banana, then mango
```

---

### 3.8 Import — Borrowing Tools From Other Files

Python has a huge library of pre-built tools. `import` loads them.

```python
import math          # loads Python's math tools
print(math.sqrt(16)) # prints 4.0  (square root)
```

`from X import Y` = import only the specific tool `Y` from the library `X`.

---

### 3.9 Try / Except — Handling Errors Gracefully

```python
try:
    result = 10 / 0        # This crashes normally (division by zero)
except ZeroDivisionError:
    result = 0             # But we "catch" the error and handle it
print(result)              # prints 0 — no crash!
```

---

### 3.10 F-Strings — Easy Text Formatting

F-strings let you embed variables directly in text by putting `f` before the quotes.

```python
name = "Gaurav"
score = 87.5

print(f"Hello {name}, your score is {score:.1f}%")
# prints: Hello Gaurav, your score is 87.5%
# The :.1f means "show 1 decimal place"
```

---

### 3.11 Classes and Objects (brief intro)

A **class** is a blueprint. An **object** is something made from that blueprint.

```python
# Like: "RandomForestClassifier" is a class — a blueprint for an AI brain.
# model = RandomForestClassifier(...) creates one actual brain object from that blueprint.
```

You call methods (functions that belong to a class) with a dot:
```python
model.fit(data)    # "fit" is a method — train the model
model.predict(X)   # "predict" is a method — ask the model for a prediction
```

---

## 4. File 1 — `requirements.txt` Explained Line by Line

```text
scikit-learn>=1.3
pandas>=2.0
numpy>=1.24
joblib>=1.3
flask>=2.3
```

**What is `requirements.txt`?**
It is a shopping list for Python. When you run `pip install -r requirements.txt`, Python goes to the internet and downloads every library listed here.

**`pip`** = Python's package installer (like an app store for Python tools).

**`>=1.3`** means "version 1.3 or newer." This prevents installing an outdated version that might not work.

---

| Library | What it Does | Real-World Analogy |
|---------|-------------|-------------------|
| `scikit-learn` | Contains all the machine learning tools: splitting data, training models, measuring accuracy | A full toolkit of AI algorithms |
| `pandas` | Handles tables of data (like Excel in Python) | Microsoft Excel, but in code |
| `numpy` | Handles fast math on large lists of numbers | A calculator that works on thousands of numbers at once |
| `joblib` | Saves and loads Python objects (like models) to/from disk | Save-file functionality in a video game |
| `flask` | Creates a web server so your model can respond to HTTP requests | A restaurant kitchen that receives and responds to orders |

---

## 5. File 2 — `train.py` Explained Line by Line

This is the **training script**. You run it once. It creates the AI brain.

---

### Lines 1–8: The Docstring (Description Comment)

```python
"""
train.py — Train, evaluate, and save a churn-classification model.
...
"""
```

**`""" ... """`** = a **docstring** (documentation string). Triple quotes let you write multi-line comments. Python ignores these — they're notes for humans reading the code.

---

### Lines 10–19: Imports (Loading the Tools)

```python
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
```

**Line by line:**

- `import json` — loads Python's built-in JSON tool. **JSON** (JavaScript Object Notation) is a universal format for storing data as text (like a dictionary written in a file).
- `import time` — loads Python's built-in time tool. Used here to measure how long training takes.
- `import joblib` — loads the joblib library for saving/loading the model to disk.
- `import numpy as np` — loads NumPy and gives it a nickname `np`. Now you type `np.something` instead of `numpy.something`. A **nickname** (alias) saves typing.
- `import pandas as pd` — loads Pandas with nickname `pd`.
- `from sklearn.ensemble import RandomForestClassifier` — from the scikit-learn library (`sklearn`), from its `ensemble` sub-section, import only the `RandomForestClassifier` tool.
  - **Random Forest** = an AI algorithm that creates hundreds of decision trees and combines their votes to make predictions.
- `from sklearn.metrics import classification_report, confusion_matrix, accuracy_score` — import 3 tools that measure how good our model is:
  - `accuracy_score` = "What % of predictions were correct?"
  - `classification_report` = detailed breakdown of precision, recall, F1
  - `confusion_matrix` = a table showing where the model got confused
- `from sklearn.model_selection import train_test_split` — splits data into training and testing portions.
- `from sklearn.preprocessing import StandardScaler` — a tool that **normalizes** numbers (makes them all comparable in scale).

---

### Lines 21–32: Constants (Fixed Settings)

```python
RANDOM_STATE = 42
MODEL_PATH = "model.joblib"
SCALER_PATH = "scaler.joblib"
METRICS_PATH = "metrics.json"

FEATURE_NAMES = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "num_support_tickets",
    "contract_type",
]
```

**Constants** = variables written in ALL_CAPS. By convention, ALL_CAPS means "don't change this value — it's fixed."

- `RANDOM_STATE = 42` — a "seed" for random number generation. When you give a seed, random processes become **reproducible** — you get the same random numbers every time. `42` is used traditionally (a joke reference to *The Hitchhiker's Guide to the Galaxy*).
- `MODEL_PATH = "model.joblib"` — the filename where the trained model will be saved.
- `SCALER_PATH = "scaler.joblib"` — the filename where the scaler will be saved.
- `METRICS_PATH = "metrics.json"` — the filename where performance scores will be saved.
- `FEATURE_NAMES` = a list of the 5 data columns (inputs) we'll feed into the model:
  - `tenure_months` — how many months the customer has been a subscriber
  - `monthly_charges` — how much they pay per month
  - `total_charges` — total money paid so far
  - `num_support_tickets` — how many complaints/support calls they've made
  - `contract_type` — 0 = month-to-month, 1 = one-year, 2 = two-year contract

---

### Lines 35–71: The `load_data()` Function

```python
def load_data(n_samples: int = 2000) -> pd.DataFrame:
```

**Breaking this apart:**
- `def load_data(...)` = define a function named `load_data`
- `n_samples: int = 2000` = a parameter named `n_samples`. The `: int` says "this should be a whole number." The `= 2000` is the **default value** — if you don't pass a value, it uses 2000.
- `-> pd.DataFrame` = this function will **return** a pandas DataFrame (a table of data). The `->` is a **type hint** — a label telling you what type of data comes out.

---

```python
rng = np.random.default_rng(RANDOM_STATE)
```

- `np.random.default_rng(42)` = creates a **random number generator** object. Think of it like a dice-roller that always rolls the same sequence of dice because we gave it the same starting seed (42).
- The result is stored in `rng` (short for "random number generator").

---

```python
tenure_months = rng.integers(0, 72, n_samples)
```

- `rng.integers(0, 72, 2000)` = generate 2000 random whole numbers between 0 and 71 (inclusive of 0, exclusive of 72). Represents how many months each fake customer has been subscribed (0 to 71 months = up to 6 years).

---

```python
monthly_charges = rng.uniform(20, 120, n_samples)
```

- `rng.uniform(20, 120, 2000)` = generate 2000 random **decimal** numbers between 20.0 and 120.0. Represents monthly bills between ₹20 and ₹120 (or whatever currency).

---

```python
total_charges = tenure_months * monthly_charges * rng.uniform(0.85, 1.0, n_samples)
```

- Multiplies tenure × monthly charges to estimate total paid, then multiplies by a random factor between 0.85 and 1.0 (simulating slight irregularities — discounts, upgrades, etc.).
- **Asterisk `*`** = multiplication in Python.

---

```python
num_support_tickets = rng.poisson(1.5, n_samples)
```

- `rng.poisson(1.5, 2000)` = generates random whole numbers using a **Poisson distribution** — a pattern where most people have 0-2 tickets, a few have 3-4, very few have more. The `1.5` is the average. This is realistic for complaint counts.

---

```python
contract_type = rng.choice([0, 1, 2], n_samples, p=[0.55, 0.25, 0.20])
```

- `rng.choice(...)` = randomly pick from `[0, 1, 2]` (three contract types) for 2000 customers.
- `p=[0.55, 0.25, 0.20]` = the **probabilities**. 55% chance of picking 0 (month-to-month), 25% chance of 1 (one-year), 20% chance of 2 (two-year). The total must add up to 1.0 (100%).

---

```python
risk = (
    -0.04 * tenure_months
    + 0.015 * monthly_charges
    + 0.35 * num_support_tickets
    - 0.9 * contract_type
    + rng.normal(0, 1.2, n_samples)
)
```

**This is the core business logic — encoding real-world knowledge:**

- `-0.04 * tenure_months` — the longer a customer stays, the **less likely** to churn (negative contribution to risk). Loyal customers are happy.
- `+ 0.015 * monthly_charges` — the higher the bill, the **more likely** to churn (positive risk).
- `+ 0.35 * num_support_tickets` — more complaints = more likely to leave.
- `- 0.9 * contract_type` — longer contracts strongly **reduce** churn risk. Someone locked in a 2-year contract is much less likely to leave than a month-to-month customer.
- `+ rng.normal(0, 1.2, n_samples)` — adds random **noise**. Real life isn't perfectly predictable. `rng.normal(0, 1.2)` generates random numbers centered around 0 (the mean) with spread of 1.2 (the standard deviation).

The final `risk` is a big list of 2000 numbers — one per customer. A high positive number = high churn risk. A high negative number = low churn risk.

---

```python
churn_prob = 1 / (1 + np.exp(-risk))
```

This is the **sigmoid function** (also called logistic function). It converts any number (from -infinity to +infinity) into a value between 0 and 1, which we interpret as a probability.

- If `risk = 3` (high risk) → `churn_prob ≈ 0.95` (95% chance of churning)
- If `risk = -3` (low risk) → `churn_prob ≈ 0.05` (5% chance of churning)
- `np.exp(x)` = mathematical "e to the power of x" (e ≈ 2.718)

---

```python
churn = (rng.uniform(0, 1, n_samples) < churn_prob).astype(int)
```

- `rng.uniform(0, 1, 2000)` = generate 2000 random numbers between 0 and 1 (like rolling a die to get a probability).
- `< churn_prob` = compare each random number to the customer's churn probability. If the random number is less, the customer churns.
  - A customer with `churn_prob = 0.9` has a 90% chance that the random roll is less than 0.9 → mostly churns.
  - A customer with `churn_prob = 0.1` has only 10% chance → rarely churns.
- `.astype(int)` = converts `True/False` to `1/0` (integers). True → 1 (churned), False → 0 (stayed).

---

```python
return pd.DataFrame({
    "tenure_months": tenure_months,
    "monthly_charges": monthly_charges.round(2),
    "total_charges": total_charges.round(2),
    "num_support_tickets": num_support_tickets,
    "contract_type": contract_type,
    "churn": churn,
})
```

- `pd.DataFrame({...})` = creates a **table** (like an Excel spreadsheet) from the dictionary. Each key becomes a column name, each list becomes a column.
- `.round(2)` = round to 2 decimal places (e.g., 45.678 → 45.68).
- `return` = send this table back to whoever called `load_data()`.

---

### Lines 74–146: The `main()` Function (The Entire Training Pipeline)

```python
def main():
```

The main function is the **orchestrator** — it calls all the other pieces in the right order.

---

```python
print("Loading data...")
df = load_data()
print(f"  {len(df)} rows, churn rate: {df['churn'].mean():.1%}")
```

- `print("...")` = display text in the terminal.
- `df = load_data()` = call the function we just wrote, get the table, store it in `df` (short for "dataframe").
- `len(df)` = number of rows (customers) — should be 2000.
- `df['churn'].mean()` = average of the churn column (all 0s and 1s). Since churn is 0 or 1, the mean equals the percentage of churners. `:.1%` formats it as a percentage with 1 decimal place, e.g., `0.524` → `52.4%`.

---

```python
X = df[FEATURE_NAMES]
y = df["churn"]
```

In machine learning:
- **X** = **inputs** (the features / columns the model studies to learn patterns). Named "X" by convention.
- **y** = **output** (the target / label — what we're trying to predict). Named "y" by convention.

`df[FEATURE_NAMES]` = from the table `df`, grab only the 5 feature columns. This is called **column selection**.

---

### The Train/Val/Test Split

```python
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=RANDOM_STATE, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=RANDOM_STATE, stratify=y_temp
)
```

**Why split the data?** Imagine studying for an exam using the same questions that will be on the exam — you'd memorize answers, not actually understand the material. A model must be tested on data it has never seen.

We split 2000 customers into three groups:
- **Training set** (1400 customers, 70%) — the model **learns** from these.
- **Validation set** (300 customers, 15%) — we check progress during development, detect overfitting.
- **Test set** (300 customers, 15%) — the **final exam**. The model never touches this during training.

**How the code works:**

**First split**: `test_size=0.30` = take 30% for temporary holding (`X_temp`), keep 70% for training (`X_train`).

**Second split**: Split the 30% in half → 15% validation (`X_val`), 15% test (`X_test`).

`stratify=y` = ensure each split has the same **proportion** of churners. If 50% of all customers churn, then 50% of training, validation, AND test sets also churn. Without this, random chance could put almost all churners in one group.

The function returns **4 values** at once — Python allows functions to return multiple things separated by commas, and you unpack them with `a, b, c, d = function()`.

---

### Scaling the Features

```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)
```

**Why scale?** Our features are on very different scales:
- `tenure_months` ranges 0–71
- `monthly_charges` ranges 20–120
- `total_charges` can be thousands

An algorithm might think `total_charges` is more important simply because its numbers are bigger. Scaling fixes this.

`StandardScaler` transforms each column to have **mean = 0** and **standard deviation = 1**. Now all features are on the same playing field.

- `scaler.fit_transform(X_train)` — **learn** the mean and standard deviation FROM training data, THEN apply the transformation. The scaler "remembers" these statistics.
- `scaler.transform(X_val)` — apply the SAME transformation (using training statistics). We do NOT fit again — that would be cheating, because we'd be peeking at validation data.
- `scaler.transform(X_test)` — same, using training statistics.

---

### Training the Model

```python
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    min_samples_leaf=5,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)
t0 = time.perf_counter()
model.fit(X_train_scaled, y_train)
train_time = time.perf_counter() - t0
print(f"  trained in {train_time:.2f}s")
```

**`RandomForestClassifier`** = the AI model. A "Random Forest" is literally a forest of decision trees.

A **decision tree** is like a flowchart:
```
Is tenure > 24 months?
  YES → Is contract_type = 2?
          YES → Predict: won't churn
          NO  → Predict: might churn
  NO  → Is monthly_charges > 80?
          YES → Predict: will churn
          NO  → Predict: uncertain
```

A Random Forest makes 200 such trees, each slightly different (randomized), and takes a **majority vote** among all 200 trees for the final prediction. This is called **ensemble learning**.

**Parameters explained:**
- `n_estimators=200` — build 200 trees. More trees = more stable predictions, but slower.
- `max_depth=8` — each tree can have at most 8 levels deep. Deeper = more complex = risks memorizing noise.
- `min_samples_leaf=5` — a leaf (end node of the tree) must have at least 5 customers to exist. Prevents the tree from making rules for just 1 customer.
- `n_jobs=-1` — use all available CPU cores to train in parallel (faster).

```python
t0 = time.perf_counter()
model.fit(X_train_scaled, y_train)
train_time = time.perf_counter() - t0
```

- `time.perf_counter()` = records the current time with high precision (in seconds).
- `model.fit(X_train_scaled, y_train)` — **THE TRAINING STEP**. This is where the model actually learns from 1400 customers. `.fit()` is the method that does the learning.
- `train_time = time.perf_counter() - t0` — time elapsed = time after training minus time before training.

---

### Evaluating the Model

```python
val_preds = model.predict(X_val_scaled)
val_acc = accuracy_score(y_val, val_preds)
print(f"  validation accuracy: {val_acc:.4f}")
```

- `model.predict(X_val_scaled)` — the model makes predictions on 300 validation customers it has never seen. Returns a list of 0s and 1s.
- `accuracy_score(y_val, val_preds)` — compares the real answers (`y_val`) to the model's guesses (`val_preds`). Returns the fraction that were correct (e.g., `0.66` = 66% accurate).

```python
test_preds = model.predict(X_test_scaled)
test_acc = accuracy_score(y_test, test_preds)
report = classification_report(y_test, test_preds, output_dict=True)
cm = confusion_matrix(y_test, test_preds)
```

**Test evaluation** — the final, honest performance measurement.

- `classification_report(...)` — detailed table with precision, recall, F1:
  - **Precision**: Of all the customers the model said "will churn", what % actually did churn?
  - **Recall**: Of all the customers who actually churned, what % did the model catch?
  - **F1 Score**: A single combined score balancing precision and recall.
- `output_dict=True` — return the report as a Python dictionary (so we can extract numbers from it).
- `confusion_matrix(...)` — a 2×2 table:

```
                 Predicted: Stay | Predicted: Churn
Actual: Stay   [     135        |       42         ]   ← 42 false alarms
Actual: Churn  [      63        |       60         ]   ← missed 63 real churners
```

---

### Saving the Model and Scaler

```python
joblib.dump(model, MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)
```

- `joblib.dump(object, filename)` — **serializes** (converts) the Python object into bytes and writes it to a file.
- Both the model and scaler are saved because the API needs them together. When a new customer arrives, the API must scale their data the exact same way training data was scaled — so it needs the same scaler.

---

### Saving the Metrics

```python
metrics = {
    "test_accuracy": round(test_acc, 4),
    "val_accuracy": round(val_acc, 4),
    "precision_class1": round(report["1"]["precision"], 4),
    "recall_class1": round(report["1"]["recall"], 4),
    "f1_class1": round(report["1"]["f1-score"], 4),
    "confusion_matrix": cm.tolist(),
    "train_samples": len(X_train),
    "test_samples": len(X_test),
    "feature_names": FEATURE_NAMES,
}
with open(METRICS_PATH, "w") as f:
    json.dump(metrics, f, indent=2)
```

- `round(number, 4)` — round to 4 decimal places.
- `report["1"]["precision"]` — access the classification report dictionary. `"1"` means "class 1 = churn". `"precision"` extracts that specific metric.
- `cm.tolist()` — converts the numpy matrix to a regular Python list (needed for JSON).
- `with open(METRICS_PATH, "w") as f:` — open the file for writing (`"w"` mode). The `with` statement automatically closes the file when done, even if an error occurs.
- `json.dump(metrics, f, indent=2)` — write the `metrics` dictionary as a JSON file. `indent=2` adds nice indentation (readability).

---

### Lines 149–150: The Entry Point

```python
if __name__ == "__main__":
    main()
```

**This is the most important Python pattern to understand.** Every Python file can either be:
1. **Run directly**: `python train.py` → `__name__` becomes `"__main__"` → this condition is True → `main()` runs.
2. **Imported by another file**: `import train` → `__name__` becomes `"train"` → this condition is False → `main()` does NOT auto-run.

This pattern lets you write code that works both ways.

---

## 6. File 3 — `app.py` Explained Line by Line

This is the **serving script**. After training, you run this to create a live API.

---

### Lines 14–20: Imports

```python
import logging
import time
from collections import deque

import joblib
import numpy as np
from flask import Flask, jsonify, request
```

- `import logging` — Python's built-in logging system. Better than `print()` because it adds timestamps and severity levels (INFO, WARNING, ERROR).
- `from collections import deque` — imports `deque` (pronounced "deck"). A **deque** (double-ended queue) is a special list with a **maximum size**. When it's full and you add a new item, the oldest item is automatically removed. Perfect for tracking "the last 500 requests."
- `from flask import Flask, jsonify, request` — imports 3 things from Flask:
  - `Flask` — the class to create a web server
  - `jsonify` — converts a Python dictionary to a JSON response
  - `request` — represents the incoming HTTP request (gives access to JSON body, headers, etc.)

---

### Lines 22–28: Setup

```python
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
```

- `logging.basicConfig(...)` — configure how log messages look:
  - `level=logging.INFO` — show INFO, WARNING, and ERROR messages (not DEBUG, which is more verbose).
  - `format="%(asctime)s [%(levelname)s] %(message)s"` — example output: `2026-09-22 14:30:01 [INFO] Model loaded successfully.`
- `logger = logging.getLogger(__name__)` — create a logger for this specific file. `__name__` is automatically `"app"` when this file runs.
- `app = Flask(__name__)` — create the Flask web application. This one object manages all your web routes and handles incoming requests.

---

### Lines 33–40: Feature Specification

```python
FEATURE_SPEC = {
    "tenure_months": (int, float),
    "monthly_charges": (int, float),
    "total_charges": (int, float),
    "num_support_tickets": (int, float),
    "contract_type": (int,),
}
FEATURE_ORDER = list(FEATURE_SPEC.keys())
```

- `FEATURE_SPEC` — a dictionary defining what **type** each input field must be. `(int, float)` means "either an integer or a float is acceptable." `(int,)` (with comma) means "only integers allowed."
- `FEATURE_ORDER = list(FEATURE_SPEC.keys())` — `.keys()` returns all dictionary keys (`"tenure_months"`, `"monthly_charges"`, etc.). `list(...)` converts that to an ordered list. This ensures we always feed features to the model in the same order as during training.

---

### Lines 43–53: Loading the Model at Startup

```python
try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    MODEL_LOADED = True
    logger.info("Model and scaler loaded successfully.")
except FileNotFoundError:
    model, scaler = None, None
    MODEL_LOADED = False
    logger.error("model.joblib / scaler.joblib not found. Run `python train.py` first.")
```

- `try:` — attempt the risky code inside.
- `joblib.load(MODEL_PATH)` — load the saved model file from disk. This is the reverse of `joblib.dump` — it reads bytes and reconstructs the Python object.
- `MODEL_LOADED = True` — a flag (True/False variable) we'll check in every endpoint.
- `except FileNotFoundError:` — if the file doesn't exist (e.g., you forgot to run `train.py`), catch the error.
- `model, scaler = None, None` — set both to `None` (nothing). Assigning two variables at once with a comma.
- `logger.error(...)` — log an ERROR level message (more urgent than INFO).

**Why load at startup?** Loading a model takes time. If you loaded it inside the `/predict` route, every single request would be slow. Load once → serve fast.

---

### Lines 60–62: Monitoring Variables

```python
_LATENCY_WINDOW = deque(maxlen=500)
_REQUEST_COUNT = 0
_ERROR_COUNT = 0
```

- `_LATENCY_WINDOW` — a deque that stores the last 500 response times. When the 501st value is added, the 1st is automatically dropped.
- `_REQUEST_COUNT` — counts how many successful predictions were served.
- `_ERROR_COUNT` — counts how many requests failed for any reason.
- The leading underscore `_` is a Python **convention** meaning "this is an internal/private variable — don't touch it from outside."

---

### Lines 65–88: The Input Validation Function

```python
def _validate_input(payload: dict):
    """Returns (cleaned_values_list, error_message_or_None)."""
```

This function checks whether incoming customer data from an API request is valid before feeding it to the model.

```python
if not isinstance(payload, dict):
    return None, "Request body must be a JSON object."
```

- `isinstance(payload, dict)` — checks if `payload` is a dictionary. `not isinstance(...)` = "if it is NOT a dict."
- `return None, "..."` — return two values: `None` (no valid data) and an error message. Python lets functions return multiple values.

```python
missing = [f for f in FEATURE_ORDER if f not in payload]
if missing:
    return None, f"Missing required fields: {missing}"
```

- `[f for f in FEATURE_ORDER if f not in payload]` — a **list comprehension**. It's a compact loop: "make a list of every field name `f` from `FEATURE_ORDER` where `f` is not in the incoming `payload`."
  - Translated: "Find any required fields that are missing from the request."
- `if missing:` — if the `missing` list is not empty (i.e., some fields are absent), return an error.

```python
values = []
for field in FEATURE_ORDER:
    val = payload[field]
    if not isinstance(val, FEATURE_SPEC[field]) or isinstance(val, bool):
        return None, f"Field '{field}' must be numeric."
    values.append(float(val))
```

- `values = []` — start with an empty list.
- `for field in FEATURE_ORDER:` — loop through each expected field name.
- `val = payload[field]` — get the value submitted for this field.
- `not isinstance(val, FEATURE_SPEC[field])` — check if the value is not the expected type.
- `or isinstance(val, bool)` — **important gotcha**: in Python, `True` and `False` are technically integers (True=1, False=0). So we must explicitly reject booleans. `isinstance(True, int)` returns `True` in Python — this special check catches that trap.
- `values.append(float(val))` — `.append()` adds an item to the end of a list. Convert `val` to a float (decimal number) for consistency.

```python
contract_type = payload["contract_type"]
if contract_type not in (0, 1, 2):
    return None, "Field 'contract_type' must be 0, 1, or 2."

if payload["tenure_months"] < 0 or payload["monthly_charges"] < 0:
    return None, "tenure_months and monthly_charges must be non-negative."

return values, None
```

- `if contract_type not in (0, 1, 2):` — `(0, 1, 2)` is a **tuple** (immutable list). `not in` checks if `contract_type` is none of those valid values.
- `< 0` — less than zero. Tenure and monthly charges can't be negative.
- Final `return values, None` — if all checks pass: return the clean values list AND `None` for error (meaning no error).

---

### Lines 91–98: The `/health` Endpoint

```python
@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "ok" if MODEL_LOADED else "degraded",
            "model_loaded": MODEL_LOADED,
        }
    ), (200 if MODEL_LOADED else 503)
```

- `@app.route("/health", methods=["GET"])` — this is a **decorator**. The `@` symbol means "this decorator modifies the function below." It tells Flask: "when someone sends a GET request to `/health`, call the `health()` function."
  - **HTTP GET** = a request to retrieve information (like opening a webpage).
  - **HTTP POST** = a request to send data (like submitting a form).
- `jsonify({...})` — converts the dictionary to a proper JSON HTTP response.
- `"ok" if MODEL_LOADED else "degraded"` — a **ternary expression** (one-line if/else). If `MODEL_LOADED` is True, use `"ok"`, otherwise use `"degraded"`.
- `, (200 if MODEL_LOADED else 503)` — Flask allows returning `(response, status_code)` as a tuple.
  - **HTTP 200** = Success (OK)
  - **HTTP 503** = Service Unavailable (model not loaded)

---

### Lines 101–149: The `/predict` Endpoint

```python
@app.route("/predict", methods=["POST"])
def predict():
    global _REQUEST_COUNT, _ERROR_COUNT
```

- `methods=["POST"]` — only accepts POST requests (clients send data here, not just retrieve).
- `global _REQUEST_COUNT, _ERROR_COUNT` — tells Python: "when I use `_REQUEST_COUNT` and `_ERROR_COUNT` here, I mean the global variables defined at the top of the file — not new local ones." Without `global`, Python would create local variables and the global counters wouldn't change.

```python
if not MODEL_LOADED:
    _ERROR_COUNT += 1
    return jsonify({"error": "Model not loaded on server."}), 503
```

- Guard clause: if the model didn't load, immediately return a 503 error.
- `_ERROR_COUNT += 1` — add 1 to the counter. `+= 1` is shorthand for `_ERROR_COUNT = _ERROR_COUNT + 1`.

```python
start = time.perf_counter()
```

Record the start time — we'll measure how long the prediction takes.

```python
payload = request.get_json(silent=True)
if payload is None:
    _ERROR_COUNT += 1
    return jsonify({"error": "Request body must be valid JSON."}), 400
```

- `request.get_json(silent=True)` — read the request body and parse it as JSON. `silent=True` means "if it fails (invalid JSON), return `None` instead of crashing."
- **HTTP 400** = Bad Request (client sent malformed data).

```python
values, err = _validate_input(payload)
if err:
    _ERROR_COUNT += 1
    logger.info(f"Rejected prediction request: {err}")
    return jsonify({"error": err}), 400
```

- Call our validation function. It returns two things — store them in `values` and `err`.
- If `err` is not `None` (i.e., there was a validation error), log it and return 400.

```python
try:
    X = np.array(values).reshape(1, -1)
    X_scaled = scaler.transform(X)
    prediction = int(model.predict(X_scaled)[0])
    proba = model.predict_proba(X_scaled)[0]
    confidence = float(proba[prediction])
except Exception as exc:
    _ERROR_COUNT += 1
    logger.exception("Prediction failed")
    return jsonify({"error": "Internal error during prediction."}), 500
```

- `np.array(values)` — convert the list of 5 numbers to a NumPy array.
- `.reshape(1, -1)` — reshape from `[a, b, c, d, e]` (a 1D array of 5 numbers) to `[[a, b, c, d, e]]` (a 2D array with 1 row and 5 columns). The model expects a 2D input (a table, even if it's one row). `-1` means "figure out this dimension automatically."
- `scaler.transform(X)` — scale the input using the same statistics learned during training.
- `model.predict(X_scaled)[0]` — get the prediction (0 or 1). The `[0]` extracts the first (only) element from the returned array.
- `int(...)` — convert to a plain Python integer (from NumPy integer type).
- `model.predict_proba(X_scaled)[0]` — get probability scores for both classes. Returns something like `[0.18, 0.82]` — 18% chance of class 0 (stay), 82% chance of class 1 (churn).
- `proba[prediction]` — get the probability for the predicted class. If `prediction = 1`, this gives `proba[1] = 0.82`.
- `except Exception as exc:` — catch ANY exception (broader than FileNotFoundError). **HTTP 500** = Internal Server Error.

```python
latency_ms = (time.perf_counter() - start) * 1000
_LATENCY_WINDOW.append(latency_ms)
_REQUEST_COUNT += 1
```

- `time.perf_counter() - start` = elapsed time in seconds.
- `* 1000` = convert to milliseconds (1 second = 1000 milliseconds).
- `.append(latency_ms)` — add this request's time to the monitoring window.

```python
return jsonify({
    "churn_prediction": prediction,
    "churn_label": "will_churn" if prediction == 1 else "will_stay",
    "confidence": round(confidence, 4),
    "latency_ms": round(latency_ms, 2),
}), 200
```

The final JSON response. Example:
```json
{
  "churn_prediction": 1,
  "churn_label": "will_churn",
  "confidence": 0.8241,
  "latency_ms": 15.42
}
```

---

### Lines 152–171: The `/stats` Endpoint

```python
@app.route("/stats", methods=["GET"])
def stats():
    if not _LATENCY_WINDOW:
        return jsonify(
            {"request_count": _REQUEST_COUNT, "error_count": _ERROR_COUNT, "note": "no requests yet"}
        )

    latencies = sorted(_LATENCY_WINDOW)
    p50 = latencies[int(len(latencies) * 0.50)]
    p95 = latencies[min(int(len(latencies) * 0.95), len(latencies) - 1)]
```

- `if not _LATENCY_WINDOW:` — if the deque is empty (no requests yet), return early with a note.
- `sorted(_LATENCY_WINDOW)` — sort all latency values from smallest to largest. A sorted list is required to compute percentiles.
- **Percentile**: The p50 (50th percentile) is the value where 50% of requests are faster. The p95 means 95% of requests are faster than this.
- `int(len(latencies) * 0.50)` — multiply count by 0.50 and round down to get the index of the middle value.
- `min(..., len(latencies) - 1)` — ensure we don't go past the end of the list.

---

### Lines 174–175: Starting the Server

```python
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
```

- `app.run(...)` — start the Flask web server.
- `host="0.0.0.0"` — listen on all network interfaces (not just localhost). This means other devices on your network could also reach it.
- `port=5000` — the port number. You access it in a browser at `http://localhost:5000`.
- `debug=False` — don't run in debug mode in production (debug mode auto-reloads on changes and shows detailed error pages — not safe for live systems).

---

## 7. File 4 — `metrics.json` Explained

```json
{
  "test_accuracy": 0.65,
  "val_accuracy": 0.66,
  "precision_class1": 0.5882,
  "recall_class1": 0.4878,
  "f1_class1": 0.5333,
  "confusion_matrix": [[135, 42], [63, 60]],
  "train_samples": 1400,
  "test_samples": 300,
  "feature_names": ["tenure_months", "monthly_charges", "total_charges", "num_support_tickets", "contract_type"]
}
```

This file is written by `train.py` and is a permanent record of how well the model performed.

| Key | Value | Meaning |
|-----|-------|---------|
| `test_accuracy` | 0.65 | 65% of test predictions were correct |
| `val_accuracy` | 0.66 | 66% accuracy on the validation set |
| `precision_class1` | 0.5882 | Of customers predicted to churn, 58.8% actually did |
| `recall_class1` | 0.4878 | The model caught 48.8% of all actual churners |
| `f1_class1` | 0.5333 | Balanced score combining precision & recall |
| `confusion_matrix` | [[135,42],[63,60]] | True stays=135, false alarms=42, missed churners=63, caught churners=60 |
| `train_samples` | 1400 | Training set size |
| `test_samples` | 300 | Test set size |
| `feature_names` | [...] | Exact feature list and order used |

**Why is accuracy only 65%?** The data was generated with intentional noise (`rng.normal(0, 1.2, ...)`). A RandomForest can't do better than the signal in the data allows. 65% on deliberately noisy synthetic data is honest and expected. On real, clean customer data, you'd typically see 80–90%+.

---

## 8. How to Run It: Step-by-Step

### Prerequisites (Do Once)

1. Install Python from [python.org](https://python.org) — pick 3.10 or newer.
2. Open a terminal (Command Prompt or PowerShell on Windows).

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Train the Model

```bash
python train.py
```

After running, these new files appear in your folder:
- `model.joblib` — the trained AI brain
- `scaler.joblib` — the saved feature scaler
- `metrics.json` — the performance report

### Step 3: Start the API Server

```bash
python app.py
```

You'll see:
```
[INFO] Model and scaler loaded successfully.
 * Running on http://0.0.0.0:5000
```

### Step 4: Test It

Open a new terminal and run:

**Health check:**
```bash
curl http://localhost:5000/health
```

**Prediction (high-risk customer):**
```bash
curl -X POST http://localhost:5000/predict -H "Content-Type: application/json" -d "{\"tenure_months\": 2, \"monthly_charges\": 105.0, \"total_charges\": 210.0, \"num_support_tickets\": 6, \"contract_type\": 0}"
```

**Stats:**
```bash
curl http://localhost:5000/stats
```

---

## 9. Glossary of Every Term Used

| Term | Definition |
|------|-----------|
| **Accuracy** | Percentage of total predictions that were correct |
| **API** | Application Programming Interface — a way for programs to talk to each other over the internet |
| **append** | Add an item to the end of a list |
| **Array** | An ordered collection of numbers (NumPy's version of a list, optimized for math) |
| **Bool / Boolean** | A value that is either `True` or `False` |
| **churn** | A customer leaving / cancelling a subscription |
| **class** | A blueprint for creating objects in Python |
| **Classification** | Predicting which category something belongs to (churn vs. stay) |
| **confusion matrix** | A table showing correct vs. incorrect predictions for each class |
| **constant** | A variable that doesn't change, written in ALL_CAPS by convention |
| **DataFrame** | A table of data with named columns (pandas concept) |
| **decorator** | A function modifier using the `@` symbol in Python |
| **default value** | The value used when a function argument is not provided |
| **deque** | A list with a max size; oldest items auto-removed when full |
| **dictionary** | A Python collection of key-value pairs using `{ }` |
| **docstring** | A comment inside `""" """` that describes a function or file |
| **ensemble** | Combining multiple models (trees) to make better predictions |
| **F1 Score** | A single metric combining precision and recall |
| **feature** | An input variable used to make predictions |
| **FileNotFoundError** | A Python error raised when a file doesn't exist |
| **fit** | The process of a model learning from training data |
| **Flask** | A Python library for building web servers and APIs |
| **float** | A decimal number in Python (e.g., 3.14) |
| **f-string** | A string with embedded variables: `f"Hello {name}"` |
| **global** | A keyword to access a variable defined outside the current function |
| **HTTP** | HyperText Transfer Protocol — the language of the web |
| **HTTP 200** | Success response |
| **HTTP 400** | Bad request — client sent invalid data |
| **HTTP 500** | Internal server error — something crashed on the server |
| **HTTP 503** | Service unavailable — the server is not ready |
| **import** | Load a library or module into your program |
| **indentation** | Spaces at the start of a line — Python uses this instead of `{}` braces |
| **int** | A whole number in Python (no decimals) |
| **isinstance** | A function that checks if a variable is a certain type |
| **JSON** | JavaScript Object Notation — a universal data format (like a Python dictionary saved as text) |
| **joblib** | A library for saving and loading Python objects to files |
| **label** | The answer/output we're trying to predict (churn=1, stay=0) |
| **latency** | How long it takes to respond to a request (measured in milliseconds) |
| **list** | An ordered collection of items using `[ ]` |
| **list comprehension** | A one-line compact way to create a list: `[x for x in items if condition]` |
| **logging** | A system for recording events and errors with timestamps |
| **method** | A function that belongs to an object/class, called with a dot: `object.method()` |
| **model** | A mathematical function that learned patterns from data to make predictions |
| **None** | Python's way of saying "nothing" / "no value" |
| **noise** | Random variation in data that doesn't represent real patterns |
| **numpy (np)** | A library for fast mathematical operations on arrays |
| **object** | An instance of a class — created from a blueprint |
| **overfitting** | When a model memorizes training data instead of learning general patterns |
| **pandas (pd)** | A library for handling tables of data |
| **parameter** | An input variable in a function definition |
| **percentile** | A value below which a certain % of data falls. p95 = 95% of values are below this |
| **Poisson distribution** | A probability distribution for counting rare events (like support tickets) |
| **port** | A number that identifies a specific communication channel on a computer |
| **precision** | Of all predicted positives, how many were actually positive |
| **predict** | Ask a trained model to make a guess for new data |
| **probability** | A number from 0 to 1 representing how likely something is |
| **Random Forest** | An ensemble of decision trees that votes for the final prediction |
| **recall** | Of all actual positives, how many did the model correctly identify |
| **reshape** | Change the dimensions of an array (e.g., 1D → 2D) |
| **return** | Send a value back from a function |
| **route** | A URL path in a Flask app (e.g., `/health`, `/predict`) |
| **scaler** | A tool that normalizes numbers to a standard range |
| **seed** | A starting value for random number generation — same seed = same random sequence |
| **serialization** | Converting a Python object to bytes that can be saved to a file |
| **sigmoid function** | A math function that converts any number to a value between 0 and 1 |
| **split** | Dividing data into training, validation, and test portions |
| **StandardScaler** | A scikit-learn tool that scales features to have mean=0, std=1 |
| **stratify** | Ensure splits maintain the same class proportions as the original data |
| **string (str)** | Text data in Python, written in quotes |
| **ternary expression** | A one-line `if/else`: `value_if_true if condition else value_if_false` |
| **training** | The process where a model learns patterns from data |
| **try/except** | Code that attempts something risky and handles errors gracefully |
| **tuple** | An immutable (unchangeable) ordered list using `( )` |
| **type hint** | A label in Python code showing what type a variable should be (`: int`, `-> pd.DataFrame`) |
| **variable** | A named storage location for a value |
| **validation set** | A subset of data used to monitor training and detect overfitting |
| **`with open(...)`** | A Python pattern for safely working with files (auto-closes file when done) |
| **`__name__`** | A special Python variable — equals `"__main__"` if the file is run directly |
