# Credit Card Fraud Detection using PyTorch

This project implements a **neural network classifier in PyTorch** to detect fraudulent credit card transactions. The model is trained on the **ULB Credit Card Fraud Detection Dataset**, a widely used dataset for studying financial fraud detection.

Because fraudulent transactions represent a very small portion of the dataset, this project focuses on **handling severe class imbalance and evaluating model performance using appropriate metrics beyond simple accuracy**.

---

## Technologies Used

* Python
* PyTorch
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* Jupyter Notebook

---

## Dataset

The dataset used is the **ULB Credit Card Fraud Detection Dataset**, which contains anonymized credit card transactions made by European cardholders.

Dataset characteristics:

* **284,807 total transactions**
* **492 fraudulent transactions**
* **~0.17% fraud rate**

Most features were transformed using **Principal Component Analysis (PCA)** for privacy. Additional variables include:

* `Time`
* `Amount`
* `Class` (Target: 0 = legitimate, 1 = fraud)

The extreme imbalance makes fraud detection a challenging machine learning task.

---

## Project Workflow

### Data Exploration

The dataset was explored to understand the distribution of fraudulent vs legitimate transactions. Visualization confirmed the severe imbalance between classes.

---

### Data Preprocessing

Preprocessing steps included:

* Separating features and labels
* Performing a **stratified train/test split** to preserve fraud ratios
* Converting data into **PyTorch tensors**
* Preparing the data for neural network training

---

### Neural Network Model

A binary classification neural network was implemented using **PyTorch**.

Key design choices:

* Fully connected neural network
* Binary classification output
* Backpropagation using gradient descent
* **Weighted binary cross-entropy loss (`BCEWithLogitsLoss`)** to handle extreme class imbalance

Weighted loss helps the model place greater importance on detecting fraudulent transactions.

---

## Model Evaluation

Since the dataset is highly imbalanced, **accuracy alone is not a reliable metric**. Instead, the model is evaluated using multiple metrics:

* **Confusion Matrix**
* **Confusion Matrix Heatmap**
* **Precision**
* **Recall**
* **F1 Score**
* **ROC Curve**
* **ROC-AUC Score**

These metrics provide a more meaningful assessment of fraud detection performance.

---

## Results

Example model performance:

* **ROC-AUC Score:** ~0.84
* **Fraud Recall:** ~0.96 (94 out of 98 fraud cases detected)
* **False Positives:** High due to imbalance and weighted loss

Because the model prioritizes detecting fraudulent transactions, it achieves **very high recall for fraud detection**, but at the cost of a larger number of false positives. This tradeoff is common in fraud detection systems where **missing fraud is more costly than investigating legitimate transactions**.

---

## Visualizations

The notebook includes several evaluation visualizations:

* Confusion matrix heatmap
* ROC curve
* Classification report metrics

These help illustrate model performance and the tradeoff between fraud detection and false positives.

---

## Repository Structure

```id="repo-structure-01"
fraud-detection-neural-network
│
├── Project 1.v2.ipynb   # Full machine learning workflow
├── README.md
```

---

## Future Improvements

Potential extensions for this project include:

* Threshold tuning to reduce false positives
* Hyperparameter optimization
* Alternative models (Random Forest, XGBoost, Gradient Boosting)
* Feature scaling and feature engineering
* Cross-validation for more robust evaluation
* Deploying the model as a prediction API

---

## Author

Nicholas Marshall
Computer Science Student
University of North Texas
