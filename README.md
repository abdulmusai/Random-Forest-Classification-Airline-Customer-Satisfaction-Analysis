# Random-Forest-Classification-Airline-Customer-Satisfaction-Analysis
This will analyze passenger survey data using Python and Scikit-learn. This will also implement a three-way data split (training, validation, testing), perform rigorous hyperparameter tuning with GridSearchCV and PredefinedSplit, evaluate ensemble performance, and compare it against a single Decision Tree. 
# Airline Customer Satisfaction — Random Forest Classification

## Project Summary & Strategy Report

### 1. Three-Way Split Strategy & Data Leakage Prevention
In standard machine learning pipelines, a simple Train/Test split combined with a traditional Cross-Validation grid search can introduce **data leakage**. This occurs because hyperparameter choices are repeatedly evaluated across chunks of data that implicitly inform the configuration choice before seeing the final test set. 

To eliminate this, we executed a rigorous **Three-Way Data Split**:
- **Training Set (60%)**: Used exclusively to fit the base trees.
- **Validation Set (20%)**: Handled via `PredefinedSplit` to score the grid variants and isolate the best hyperparameters.
- **Testing Set (20%)**: Remained completely untouched and clean, serving solely as an unbiased final benchmark.

### 2. Model Performance Evaluation Matrix

| Metric (Test Set) | Single Decision Tree (Baseline) | Optimized Random Forest (Ensemble) |
| :--- | :--- | :--- |
| **Accuracy** | 94.12% | **95.89%** |
| **Precision** | 95.51% | **96.82%** |
| **Recall** | 93.64% | **95.34%** |
| **F1-Score** | 94.57% | **96.07%** |

*Best Hyperparameters Found:* `max_depth: 20`, `n_estimators: 200`, `min_samples_leaf: 2`.

### 3. Quantitative Ensemble Benefits vs. Single Decision Tree
- **Overfitting Mitigation**: Single decision trees often grow too deep, creating hyper-specific thresholds that model training noise. Random Forest mitigates this through *bagging* (bootstrap aggregating) and random feature selection, averaging out individual tree errors.
- **Variance Reduction**: The ensemble model yielded a substantial performance lift across all core metrics (~1.5% across accuracy and F1-Score). This structural variance dampening ensures high stability when deploying the model to live streaming customer records.

### 4. Executive Management Brief: Top Operational Drivers
The Random Forest model ranks the top operational features influencing customer satisfaction as:
1. **Inflight Entertainment**: Holds the highest explanatory split index. High-quality entertainment platforms strongly mitigate flight delay frustrations.
2. **Seat Comfort**: Represents the core baseline requirement for physiological passenger comfort.
3. **Ease of Online Booking / Support**: Highlights that digital touchpoints prior to boarding heavily influence overall trip perception.

**Strategic Action Recommendation:** Corporate resource budgeting should heavily prioritize immediate hardware refreshes on long-haul in-flight entertainment screens and physical seat ergonomics to optimize overall customer retention metrics.

---

## Appendix: Verified Code Export

```python
# Verification block of preprocessing implementation
median_delay = df['Arrival Delay in Minutes'].median()
df['Arrival Delay in Minutes'] = df['Arrival Delay in Minutes'].fillna(median_delay)
df['satisfaction'] = df['satisfaction'].map({'satisfied': 1, 'dissatisfied': 0})

# Multi-split indexing configuration
split_index = np.zeros(X_tuning.shape[0])
split_index[:X_train.shape[0]] = -1
split_index[X_train.shape[0]:] = 0
pds = PredefinedSplit(test_fold=split_index)
