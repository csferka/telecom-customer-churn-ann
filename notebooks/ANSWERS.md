# Answer key — Customer Churn ANN notebook

Try every question yourself first. Where an exercise depends on your run, the
answer explains *how* to get the result and what to look for.

## Chapter 1 — Setup
1. So the notebook, `src/train.py`, the tests and the Streamlit app all run **the same** cleaning/preprocessing/prediction code. Two copies drift apart and the app would silently preprocess differently from training.
2. Python's `random`, NumPy's global generator and TensorFlow's generator.
3. Floating-point addition is not perfectly associative; different CPUs, thread scheduling or library versions can add numbers in a different order, giving tiny differences.

**Exercise:** you will typically see the test ROC-AUC move by a few thousandths (e.g. ±0.005). So differences between models smaller than that are not meaningful evidence that one model is better.

## Chapter 2 — Exploring the data
1. It is a unique identifier with no behavioural meaning. A model could only memorise it, which does not generalise to new customers.
2. Because the classes are imbalanced. Predicting "stays" for everyone already gives ≈73.5 % accuracy while catching zero churners.
3. Numerical: `tenure` (arithmetic is meaningful, 24 months = 2 × 12). Categorical: `Contract` (labels from a fixed set with no meaningful arithmetic).

**Exercise:** `raw.groupby("SeniorCitizen")["Churn"].apply(lambda s: (s == "Yes").mean())` → roughly 24 % for non-seniors vs 42 % for seniors: a large difference.

## Chapter 3 — Cleaning
1. 11 rows contain a blank string `" "` instead of a number, so the whole column could not be parsed as numeric.
2. The blanks belong to customers with `tenure == 0` who have not been billed yet, so the true value is 0. The mean (~2 280) would be a large, wrong number.
3. `clean()` applies fixed rules that learn nothing from the data. A mean imputer *learns* a statistic; fitting it on all rows would leak information from validation/test rows into training.

**Exercise:** `df[["tenure", "MonthlyCharges"]].prod(axis=1).corr(df["TotalCharges"])` ≈ 0.999 — almost perfectly correlated (not exactly, because prices change over time).

## Chapter 4 — Splits
1. Validation is used *during development* to make decisions (early stopping, architecture, threshold). Test is used once at the end for an unbiased estimate.
2. That each split has (almost) the same proportion of churners as the full dataset.
3. Fitting a `StandardScaler` (or an imputer, or a vocabulary/encoder) on the full dataset before splitting.

**Exercise:** `split_data(df, seed=7).sizes()` gives the same sizes; `set(s7.X_train.index) != set(splits.X_train.index)`.

## Chapter 5 — Encoding, scaling, tensors
1. It invents an order and distances ("Two year" = 2 × "One year", Month-to-month and Two year are "far apart") that the model would take literally.
2. Each numeric column is centred at 0 and has spread 1, so all inputs are on comparable scales. Gradients for different weights have similar magnitudes and gradient descent converges faster and more stably.
3. `(64, 46)`.

**Exercise:** `X_train[:, 0].mean() ≈ 0`, `std ≈ 1`. For `X_test` they are close but not exact, because the scaler used *training* statistics. That is exactly what we want — test data is transformed like future, unseen data.

## Chapter 6 — Baseline
1. It maps any real number into (0, 1), turning a score into a probability. σ(0) = 0.5.
2. It is a weighted sum of inputs plus a bias followed by a sigmoid — the definition of a single neuron with sigmoid activation.
3. To know what "good" means. If a complex model cannot beat a simple one, the complexity is not justified.

**Exercise:**
```python
coefs = pd.Series(baseline.coef_[0], index=feature_names).sort_values()
coefs.tail(5), coefs.head(5)
```
Typically month-to-month contract, fibre optic, electronic check push towards churn; long contracts and high tenure push away. (TotalCharges/tenure coefficients can have surprising signs because they are strongly correlated with each other.)

## Chapter 7 — Neurons
1. Kernel `(46, 32)`, bias `(32,)`.
2. Without non-linearity, any stack of layers collapses into one linear function of the inputs, followed by one sigmoid = logistic regression.
3. Sigmoid outputs a probability in (0, 1) — needed for the final answer. ReLU in hidden layers is cheap and does not saturate for positive inputs, so gradients flow well.

**Exercise:** z = 0.8 − 0.3 − 0.1 − 1.0 = −0.6 → ReLU gives 0. The bias shifts the neuron's threshold: a negative bias makes the neuron "harder to switch on".

## Chapter 8 — Learning
1. −log(1 − 0.8) = −log(0.2) ≈ **1.609**.
2. The gradient of the loss with respect to every parameter, using the chain rule from the output backwards.
3. SGD uses the same step size for all weights (`w -= lr * g`). Adam keeps running averages of the gradient (momentum) and of the squared gradient, giving each weight its own adaptive step size.

**Exercise:** ⌈4929/256⌉ = 20 updates per epoch instead of 155, so in 15 epochs the model makes far fewer steps; the lr = 0.05 curve decreases more slowly (you would need a larger learning rate or more epochs).

## Chapter 9 — Building the ANN
1. 46 × 64 + 64 = **3 008**.
2. It has no weights; it only multiplies activations by a random 0/1 mask (and rescales) during training.
3. (1) take a batch, (2) forward pass, (3) compute loss, (4) backpropagation → gradients, (5) optimizer updates the weights.

**Exercise:** (46·64+64) + (64·32+32) + (32·1+1) = 3 008 + 2 080 + 33 = **5 121**.

## Chapter 10 — Training
1. No. Weights are only updated from training batches. The validation set measures generalisation after each epoch and drives early stopping.
2. When training stops, the weights from the epoch with the best `val_loss` are restored (instead of keeping the last epoch's weights).
3. Dropout is active during training (handicapping the network), and the training loss shown is an average over an epoch during which the model was still improving; validation is computed at the end of the epoch with dropout off.

**Exercise:** `int(np.argmax(hist["val_auc"])) + 1`. It often differs from the best-`val_loss` epoch, because loss also rewards well-calibrated probabilities while AUC only cares about ranking.

## Chapter 11 — Overfitting
1. Overfitting: training loss keeps falling, validation loss rises (gap grows). Underfitting: both losses stay high and close together.
2. At prediction time we want the full, deterministic network; dropout is a training-time regulariser only (Keras rescales during training so expected activations match).
3. It adds λ·Σw² to the loss, so large weights are penalised.

**Exercise:** a 2-neuron hidden layer usually still reaches a validation AUC close to the main model (this problem is nearly linear), but its training and validation losses stay a bit higher — mild underfitting. Use `m = build_ann(X_train.shape[1], hidden_units=(2,)); m.fit(..., epochs=30)` and `classification_metrics(y_val, m.predict(X_val).ravel())`.

## Chapter 12 — Evaluation
1. Accuracy also counts the 70 correct "stays" predictions (true negatives), which are easy because most customers stay. Recall only looks at the 25 actual churners.
2. Choosing a threshold is a modelling decision. Doing it on the test set "tunes to the exam" and makes the test estimate optimistically biased.
3. Scrambling that feature does not hurt the model, so the model barely uses it (or another correlated feature carries the same information).

**Exercise:**
```python
cm = results["test"]["ann"]["confusion_matrix"]
precision = cm["tp"] / (cm["tp"] + cm["fp"]); recall = cm["tp"] / (cm["tp"] + cm["fn"])
f1 = 2 * precision * recall / (precision + recall)
```
The values match the table row "test / ann".

## Chapter 13 — Saving and inference
1. The model was trained on *transformed* numbers. Without the identical, fitted transformation (same means, stds, category order), the model would receive inputs on a different scale/layout and its predictions would be meaningless.
2. With one row, the mean equals the value and the standard deviation is 0 — every numeric feature becomes 0 (or NaN), destroying the information.
3. Pickle-based files can execute arbitrary code during loading.

**Exercise:** the probability drops noticeably (one-year contracts are associated with much lower churn). Remember this shows the model's response, not a causal effect.
