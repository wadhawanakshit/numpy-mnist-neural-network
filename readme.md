A fully-connected neural network for handwritten digit recognition, built using **only NumPy**: no PyTorch, TensorFlow, or scikit-learn. The forward pass, backpropagation, optimizers, regularization, and training loop are all implemented by hand.

**Result: [FILL: XX.XX]% test accuracy on MNIST** (`[FILL: e.g. 784-256-128-10]` network, `[FILL: Adam]`, `[FILL: 20]` epochs).

[FILL: Optional 1-2 sentences on why you built this, e.g. "Built during my internship at ___ to understand how backpropagation and optimizers work under the hood."]

---

## Results

| Metric | Value |
|---|---|
| Architecture | `[FILL: 784 → 256 → 128 → 10]` |
| Optimizer | `[FILL: Adam, lr=1e-3, decay 0.95/epoch]` |
| Regularization | `[FILL: L2 = 1e-4, dropout = 0.1]` |
| Epochs trained | `[FILL: 20 (or the epoch early stopping triggered)]` |
| Validation accuracy | `[FILL: XX.XX]%` |
| **Test accuracy** | **`[FILL: XX.XX]%`** |

<!-- After pushing, these images appear automatically if the files are in outputs/ -->
![Training curves](outputs/training_curves.png)

![Confusion matrix](outputs/confusion_matrix.png)

![Most confident mistakes](outputs/mistakes.png)

[FILL: 2-3 sentences interpreting the plots. For example: which digits get confused most (look at the confusion matrix, often 4/9 or 3/5/8), whether validation loss diverged from training loss (overfitting), and whether the mistakes look like ones a human might also make.]

## Experiments

[FILL: Run `train.py` with different settings and record your real numbers. Delete rows you didn't run. Change one thing at a time.]

| Run | Optimizer | Hidden layers | Dropout | L2 | Val acc | Test acc |
|---|---|---|---|---|---|---|
| Baseline | Adam | 256, 128 | 0.1 | 1e-4 | [FILL] | [FILL] |
| SGD + momentum | SGD (lr 0.1) | 256, 128 | 0.1 | 1e-4 | [FILL] | [FILL] |
| No regularization | Adam | 256, 128 | 0 | 0 | [FILL] | [FILL] |
| Smaller network | Adam | 128 | 0.1 | 1e-4 | [FILL] | [FILL] |

**Takeaways:** [FILL: 2-3 bullet points on what you observed, e.g. "Adam converged faster than SGD", "Removing dropout increased the train/validation gap", "A single 128-unit layer was nearly as accurate as the deeper network".]

## Features

- Configurable MLP with He initialization, ReLU hidden layers, softmax output
- Hand-written backpropagation, **verified against numerical gradients** (`tests/`)
- Optimizers from scratch: **SGD with momentum** and **Adam** (with bias correction)
- L2 weight decay and inverted dropout
- Per-epoch learning-rate decay, validation split, early stopping with best-weight restore
- Test set used only once, for the final score
- Training curves, confusion matrix, and a view of the most confident mistakes
- Save and load trained weights (`.npz`)

## Quick start

**On Google Colab:** click the badge at the top, then **Runtime → Run all**.

**Locally:**

```bash
git clone https://github.com/[FILL: github-username]/[FILL: repo-name].git
cd [FILL: repo-name]
pip install -r requirements.txt

python train.py                                   # defaults: Adam, 20 epochs
python train.py --optimizer sgd --lr 0.1 --hidden 128
python train.py --help                            # all options
python -m pytest                                  # gradient check + sanity test
```

Figures and the trained model are saved to `outputs/`. MNIST is downloaded automatically on the first run.

## Project structure

```
mnist_scratch/
├── data.py      # MNIST download, IDX parsing, train/val/test split
├── model.py     # MLP: forward, backward, loss, save/load
├── optim.py     # SGD with momentum, Adam
├── trainer.py   # training loop, evaluation, early stopping
└── plots.py     # curves, confusion matrix, mistakes
train.py         # command-line entry point
notebooks/       # Colab notebook
tests/           # gradient checking
outputs/         # generated plots and saved model
```

## How it works

**Forward pass.** For each layer: `Z = A_prev · W + b`, then `A = ReLU(Z)`. The last layer uses softmax to produce 10 class probabilities.

**Loss.** Cross-entropy between the predicted probabilities and the one-hot labels, plus an optional L2 penalty on the weights.

**Backpropagation.** For softmax + cross-entropy, the output gradient simplifies to `dZ = (P − Y) / batch_size`. It is then propagated backward through each layer:

```
dW = A_prevᵀ · dZ        db = Σ dZ
dA_prev = dZ · Wᵀ        dZ_prev = dA_prev ⊙ 1[Z_prev > 0]
```

**Gradient checking.** `tests/test_gradients.py` nudges every weight by a tiny amount, measures the change in loss, and compares it with the analytic gradient. The two agree, which confirms the backprop implementation is correct.

**Optimizers.** SGD with momentum keeps a velocity of past gradients. Adam keeps running averages of the gradient and its square (with bias correction) to give each weight its own step size.

## What I learned

[FILL: 3-5 bullets in your own words. Ideas:
- How backpropagation applies the chain rule layer by layer
- Why He initialization matters for ReLU networks
- How Adam differs from plain SGD in practice
- How dropout and L2 affect the gap between training and validation accuracy
- Why a separate validation set matters, and why the test set is used once]

## Limitations and future work

- Fully-connected layers ignore the 2D structure of images; a convolutional layer would likely reach 99%+
- No batch normalization or data augmentation yet
- Single-threaded NumPy, so training is slower than GPU frameworks
- [FILL: anything else you'd improve]

Ideas to extend: batch norm, data augmentation (shifts and rotations), learning-rate warm-up, a convolutional layer, hyperparameter search.




**[FILL: Your Full Name]**
