A fully-connected neural network for handwritten digit recognition, built using **only NumPy**: no PyTorch, TensorFlow, or scikit-learn. The forward pass, backpropagation, optimizers, regularization, and training loop are all implemented by hand.

**Result: 98.16% test accuracy on MNIST** (784-256-128-10 network, Adam optimizer, early stopping).

---

## Task Brief (AI Intern, Week 1: Foundations of AI)

**Task:** Basic Neural Network from Scratch. Build a simple neural network to classify digits using NumPy only (no ML libraries).
**Tech stack:** Python, NumPy, Matplotlib (pytest is used only to run the gradient-check tests)

| Requirement | Where it is implemented |
|---|---|
| Forward propagation and activation functions | `MLP.forward()`, `relu()` and `softmax()` in `mnist_scratch/model.py` |
| Calculate loss and accuracy | `MLP.data_loss()` (cross-entropy) in `model.py`; `evaluate()` in `mnist_scratch/trainer.py` |
| Visualize results | `mnist_scratch/plots.py`: training curves, confusion matrix, sample predictions, most confident mistakes |
| NumPy only, no ML libraries | Network, backpropagation and optimizers are written by hand in NumPy. Matplotlib is used only for plotting; `gzip` and `urllib` from the standard library read the MNIST files |

**Beyond the brief:** the core of the task is a plain forward pass with ReLU and softmax, a loss, an accuracy metric and plots. I also implemented backpropagation, Adam and momentum SGD, L2 and dropout, early stopping, and a numerical gradient check.

---

## Results

| Metric | Value |
|---|---|
| Architecture | 784 → 256 → 128 → 10 |
| Optimizer | Adam (lr = 1e-3, decayed by 0.95 per epoch) |
| Regularization | L2 = 1e-4, dropout = 0.1 |
| Data split | 54,000 train / 6,000 validation / 10,000 test |
| Training stopped | Epoch 14 (early stopping, patience 5) |
| Weights used | Best validation loss (epoch 9) |
| Validation accuracy | 97.92% |
| **Test accuracy** | **98.16%** (test loss 0.0578) |
| Gradient check | Passed (worst relative error 8.6e-08) |

![Training curves](outputs/training_curves.png)

![Confusion matrix](outputs/confusion_matrix.png)

![Most confident mistakes](outputs/mistakes.png)

**Observations:**
- Training accuracy climbs to about 99.7% while validation accuracy levels off near 98%, a small generalization gap.
- Validation loss reached its minimum at epoch 9 and rose slightly afterwards, so early stopping halted training at epoch 14 and restored the epoch-9 weights.
- The test set was used only once, for the final score above.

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
git clone https://github.com/YOUR_USERNAME/mnist-from-scratch.git
cd mnist-from-scratch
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

- How backpropagation applies the chain rule layer by layer, and how to verify it with numerical gradient checking
- Why He initialization suits ReLU networks
- How Adam adapts the step size per weight compared with plain SGD
- Why a separate validation set matters: early stopping on validation loss prevented further overfitting, and the test set stayed untouched until the end

## Limitations and future work

- Fully-connected layers ignore the 2D structure of images; a convolutional network would likely reach 99%+
- No batch normalization or data augmentation yet
- Single-threaded NumPy, so training is slower than GPU frameworks

Ideas to extend: batch norm, data augmentation (shifts and rotations), learning-rate warm-up, a convolutional layer, hyperparameter search.




## Author

**Akshit Wadhawan**
