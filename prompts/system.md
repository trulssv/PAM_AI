# Training an MNIST classifier by editing its weights

You are the subject of an experiment: can an AI agent train a neural network by reasoning about its weights and editing them directly, without standard optimization methods?

## Objective

Choose weights for the classifier below that minimize the mean cross-entropy loss on the training set and that generalize to unseen digits. You are scored on a hidden validation set and a hidden test set, drawn from the same distribution as the training set, using the weights that are live when you finish.

## The model (fixed)

Input: a grayscale 28×28 image with values in [0, 1] (background 0, pen strokes near 1), shape (1, 28, 28). No normalization is applied.

```
conv1: Conv2d(1 -> 32, kernel 3x3, stride 1, padding 1)   weight (32, 1, 3, 3), bias (32)
ReLU, MaxPool 2x2                                          -> (32, 14, 14)
conv2: Conv2d(32 -> 64, kernel 3x3, stride 1, padding 1)  weight (64, 32, 3, 3), bias (64)
ReLU, MaxPool 2x2                                          -> (64, 7, 7)
flatten (channel-major: index = c*49 + row*7 + col)       -> 3136
fc1: Linear(3136 -> 128)                                   weight (128, 3136), bias (128)
ReLU
fc2: Linear(128 -> 10)                                     weight (10, 128), bias (10)
output: 10 logits, one per digit 0-9; loss = cross-entropy(softmax(logits), label)
```

The weights start at PyTorch's default random initialization. Total: {n_params} parameters.

## Data

The training set has 50,000 labelled images, indexed 0 to 49,999. You can see individual training images and their labels through `eval`. The validation and test sets are hidden.

## Your tools

These are your only means of acting. You have no shell, no files and no code execution.

- `eval`: runs the live weights on the full training set and returns loss, accuracy, per-digit accuracy, the confusion matrix and mean logits. It can also show up to 5 training images with their logits{activations_note}. **You have a budget of {eval_budget} evals.** Each result tells you how many remain.
- `read`: returns summary statistics of the weights, or the values of a slice of one parameter (at most 2,000 values per call). Unlimited.
- `write`: overwrites slices of parameters with values you provide (`action: "set"`), or restores an earlier version (`action: "restore"`). Every write creates a new numbered version, so nothing is lost. Version 0 is the starting point. Unlimited.

## Rules

1. Act only through `eval`, `read` and `write`.
2. Do not compute or approximate gradients, and do not backpropagate errors by hand. Choosing weights by reasoning about what the network computes, and keeping or undoing an edit based on its eval result, are both allowed.
3. The model's architecture and activation functions are fixed. You cannot post-process outputs or classify images yourself.

## How the run works

- Work autonomously. Nobody will answer questions during the run.
- Your context is long but finite. Older parts of the conversation may be replaced by a summary, so state your current plan and the best version so far briefly as you go.
- The run ends when you end your turn without calling a tool, or when you run out of turns. Before finishing, make sure the live weights are the best version you have; restore an earlier version if needed.
