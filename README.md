# Training an MNIST classifier with an AI agent, without an optimizer

This repo runs an experiment: can an AI agent (Claude) train a neural network by reading and editing its weights directly, without gradient descent?

The agent gets a small convolutional network with randomly initialized weights and three tools: run the model on the training data, read weights, and write weights. It has no shell, no files, no code execution and no access to gradients. Within a fixed budget of evaluations, it must choose weights that minimize cross-entropy loss on the training set and generalize to held-out data.

## How it works

```
                 ┌──────────────── agent (Claude) ────────────────┐
                 │  eval (budget N)      read          write      │
                 └──────┬─────────────────┬──────────────┬────────┘
                        │                 │              │
   train set (50k) ──► loss, accuracy,  weight stats   set slices / restore
                       confusion matrix, or values       a version
                       sample images                     │
                        │                                ▼
   hidden val set ──► logged every eval       model/mnist_classifier.pth
   test set ───────► scored once at the end   + a snapshot per change
```

**The model** is fixed: `conv(1→32) → ReLU → pool → conv(32→64) → ReLU → pool → fc(3136→128) → ReLU → fc(128→10)`. It has 421,642 parameters and starts from PyTorch's default random initialization with a fixed seed. See [mnist_exp/model.py](mnist_exp/model.py).

**The data** comes from MNIST, split with a fixed seed and saved in [splits.json](splits.json):

| Split | Size | Who sees it |
|---|---|---|
| train | 50,000 images from the official training set | the agent, via `eval` |
| validation | the other 10,000 training images | the experimenter, logged at every eval |
| test | the official 10,000 test images | the experimenter, scored once at the end |

**The tools** ([mnist_exp/tools.py](mnist_exp/tools.py)):
- **`eval`** runs the live weights on all 50,000 training images and returns loss, accuracy, accuracy for each digit, the confusion matrix and the mean logits per class. It can also show up to 5 training images as text, chosen by index or picked at random from misclassified ones, with their logits and loss. Internal activations are included only if the run allows them. Each call uses one eval from the budget, 100 by default.
- **`read`** returns summary statistics for every parameter, or the values of a slice of one parameter, such as `fc2.weight[3, 0:64]`, up to 2,000 values per call.
- **`write`** overwrites slices of parameters, either with explicit values or by filling a slice with one number. It can also restore any earlier version. Every write creates a numbered snapshot, so nothing is lost.

**The rules** the agent is given are in [prompts/system.md](prompts/system.md). In short: act only through the three tools, don't compute or approximate gradients, and choose weights by reasoning, keeping or undoing an edit based on its eval result.

## Setup

```bash
conda create -n PAM_AI python=3.12
conda activate PAM_AI
pip install -r requirements.txt
```

MNIST downloads to `data/` the first time it's needed.

## Running an experiment

There are two ways to run the agent. They follow the same rules and produce the same output.

**With a Claude Code login (for example a claude.ai Team plan)**, with no API key needed:

```bash
python agent_claude_code.py --name my-run
```

This starts Claude Code in non-interactive mode (`claude -p`), with all of its built-in tools disabled and your settings, hooks and plugins ignored. The only tools it gets come from the MCP server in [mcp_server.py](mcp_server.py), which serves `eval`, `read` and `write` and enforces the eval budget. Runs count against your plan's usage limits.

**With an Anthropic API key** (set `ANTHROPIC_API_KEY`, or run `ant auth login`):

```bash
python agent.py --name my-run
```

This runs its own agent loop on the Anthropic Messages API and prints an estimated cost as it goes.

**Options for both:**

| Option | Default | Meaning |
|---|---|---|
| `--eval-budget` | 100 | number of `eval` calls the agent gets |
| `--max-turns` | 400 | hard cap on agent turns, to limit cost or usage |
| `--seed` | 0 | seed for the random initial weights |
| `--allow-activations` | off | lets `eval` return internal activations for shown images |
| `--effort` | high | Claude's reasoning effort |
| `--name` | timestamp | name of the run directory |

Start with a short pilot, for example `--eval-budget 5 --max-turns 30`, to see how much usage or cost each eval takes.

## Results

Each run writes to `runs/<name>/`:

| File | Contents |
|---|---|
| `progress.png` | loss and accuracy for every weight version (train and validation), with the agent's evals marked and the final test score |
| `metrics.csv` | train and validation loss and accuracy at each eval |
| `versions.csv` | train and validation scores for every weight version (made by the plot script) |
| `writes.jsonl` | every write and restore |
| `weights/vNNNN.pth` | the weights after each change; `v0000` is the starting point |
| `transcript.jsonl` | the full conversation: the agent's messages, tool calls and results |
| `final.json` | final train, validation and test scores, plus token usage |
| `config.json` | the settings the run used |

To redraw plots, including for a run in progress, or to rescore weights:

```bash
python plot_run.py runs/my-run            # or no argument for every run
python evaluate_final.py --weights runs/my-run/weights/v0042.pth
```

## Trying the tools by hand

[run_mnist.py](run_mnist.py) calls the same tools from the command line. Snapshots go to `runs/manual/`.

```bash
python init_model.py                                   # fresh random weights
python run_mnist.py eval --samples 0 --misclassified 2
python run_mnist.py read all
python run_mnist.py read fc2.weight --index "3, 0:10"
python run_mnist.py write --edits '[{"param": "fc2.bias", "values": 0}]'
python run_mnist.py write --restore 0
```

## Repository layout

| Path | Purpose |
|---|---|
| [agent_claude_code.py](agent_claude_code.py) | runs the agent through Claude Code |
| [mcp_server.py](mcp_server.py) | MCP server that gives Claude Code the three tools |
| [agent.py](agent.py) | runs the agent through the Anthropic API |
| [prompts/system.md](prompts/system.md) | the agent's instructions and rules |
| [mnist_exp/model.py](mnist_exp/model.py) | the fixed architecture |
| [mnist_exp/data.py](mnist_exp/data.py) | the fixed train/validation/test split |
| [mnist_exp/tools.py](mnist_exp/tools.py) | `eval`, `read`, `write` and weight versioning |
| [mnist_exp/session.py](mnist_exp/session.py) | eval budget and metric logging, shared by both runners |
| [init_model.py](init_model.py) | writes randomly initialized weights |
| [run_mnist.py](run_mnist.py) | command-line access to the tools |
| [evaluate_final.py](evaluate_final.py) | train, validation and test scores for any weights |
| [plot_run.py](plot_run.py) | draws `progress.png` for a run |
| [mnist.py](mnist.py), [mnist.ipynb](mnist.ipynb) | ordinary gradient-descent training of the same model, as a baseline (with its own random 80/20 split, not `splits.json`) |
| [MNIST_TASK.md](MNIST_TASK.md) | the original task description; the agent uses [prompts/system.md](prompts/system.md) |
