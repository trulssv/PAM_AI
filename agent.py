"""Run the experiment: a Claude agent edits the MNIST classifier's weights using only eval, read and write.

Usage:
  python agent.py [--eval-budget 100] [--max-turns 400] [--seed 0] [--allow-activations]

Each run gets its own directory runs/<timestamp>/ with:
  transcript.jsonl   every model response and tool result
  metrics.csv        train and (hidden) validation loss/accuracy at every eval
  writes.jsonl       every weight change; weights/vNNNN.pth is the snapshot after it
  final.json         train/val/test scores of the final weights, plus token usage

Credentials: run `ant auth login` once, or set ANTHROPIC_API_KEY.
"""
import argparse
import json
import time
from datetime import datetime

import anthropic

from evaluate_final import final_metrics
from init_model import init_model
from mnist_exp.model import LIVE_WEIGHTS, ROOT, load_state
from mnist_exp.session import Session, render_system_prompt, write_config
from mnist_exp.tools import MAX_READ_VALUES, MAX_SAMPLES, ToolError

MODEL = "claude-opus-5-5"
BETAS = ["compact-2026-01-12", "server-side-fallback-2026-07-01"]
# Claude Opus 5.5 prices, USD per million tokens (for a running cost estimate only).
PRICE = {"input_tokens": 4.0, "cache_creation_input_tokens": 5.0, "cache_read_input_tokens": 0.20, "output_tokens": 20.0}


def tool_definitions(allow_activations):
    eval_props = {
        "samples": {"type": "array", "items": {"type": "integer"},
                    "description": "Training-set indices (0-49999) of images to show in detail."},
        "misclassified": {"type": "integer",
                          "description": "Also show this many randomly chosen misclassified training images."},
    }
    if allow_activations:
        eval_props["activations"] = {
            "type": "boolean",
            "description": "For each shown image, include per-channel conv1/conv2 activation statistics "
                           "and the 128 fc1 activations. Default false."}
    return [
        {
            "name": "eval",
            "description": "Run the live weights on all 50,000 training images. Returns mean cross-entropy loss, "
                           "accuracy, per-digit accuracy, the confusion matrix and mean logits per class. Optionally "
                           f"shows up to {MAX_SAMPLES} training images in total (samples + misclassified) with their "
                           "label, logits and loss. Each call uses one eval from the budget.",
            "input_schema": {"type": "object", "properties": eval_props, "additionalProperties": False},
        },
        {
            "name": "read",
            "description": "Read the live weights. param='all' gives summary statistics for every parameter. "
                           "A parameter name without index gives its statistics (and its values if it has at most "
                           f"256). With index, returns the values of that slice (at most {MAX_READ_VALUES}). Index "
                           "syntax: comma-separated per dimension, integers or start:stop[:step] slices, e.g. "
                           "'3, :' or '0:4, 0, :, :'. Trailing dimensions may be left out.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "param": {"type": "string", "description": "'all', or one of conv1.weight, conv1.bias, "
                              "conv2.weight, conv2.bias, fc1.weight, fc1.bias, fc2.weight, fc2.bias"},
                    "index": {"type": "string", "description": "Optional slice, e.g. '3, 0:64'."},
                },
                "required": ["param"], "additionalProperties": False,
            },
        },
        {
            "name": "write",
            "description": "Change the live weights. action='set' applies a list of edits together, all or "
                           "nothing. Each edit overwrites param[index] with 'values': either a single number "
                           "(fills the whole slice) or a nested list with exactly the slice's shape. An empty or "
                           "missing index means the whole parameter. action='restore' makes an earlier version "
                           "live again. Every successful call creates a new version number.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["set", "restore"]},
                    "edits": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "param": {"type": "string"},
                                "index": {"type": "string"},
                                "values": {"type": ["number", "array"],
                                           "description": "A number, or nested lists of numbers matching the slice shape."},
                            },
                            "required": ["param", "values"], "additionalProperties": False,
                        },
                    },
                    "version": {"type": "integer", "description": "For action='restore': the version to restore."},
                },
                "required": ["action"], "additionalProperties": False,
            },
        },
    ]


class Run:
    def __init__(self, args):
        self.args = args
        self.dir = ROOT / "runs" / (args.name or datetime.now().strftime("%Y%m%d-%H%M%S"))
        if self.dir.exists():
            raise SystemExit(f"{self.dir} already exists")
        self.dir.mkdir(parents=True)
        init_model(args.seed)
        self.session = Session(self.dir, args.eval_budget, args.allow_activations)
        self.usage = {k: 0 for k in PRICE}
        write_config(self.dir, {**vars(args), "backend": "api", "model": MODEL, "betas": BETAS})

    def log(self, kind, payload):
        with open(self.dir / "transcript.jsonl", "a") as f:
            f.write(json.dumps({"time": time.time(), "kind": kind, **payload}, default=str) + "\n")

    def cost(self):
        return sum(self.usage[k] * PRICE[k] / 1e6 for k in PRICE)

    def run(self):
        client = anthropic.Anthropic()
        n_params = sum(t.numel() for t in load_state().values())
        system = render_system_prompt(ROOT, self.args.eval_budget, self.args.allow_activations, n_params)
        tools = tool_definitions(self.args.allow_activations)
        messages = [{"role": "user", "content": f"Begin. You have {self.args.eval_budget} evals. "
                                                "The live weights are version 0."}]
        self.log("start", {"system": system, "tools": tools, "messages": messages})
        stop = "max_turns"

        for turn in range(1, self.args.max_turns + 1):
            with client.beta.messages.stream(
                model=MODEL,
                max_tokens=64000,
                betas=BETAS,
                fallbacks="default",
                thinking={"type": "adaptive", "display": "summarized"},
                output_config={"effort": self.args.effort},
                context_management={"edits": [{"type": "compact_20260112"}]},
                cache_control={"type": "ephemeral"},
                system=system,
                tools=tools,
                messages=messages,
            ) as stream:
                response = stream.get_final_message()

            for k in self.usage:
                self.usage[k] += getattr(response.usage, k, 0) or 0
            self.log("response", {"turn": turn, "message": response.to_dict()})
            for b in response.content:
                if b.type == "text" and b.text.strip():
                    print(f"[turn {turn}] {b.text.strip()}")
            print(f"[turn {turn}] stop={response.stop_reason}  cost so far ${self.cost():.2f}")

            if response.stop_reason == "refusal":
                stop = "refusal"
                break
            messages.append({"role": "assistant", "content": response.content})
            if response.stop_reason == "end_turn":
                stop = "agent_finished"
                break
            if response.stop_reason == "pause_turn":
                continue

            results = []
            for b in response.content:
                if b.type != "tool_use":
                    continue
                if response.stop_reason == "max_tokens":
                    # The tool input may be cut off: never run it.
                    results.append({"type": "tool_result", "tool_use_id": b.id, "is_error": True,
                                    "content": "your response hit the length limit, so this call was not run. "
                                               "Make smaller calls."})
                    continue
                try:
                    out, err = self.session.call_tool(b.name, b.input), False
                except ToolError as e:
                    out, err = f"error: {e}", True
                except Exception as e:  # malformed input that slipped past validation
                    out, err = f"error: {type(e).__name__}: {e}", True
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": out, "is_error": err})
            if not results:
                results = [{"type": "text", "text": "Continue."}]
            self.log("tool_results", {"turn": turn, "results": results})
            messages.append({"role": "user", "content": results})

        final = final_metrics(LIVE_WEIGHTS)
        summary = {"stop": stop, "turns": turn, "evals_used": self.session.evals_used, "final_version": self.session.ws.version(),
                   "final": final, "usage": self.usage, "estimated_cost_usd": round(self.cost(), 2)}
        (self.dir / "final.json").write_text(json.dumps(summary, indent=2))
        print(f"\nstopped: {stop} after {turn} turns, {self.session.evals_used} evals, final version {self.session.ws.version()}")
        for part, m in final.items():
            print(f"{part:5s}  loss {m['loss']:.6f}  accuracy {m['accuracy']:.4f}")
        print(f"estimated cost ${self.cost():.2f}; results in {self.dir}")

        try:  # a plotting failure must never lose a finished run
            from plot_run import Scorer, plot
            plot(self.dir, Scorer())
        except Exception as e:
            print(f"plotting failed ({e}); run `python plot_run.py {self.dir}` to retry")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-budget", type=int, default=100)
    p.add_argument("--max-turns", type=int, default=400, help="hard cap on model calls, to bound cost")
    p.add_argument("--seed", type=int, default=0, help="seed for the random initial weights")
    p.add_argument("--allow-activations", action="store_true", help="let eval return internal activations")
    p.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--name", help="run directory name (default: timestamp)")
    Run(p.parse_args()).run()
