"""The rules of one experiment run, shared by both agent harnesses.

A Session owns the eval budget, logs train and hidden validation metrics at every
eval, and dispatches tool calls to the Workspace.
"""
import csv
import json
import time
from pathlib import Path

from .tools import ToolError, Workspace


class Session:
    def __init__(self, run_dir, eval_budget, allow_activations=False, verbose=True):
        self.dir = Path(run_dir)
        self.eval_budget = eval_budget
        self.allow_activations = allow_activations
        self.verbose = verbose
        self.ws = Workspace(self.dir)
        self.metrics_file = self.dir / "metrics.csv"
        if not self.metrics_file.exists():
            with open(self.metrics_file, "w", newline="") as f:
                csv.writer(f).writerow(["eval", "version", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "time"])
            self._record(0)
        with open(self.metrics_file) as f:
            self.evals_used = max(int(r["eval"]) for r in csv.DictReader(f))

    def _record(self, eval_no):
        tr, va = self.ws.metrics("train"), self.ws.metrics("val")
        with open(self.metrics_file, "a", newline="") as f:
            csv.writer(f).writerow([eval_no, self.ws.version(), tr["loss"], tr["accuracy"], va["loss"], va["accuracy"], time.time()])
        return tr, va

    def _say(self, msg):
        if self.verbose:
            print(msg, flush=True)

    def call_tool(self, name, inp):
        """Run one tool call. Raises ToolError for anything the agent should see as an error."""
        if name == "eval":
            if self.evals_used >= self.eval_budget:
                raise ToolError("the eval budget is used up. You can still read, write and restore; "
                                "end your turn when the live weights are your best version.")
            if inp.get("activations") and not self.allow_activations:
                raise ToolError("activations are not available in this run")
            text = self.ws.eval(inp.get("samples"), inp.get("misclassified") or 0, bool(inp.get("activations")))
            self.evals_used += 1
            tr, va = self._record(self.evals_used)
            self._say(f"  eval {self.evals_used}/{self.eval_budget}  v{self.ws.version()}  "
                      f"train {tr['loss']:.4f} / {tr['accuracy']:.4f}   val {va['loss']:.4f} / {va['accuracy']:.4f}")
            return (f"live version: {self.ws.version()}\n{text}\n\n"
                    f"evals remaining: {self.eval_budget - self.evals_used}")
        if name == "read":
            return self.ws.read(inp["param"], inp.get("index"))
        if name == "write":
            out = self.ws.write(inp["action"], inp.get("edits"), inp.get("version"))
            self._say(f"  {out}")
            return out
        raise ToolError(f"unknown tool '{name}'")


def render_system_prompt(root, eval_budget, allow_activations, n_params):
    return ((Path(root) / "prompts" / "system.md").read_text()
            .replace("{eval_budget}", str(eval_budget))
            .replace("{n_params}", f"{n_params:,}")
            .replace("{activations_note}", " and, optionally, their internal activations" if allow_activations else ""))


def write_config(run_dir, config):
    (Path(run_dir) / "config.json").write_text(json.dumps(config, indent=2))
