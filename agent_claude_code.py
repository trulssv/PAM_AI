"""Run the experiment through Claude Code (`claude -p`), using your Claude Code login instead of an API key.

Claude Code is started with every built-in tool disabled, no user or project
settings, hooks or plugins, and only the MCP server in mcp_server.py, so the
agent's only tools are eval, read and write.

Usage:
  python agent_claude_code.py [--eval-budget 100] [--max-turns 400] [--seed 0] [--allow-activations]

Each run gets runs/<name>/ with transcript.jsonl (Claude Code's stream-json
output), metrics.csv, writes.jsonl, weights/ and final.json, as with agent.py.
"""
import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime

from evaluate_final import final_metrics
from init_model import init_model
from mnist_exp.model import LIVE_WEIGHTS, ROOT, load_state
from mnist_exp.session import Session, render_system_prompt, write_config

TOOLS = ["mcp__mnist__eval", "mcp__mnist__read", "mcp__mnist__write"]


def show(event):
    """Print a short live view of one stream-json event."""
    kind = event.get("type")
    if kind == "system" and event.get("subtype") == "init":
        print(f"[init] model {event.get('model')}, tools {event.get('tools')}, "
              f"MCP {[(s.get('name'), s.get('status')) for s in event.get('mcp_servers', [])]}", flush=True)
    elif kind == "assistant":
        for b in event["message"].get("content", []):
            if b.get("type") == "text" and b["text"].strip():
                print(f"[agent] {b['text'].strip()}", flush=True)
            elif b.get("type") == "tool_use":
                print(f"[call] {b['name'].removeprefix('mcp__mnist__')} {json.dumps(b['input'])[:200]}", flush=True)
    elif kind == "user":
        for b in event["message"].get("content", []):
            if isinstance(b, dict) and b.get("type") == "tool_result":
                c = b.get("content")
                text = c if isinstance(c, str) else " ".join(x.get("text", "") for x in c or [] if isinstance(x, dict))
                first = text.strip().splitlines()[0] if text.strip() else ""
                print(f"  {'ERROR ' if b.get('is_error') else ''}{first[:160]}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-budget", type=int, default=100)
    p.add_argument("--max-turns", type=int, default=400, help="hard cap on agent turns")
    p.add_argument("--seed", type=int, default=0, help="seed for the random initial weights")
    p.add_argument("--allow-activations", action="store_true", help="let eval return internal activations")
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--name", help="run directory name (default: timestamp)")
    args = p.parse_args()

    if not shutil.which("claude"):
        sys.exit("the claude CLI was not found on PATH")
    run_dir = ROOT / "runs" / (args.name or datetime.now().strftime("%Y%m%d-%H%M%S"))
    if run_dir.exists():
        sys.exit(f"{run_dir} already exists")
    run_dir.mkdir(parents=True)

    init_model(args.seed)
    Session(run_dir, args.eval_budget, args.allow_activations)  # snapshot v0 and the eval-0 metrics row
    n_params = sum(t.numel() for t in load_state().values())
    system = render_system_prompt(ROOT, args.eval_budget, args.allow_activations, n_params)
    (run_dir / "system_prompt.md").write_text(system)

    server_args = [str(ROOT / "mcp_server.py"), "--run-dir", str(run_dir), "--eval-budget", str(args.eval_budget)]
    if args.allow_activations:
        server_args.append("--allow-activations")
    mcp_config = run_dir / "mcp.json"
    mcp_config.write_text(json.dumps({"mcpServers": {"mnist": {
        "type": "stdio", "command": sys.executable, "args": server_args, "cwd": str(ROOT)}}}, indent=2))

    cmd = [
        "claude", "-p", f"Begin. You have {args.eval_budget} evals. The live weights are version 0.",
        "--system-prompt", system,
        "--tools", "",                       # no built-in tools (no shell, files, web, subagents)
        "--mcp-config", str(mcp_config),
        "--strict-mcp-config",               # ignore every other MCP server
        "--setting-sources", "",             # ignore user/project settings, hooks and plugins
        "--allowedTools", ",".join(TOOLS),
        "--permission-mode", "dontAsk",      # anything not allowed is denied, never prompted
        "--model", args.model,
        "--effort", args.effort,
        "--max-turns", str(args.max_turns),
        "--output-format", "stream-json", "--verbose",
    ]
    write_config(run_dir, {**vars(args), "backend": "claude-code", "command": cmd[:3] + ["<system prompt>"] + cmd[4:]})

    result = {}
    # Run from the run directory, so no CLAUDE.md or project memory from this repo is picked up.
    with subprocess.Popen(cmd, cwd=run_dir, stdout=subprocess.PIPE, text=True) as proc, \
            open(run_dir / "transcript.jsonl", "w") as log:
        for line in proc.stdout:
            log.write(line)
            log.flush()
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            show(event)
            if event.get("type") == "result":
                result = event
    if proc.returncode:
        print(f"claude exited with code {proc.returncode}")

    evals_used = Session(run_dir, args.eval_budget, verbose=False).evals_used
    final = final_metrics(LIVE_WEIGHTS)
    summary = {"stop": result.get("subtype"), "turns": result.get("num_turns"), "evals_used": evals_used,
               "final": final, "claude_code_cost_estimate_usd": result.get("total_cost_usd"), "usage": result.get("usage")}
    (run_dir / "final.json").write_text(json.dumps(summary, indent=2))
    print(f"\nstopped: {summary['stop']} after {summary['turns']} turns, {evals_used} evals")
    for part, m in final.items():
        print(f"{part:5s}  loss {m['loss']:.6f}  accuracy {m['accuracy']:.4f}")
    print(f"results in {run_dir}")

    try:  # a plotting failure must never lose a finished run
        from plot_run import Scorer, plot
        plot(run_dir, Scorer())
    except Exception as e:
        print(f"plotting failed ({e}); run `python plot_run.py {run_dir}` to retry")


if __name__ == "__main__":
    main()
