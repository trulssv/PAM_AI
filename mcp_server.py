"""MCP server exposing the agent's three tools (eval, read, write) to Claude Code.

Started by agent_claude_code.py; not meant to be run by hand. The eval budget
is enforced here, so the agent cannot get around it.
"""
import argparse
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError as MCPToolError
from pydantic import BaseModel, ConfigDict, Field

from agent import tool_definitions
from mnist_exp.session import Session
from mnist_exp.tools import ToolError

p = argparse.ArgumentParser()
p.add_argument("--run-dir", required=True)
p.add_argument("--eval-budget", type=int, required=True)
p.add_argument("--allow-activations", action="store_true")
args = p.parse_args()

# verbose=False: stdout is the MCP channel, so nothing else may be printed to it.
session = Session(args.run_dir, args.eval_budget, args.allow_activations, verbose=False)
DESCRIPTIONS = {t["name"]: t["description"] for t in tool_definitions(args.allow_activations)}
server = MCPServer("mnist")


def call(name, inp):
    """Run a tool; our ToolError becomes an MCP ToolError so the agent sees its message."""
    try:
        return session.call_tool(name, inp)
    except ToolError as e:
        raise MCPToolError(f"error: {e}") from e


class Edit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    param: str
    index: str = ""
    values: Annotated[float | list, Field(description="A number, or nested lists of numbers matching the slice shape.")]


Samples = Annotated[list[int] | None, Field(description="Training-set indices (0-49999) of images to show in detail.")]
Misclassified = Annotated[int, Field(description="Also show this many randomly chosen misclassified training images.")]

if args.allow_activations:
    @server.tool(name="eval", description=DESCRIPTIONS["eval"], structured_output=False)
    def eval_tool(samples: Samples = None, misclassified: Misclassified = 0,
                  activations: Annotated[bool, Field(description="Include internal activations for shown images.")] = False) -> str:
        return call("eval", {"samples": samples, "misclassified": misclassified, "activations": activations})
else:
    @server.tool(name="eval", description=DESCRIPTIONS["eval"], structured_output=False)
    def eval_tool(samples: Samples = None, misclassified: Misclassified = 0) -> str:
        return call("eval", {"samples": samples, "misclassified": misclassified})


@server.tool(name="read", description=DESCRIPTIONS["read"], structured_output=False)
def read_tool(param: Annotated[str, Field(description="'all', or one of conv1.weight, conv1.bias, conv2.weight, "
                                                      "conv2.bias, fc1.weight, fc1.bias, fc2.weight, fc2.bias")],
              index: Annotated[str | None, Field(description="Optional slice, e.g. '3, 0:64'.")] = None) -> str:
    return call("read", {"param": param, "index": index})


@server.tool(name="write", description=DESCRIPTIONS["write"], structured_output=False)
def write_tool(action: Annotated[str, Field(description="'set' or 'restore'")],
               edits: list[Edit] | None = None,
               version: Annotated[int | None, Field(description="For action='restore': the version to restore.")] = None) -> str:
    return call("write", {"action": action, "edits": [e.model_dump() for e in edits] if edits else None,
                                       "version": version})


if __name__ == "__main__":
    server.run("stdio")
