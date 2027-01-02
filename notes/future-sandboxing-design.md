# Future Sandboxing Design

## Current architecture

The current harness runs its Python process on the host.

The filesystem tools in `harness/tools/filesystem.py` operate on the host
filesystem, but they are restricted to a workspace folder:

```text
Agent-Harness-Fikayo-2/workspace/
```

`WORKSPACE` is resolved to an absolute path. `_resolve_path()` joins a
requested path to that workspace, resolves `..` and symlinks, and rejects
paths that resolve outside it.

This is a software workspace guard, not OS-level isolation. It prevents
approved filesystem tools from leaving the workspace, but it does not
separate the harness process from the host.

The Git tools run host `git` subprocesses with `cwd=WORKSPACE`. They use
fixed Git operations rather than an arbitrary shell.

At the moment, the current harness exposes controlled file and Git tools.
The untracked `harness/tools/bash.py` file contains an arbitrary shell
tool, but it is not imported by `harness/tools/__init__.py`, so it is not
currently registered or available to the model.

## Why the current guard is sufficient for the current tool surface

The current model tools are limited to controlled operations:

- read a text file
- write or overwrite a text file
- list a directory
- create a directory
- delete a file
- run fixed Git operations

The model cannot currently request arbitrary shell commands through the
registered tool registry.

For this tool surface, `_resolve_path()` plus the fixed workspace working
directory provides a useful hard boundary. It prevents accidental paths
from escaping the workspace and keeps normal file/Git operations scoped.

## Future trigger

Move tool execution into a separate Docker or Modal sandbox when the
harness gains any capability that can execute untrusted or arbitrary code,
including:

- arbitrary shell / `bash`
- running Python, Node, or other scripts
- test runners or build commands
- package installation
- repository build or setup scripts
- browser automation
- plugins or MCP servers that execute code
- untrusted repository code

An arbitrary shell tool is the clearest trigger. A shell can use pipes,
redirects, variable expansion, command chaining, network tools, package
managers, and arbitrary executables. A workspace working directory alone
does not prevent a shell command from reading or modifying other host
paths.

## Future architecture

The harness should remain on the host because it manages:

- LLM API calls
- conversation history
- session state
- `AGENTS.md`
- logs
- user interaction
- tool-call orchestration

Potentially dangerous tool execution should run separately:

```text
Host
    |
    | Harness / session / LLM orchestration
    | - conversation history
    | - AGENTS.md
    | - API calls
    | - logs
    |
    | sends tool requests
    v
Separate sandbox
    |
    | runs bash/file/git/test tools
    | /workspace contains the project
```

Docker provides a local container per session. Modal provides a remote
sandbox. Both move the actual tool process outside the host harness
process.

The harness should send tool requests to the sandbox and receive results
from it. The sandbox should contain the project workspace and any
dependencies needed by the tools.

## Defense in depth

The future sandbox should not replace the current workspace guard.

Keep `_resolve_path()` as an additional layer:

1. `_resolve_path()` prevents an approved filesystem tool from leaving
   `/workspace`.
2. Docker/Modal prevents the tool process from freely accessing the host.

The two boundaries solve different problems:

- Workspace guard: keeps approved tool paths inside the project workspace.
- Sandbox: separates potentially dangerous execution from the host/harness.

## Security limits

A sandbox is not a guarantee of complete safety.

Docker protects against many accidents and ordinary host access, but a
determined malicious process may still exploit a container or Docker
configuration.

Modal provides stronger process and host separation, but secrets,
network access, and credentials still require careful scope.

The sandbox design should therefore use:

- minimal credentials
- fine-grained, repo-scoped tokens
- no unnecessary host mounts
- explicit network policy where possible
- short-lived credentials
- clear cleanup and revocation procedures

## Decision

Keep the current host-process workspace guard for the current controlled
file/Git tool surface.

When the harness adds arbitrary shell, build, test, package, plugin,
browser, or untrusted-code execution, move tool execution into a Docker or
Modal sandbox. Keep the workspace path guard as a second defense.
