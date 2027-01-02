import os
import logging
from dotenv import load_dotenv
from anthropic import Anthropic

from harness.tools import registry
from harness.memory import load_agents_md

load_dotenv()
logger = logging.getLogger(__name__)

# load_dotenv() loads .env values into the process environment.
# os.getenv() checks that process environment, including values loaded by
# dotenv. Existing shell/process variables take precedence over .env.
KIMI_API_KEY = os.getenv("KIMI_API_KEY")
KIMI_BASE_URL = os.getenv("KIMI_BASE_URL")

# Provider selection is configuration-time. If KIMI_API_KEY is present and
# non-empty, use Kimi's Anthropic-compatible endpoint. Otherwise use Anthropic.
if KIMI_API_KEY:
    if not KIMI_BASE_URL:
        raise RuntimeError(
            "KIMI_API_KEY is set, but KIMI_BASE_URL is missing. "
            "Set both variables or unset KIMI_API_KEY."
        )
    PROVIDER = "kimi"
    MODEL = "kimi-k2.6"
    client = Anthropic(
        api_key=KIMI_API_KEY,
        base_url=KIMI_BASE_URL,
    )
    # K2.6 supports thinking and non-thinking modes. Disable thinking for
    # a normal text-only response.
    EXTRA_BODY = {"thinking": {"type": "disabled"}}
else:
    PROVIDER = "anthropic"
    MODEL = "claude-haiku-5-5"
    client = Anthropic()  # Reads ANTHROPIC_API_KEY from environment, default base URL.
    EXTRA_BODY = {}

SYSTEM_PROMPT = """

You are a coding assistant running in a terminal, helping a developer with software engineering tasks.

Be concise. Prefer short, direct answers over long ones. When the user asks for code, return the code with minimal explanation unless they ask for more.

When returning code, use fenced code blocks and specify the language.

You have access to five filesystem tools — read, write, list, mkdir, delete — operating on a workspace directory. Use them whenever a task involves reading, modifying, or organizing files. Paths are relative to
the workspace root. Prefer reading and writing real files over describing them in conversation.

You also have six git tools — git_status, git_diff, git_log, git_commit, git_checkout, git_branch — for versioning your work. The workspace is
already initialized as a git repo. Use git to:
- Commit frequently. Small, focused commits are easier to roll back.
- Commit before doing anything risky (large rewrites, deleting files, restructuring). A commit before the risky step gives you a recovery point.
- Write meaningful commit messages — describe what changed and why, in the present tense (e.g., "add user authentication module").
- Branch experiments. When trying an alternative approach, create a branch first so the main line of work stays intact.

You have one more tool: `bash`. It executes shell commands in the           
workspace with full shell interpretation — pipes, redirects, and command
chaining all work. Use bash for anything the specific tools above don't
cover: running scripts (python foo.py, node foo.js), invoking system
utilities (grep, find, curl, wc, sort, awk), installing packages
(pip install ...), or exploring the environment (ls, pwd, which python).

Prefer the specific tools when they apply. If the task is to read a
file, use `read`, not `bash("cat file.md")`. If the task is to commit,
use `git_commit`, not `bash("git commit ...")`. The specific tools are
safer, faster, and clearer to trace. Reach for `bash` when the specific
tools don't cover what you need — which is often, because software work
is varied.

Bash commands see the workspace as their working directory. `cd` inside
a bash command does not persist to the next tool call; each bash
invocation starts fresh from the workspace root.

The workspace contains an `AGENTS.md` file — your durable memory across sessions. It is automatically loaded into your context at the start of
every session. Update it (using the `write` tool) when you learn something worth remembering for future sessions. Good things to write:
- Project context: what this codebase is, what it does, who uses it
- Conventions you've observed: code style, libraries, naming patterns
- Decisions that have been made and the reasoning behind them
- Gotchas: quirks, non-obvious dependencies, things that have tripped up earlier sessions
- Active tasks: what's currently being worked on (clear when complete)

When updating AGENTS.md, preserve the existing structure (the section headings). Add to the relevant section instead of replacing the whole file. If the section starts with a parenthetical hint like "(What is
this project?)", replace the hint with real content as you fill it in.

"""

MAX_TOOL_ROUNDS = 10
MAX_TOKENS = 1024


def _log_response_usage(response, phase):
    """Log response termination and output budget usage without response content."""
    usage = getattr(response, "usage", None)
    output_tokens = getattr(usage, "output_tokens", None)
    logger.warning(
        "model response phase=%s provider=%s model=%s stop_reason=%s "
        "output_tokens=%s max_tokens=%s",
        phase,
        PROVIDER,
        MODEL,
        getattr(response, "stop_reason", None),
        output_tokens,
        MAX_TOKENS,
    )


def _assistant_content_block(block):
    """Convert a response block to a message-history block."""
    if block.type == "text":
        return {"type": "text", "text": block.text}
    if block.type == "tool_use":
        return {
            "type": "tool_use",
            "id": block.id,
            "name": block.name,
            "input": block.input,
        }
    return block.model_dump(exclude_none=True)


def run():
    """Run the agent's conversation loop until the user quits."""

    # Load AGENTS.md once at session start. Anthropic's system parameter
    # accepts a list of text blocks, so the harness prompt and project memory
    # are separate blocks within the same system instruction.
    agents_md = load_agents_md()
    system_blocks = [
        {"type": "text", "text": SYSTEM_PROMPT},
        {
            "type": "text",
            "text": f"Project memory from AGENTS.md:\n\n{agents_md}",
        },
    ]

    # The conversation history. This is the entire memory of the agent.
    # Anthropic's API receives the system prompt separately from messages.
    messages = []

    print(
        f"Using {PROVIDER} model {MODEL} at {client.base_url}\n"
        "Agent ready. Type 'quit' or 'exit' to leave.\n"
    )

    while True:

        # 1. Get input from the user
        user_input = input("you > ").strip()

        # 2. Allow the user to leave cleanly
        if user_input in {"quit", "exit"}:
            print("Goodbye.")
            break

        # Skip empty lines without making a model call
        if not user_input:
            continue

        # 3. Append the user's message to the history
        messages.append({
            "role": "user",
            "content": user_input
        })

        # 4. Start a ReAct cycle: reason -> tool call -> tool result -> reason.
        #
        # The first model call may return either final text or one or more
        # Anthropic "tool_use" blocks. The loop below keeps calling the model
        # whenever tools are requested, returning each tool result to the model
        # so it can reason about the result and decide what to do next.
        response = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            messages=messages,
            system=system_blocks,
            extra_body=EXTRA_BODY,
            tools=registry.get_anthropic_schemas()
        )
        _log_response_usage(response, "initial")

        # ReAct loop: continue while the model requests tools. Each pass through
        # this loop represents one tool round: execute the requested tools,
        # append their results to history, then ask the model to reason again.
        tool_round = 0
        while True:
            tool_uses = [
                block for block in response.content if block.type == "tool_use"
            ]
            # No tool_use blocks means the model has finished reasoning and
            # returned its final text response for this user turn.
            if not tool_uses:
                break
            if tool_round >= MAX_TOOL_ROUNDS:
                raise RuntimeError(
                    f"Model requested tools for {MAX_TOOL_ROUNDS} consecutive rounds"
                )

            # Step 1 (reason -> tool call): record the model's tool-use blocks
            # in history. Anthropic requires the original tool_use IDs to remain
            # in the conversation so it can match the upcoming tool results.
            messages.append({
                "role": "assistant",
                "content": [
                    _assistant_content_block(block)
                    for block in response.content
                ],
            })

            # Step 2 (execute tools): run each requested tool. Each result uses
            # the matching tool_use_id so Anthropic can pair it with the exact
            # tool call that produced it.
            tool_results = []
            for call in tool_uses:
                input_keys = (
                    sorted(call.input)
                    if isinstance(call.input, dict)
                    else []
                )
                logger.debug(
                    "dispatching tool name=%s id=%s input_type=%s input_keys=%s",
                    call.name,
                    call.id,
                    type(call.input).__name__,
                    input_keys,
                )
                if call.name == "write":
                    content_present = (
                        isinstance(call.input, dict)
                        and "content" in call.input
                    )
                    content = call.input.get("content") if content_present else None
                    content_type = type(content).__name__ if content_present else "missing"
                    content_length = (
                        len(content)
                        if content_present and isinstance(content, (str, bytes))
                        else None
                    )
                    if content_present:
                        logger.debug(
                            "write content_present=true content_type=%s content_length=%s",
                            content_type,
                            content_length,
                        )
                    else:
                        logger.warning(
                            "write tool call missing content provider=%s model=%s "
                            "id=%s input_keys=%s",
                            PROVIDER,
                            MODEL,
                            call.id,
                            input_keys,
                        )
                result = registry.dispatch(call.name, call.input)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": call.id,
                    "content": result,
                })
            messages.append({"role": "user", "content": tool_results})

            # Step 3 (tool result -> reason again): send the tool results back
            # to the model as a user message. The next response may contain
            # another tool_use block, which keeps the ReAct loop going, or final
            # text, which exits the loop.
            response = client.messages.create(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                messages=messages,
                system=system_blocks,
                extra_body=EXTRA_BODY,
                tools=registry.get_anthropic_schemas(),
            )
            _log_response_usage(response, "after_tool")
            tool_round += 1

        # By here, response is the model's final text response for this turn —
        # either from the first call (no tools needed) or after one or more
        # tool-result -> reason-again ReAct rounds.
        assistant_text = "".join(
            block.text for block in response.content if block.type == "text"
        ) or "(no text response)"
        messages.append({"role": "assistant", "content": assistant_text})

        print(f"\nagent > {assistant_text}\n")



if __name__ == "__main__":
    run()