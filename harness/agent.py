import os
from dotenv import load_dotenv
from anthropic import Anthropic

from harness.tools import registry
from harness.memory import load_agents_md

load_dotenv()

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

        # 4. Call the model with the full conversation so far and all tools.
        response = client.messages.create(
            model=MODEL,
            max_tokens=1024,
            messages=messages,
            system=system_blocks,
            extra_body=EXTRA_BODY,
            tools=registry.get_anthropic_schemas()
        )

        tool_round = 0
        while True:
            tool_uses = [
                block for block in response.content if block.type == "tool_use"
            ]
            if not tool_uses:
                break
            if tool_round >= MAX_TOOL_ROUNDS:
                raise RuntimeError(
                    f"Model requested tools for {MAX_TOOL_ROUNDS} consecutive rounds"
                )

            # Step 1: record the model's tool-call message in history so the
            # upcoming tool-result messages have something to reference.
            messages.append({
                "role": "assistant",
                "content": [
                    _assistant_content_block(block)
                    for block in response.content
                ],
            })

            # Step 2: run each requested tool and append its result to history,
            # using the matching tool_use_id so the model can pair them up.
            tool_results = []
            for call in tool_uses:
                result = registry.dispatch(call.name, call.input)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": call.id,
                    "content": result,
                })
            messages.append({"role": "user", "content": tool_results})

            # Step 3: re-call the model now that the tool results are in
            # context. This second call produces the model's final text reply.
            response = client.messages.create(
                model=MODEL,
                max_tokens=1024,
                messages=messages,
                system=system_blocks,
                extra_body=EXTRA_BODY,
                tools=registry.get_anthropic_schemas(),
            )
            tool_round += 1

        # By here, response is the model's final text response for this turn —
        # either from the first call (no tools needed) or the second (after dispatch).
        assistant_text = "".join(
            block.text for block in response.content if block.type == "text"
        ) or "(no text response)"
        messages.append({"role": "assistant", "content": assistant_text})

        print(f"\nagent > {assistant_text}\n")



if __name__ == "__main__":
    run()