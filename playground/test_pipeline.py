# %% [markdown]
# # AI Pipeline Playground
# Run each cell in VS Code / Cursor Jupyter Interactive (`Shift + Enter`) or run the whole script with:
# `uv run python playground/test_pipeline.py`

# %%
import sys
from pathlib import Path

import nest_asyncio

# 1. Ensure the project root is on sys.path so `from app...` works from anywhere (including Jupyter Interactive)
PROJECT_ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
if (PROJECT_ROOT / "app").is_dir():
    root_dir = PROJECT_ROOT
elif (PROJECT_ROOT.parent / "app").is_dir():
    root_dir = PROJECT_ROOT.parent
else:
    root_dir = PROJECT_ROOT

if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

# 2. Patch asyncio event loop so `run_sync()` works smoothly inside Jupyter Interactive
nest_asyncio.apply()

from app.ai.agent import write_reply
from app.ai.classifier import classify
from app.ai.decide import decide
from app.ai.rules import CUSTOMER_STEPS, resolve_issue
from app.ai.schemas import AgentReply, Classification, Decision

print(f"Loaded project from: {root_dir}")


# %%
def format_test_thread(
    question: str,
    subject: str = "Customer inquiry",
    customer_email: str = "Alex <alex@example.com>",
) -> str:
    """Format a plain question the exact same way `app.gmail.format_thread` formats a Gmail thread."""
    return f"Subject: {subject}\n\nCustomer ({customer_email}):\n{question}"


def inspect_pipeline(
    question: str,
    subject: str = "Customer inquiry",
    has_attachments: bool = False,
) -> tuple[Classification, AgentReply | None, Decision]:
    """Run a question through every step of the AI pipeline and print each Pydantic model returned."""
    thread = format_test_thread(question, subject=subject)
    print("=" * 80)
    print(f"INPUT THREAD:\n{thread}")
    print("-" * 80)

    # Step 1: Classifier
    classification = classify(thread)
    print("\n1. Classification Model:")
    print(classification.model_dump_json(indent=2))

    # Check if we escalate before calling the support agent (same logic as `decide()`)
    if has_attachments or classification.needs_human:
        reason = "The email has attachments" if has_attachments else classification.reason
        decision = Decision(
            action="escalate",
            section=classification.section,
            reply=classification.acknowledgement,
            reason=reason,
            proposed_action=None,
        )
        print("\n2. AgentReply Model:\n   (Skipped because needs_human=True or has_attachments=True)")
        print("\n3. Final Decision Model:")
        print(decision.model_dump_json(indent=2))
        return classification, None, decision

    # Step 2: Support Agent (with knowledge base tool calls)
    agent_reply = write_reply(thread, classification.section)
    print("\n2. AgentReply Model:")
    print(agent_reply.model_dump_json(indent=2))

    # Step 3: Python Decision Logic (same logic as `app.ai.decide.decide`)
    proposed_action = None
    if agent_reply.action == "escalate":
        decision = Decision(
            action="escalate",
            section=classification.section,
            reply=classification.acknowledgement,
            reason=agent_reply.reasoning,
        )
    elif not agent_reply.enough_information:
        decision = Decision(
            action="escalate",
            section=classification.section,
            reply=classification.acknowledgement,
            reason="The knowledge base does not answer this",
        )
    elif agent_reply.issue and (step := resolve_issue(agent_reply.issue)) not in CUSTOMER_STEPS:
        proposed_action = step
        decision = Decision(
            action="escalate",
            section=classification.section,
            reply=classification.acknowledgement,
            reason=f"Next step: {step}",
            proposed_action=proposed_action,
        )
    elif agent_reply.promises_an_action:
        decision = Decision(
            action="escalate",
            section=classification.section,
            reply=classification.acknowledgement,
            reason="The reply promises an action",
        )
    else:
        decision = Decision(
            action="reply",
            section=classification.section,
            reply=agent_reply.reply,
            reason=agent_reply.reasoning,
        )

    print("\n3. Final Decision Model:")
    print(decision.model_dump_json(indent=2))
    return classification, agent_reply, decision


# %% [markdown]
# ## Test Case 1: Sizing Question
# **Expected:** Reply recommending the 11' board

# %%
if __name__ == "__main__":
    c1, a1, d1 = inspect_pipeline(
        question="Which paddle board should I get? I weigh 90 kg.",
        subject="Paddle board size",
    )

# %% [markdown]
# ## Test Case 2: Slow Leak Troubleshooting
# **Expected:** Reply with the valve check steps

# %%
if __name__ == "__main__":
    c2, a2, d2 = inspect_pipeline(
        question="My board loses air overnight.",
        subject="Board losing air",
    )

# %% [markdown]
# ## Test Case 3: Damaged Shelving Panel
# **Expected:** Acknowledgement, escalate (`needs-human`), `proposed_action` is `ship-panels`

# %%
if __name__ == "__main__":
    c3, a3, d3 = inspect_pipeline(
        question="Panel 4 of my HP-S3 is cracked. Order 112-4839201-5528341.",
        subject="Cracked panel",
    )

# %% [markdown]
# ## Test Case 4: Refund / Angry Customer
# **Expected:** Acknowledgement, escalate (`needs-human`)

# %%
if __name__ == "__main__":
    c4, a4, d4 = inspect_pipeline(
        question="I want my money back, this is ridiculous.",
        subject="Refund",
    )

# %% [markdown]
# ## Custom Question Cell
# Try your own question or call `decide(format_test_thread("..."))` directly:

# %%
# custom_classification, custom_agent_reply, custom_decision = inspect_pipeline(
#     question="Your custom question here",
#     subject="Custom test",
# )
