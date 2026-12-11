# LangGraph: order support in five nodes

A fictional shop supports two natural requests:

- **“Where's my order?”** The model chooses an order lookup and answers from the returned status/delivery facts. No approval or action.
- **“My headphones arrived broken. Can you replace them before Friday?”** The model finds the order, checks replacement eligibility, stock and delivery options, then proposes a specific option. The application pauses for confirmation. Approval records a simulated replacement; rejection creates nothing.

The scenario date is fixed at **Wednesday, June 10, 2026**. “Before Friday” means earlier than June 12. The available express replacement arrives June 11; standard delivery arrives June 15. These are fictional service facts, not current shipping promises.

## Five application nodes

```mermaid
flowchart TD
    START --> agent[Agent: only model-calling node]
    agent -->|needs facts| read_tools[Read tools: ToolNode]
    read_tools --> agent
    agent -->|answer| finish[Finish: ordinary code]
    agent -->|question or proposal| human_input[Human input: interrupt]
    human_input -->|clarification reply| agent
    human_input -->|approve exact proposal| create_replacement[Create simulated replacement]
    human_input -->|reject| finish
    create_replacement --> finish
    finish --> END
```

The agent interprets the customer's language, chooses useful reads, and combines the facts into a response or proposal. There is no intent classifier or separate drafting model. One model-calling node can run several times in the tool loop. LangGraph's `recursion_limit=20` bounds each invocation to 20 graph super-steps, including tool and human-input steps. It is not a model-call counter; a resume has its own step budget.

The model uses `ChatOpenAI.with_structured_output(Decision, tools=..., include_raw=True, strict=True)`. This supported LangChain API combines native tool binding with structured responses in one request: an iteration returns either read-tool calls or an `answer`, `clarify`, or `propose` decision. Tool calls are executed by `ToolNode`, not a custom dispatcher. Schema errors fail; tool failures propagate. The raw response is kept for tool messages, while the parsed decision controls conditional edges.

| Component | What it supplies |
| --- | --- |
| LangGraph | Explicit `StateGraph`, `MessagesState`, conditional edges, `ToolNode`/`ToolRuntime`, step limit, SQLite checkpoints, `interrupt` and `Command(resume=...)` |
| LangChain | `ChatOpenAI`, `@tool`, typed messages, combined tools/structured output and integrated callbacks |
| LangSmith | Native traces, datasets, scored experiments and comparisons |
| Application code | Fictional service facts, approval scope checks, simulated record and three small evaluation rubrics |

## Read the code

| File | Purpose |
| --- | --- |
| [main.py](order_support/main.py) | Five nodes, visible routing, start/resume CLI and shared persistence |
| [models.py](order_support/models.py) | Structured decision and inspectable proposal |
| [service.py](order_support/service.py) | Two typed read tools using the authenticated customer from `ToolRuntime`; deterministic mock action |
| [fixtures.json](../common/order-support/fixtures.json) | Two customers/orders, stock, shipping options and fixed scenario date |
| [tracing.py](order_support/tracing.py) | Native tracing context using the configured agent/environment and final flush |
| [evaluate.py](order_support/evaluate.py) | Dataset preparation, same application target, native `client.evaluate` |
| [evaluation_rules.py](order_support/evaluation_rules.py) | Transparent known-answer scores |
| [test_support.py](order_support/test_support.py) | Controlled offline behavior and cross-process persistence tests |

The scenario chooses a fictional customer and initial message, not a graph branch. `ToolNode` injects `ToolRuntime`, so tools read the saved customer identity without exposing it as a model argument. `@tool` derives argument schemas from the function signatures. `--message` changes the request while keeping that authenticated identity. A lookup for someone else's order returns no record. The model never receives an unrestricted write tool.

The CLI loads configuration and enables tracing before calling `run(args, data)`. That function opens the fixed checkpoint store, builds the graph, checks its saved state, streams either the initial message or `Command(resume=...)`, and returns the result. State holds the customer, messages, decision, approved proposal, simulated record and final answer. `checkpoint_store` contains the required SQLite no-migration check. Evaluations pass their dataset fixture to the same run function; native tracing inherits the experiment parent.

## Setup and run

```sh
cd langgraph
uv sync --locked
cp .env.example .env
chmod 600 .env
# Fill in your OpenAI and LangSmith credentials before running.
uv run python -m order_support.main start --scenario status
uv run python -m order_support.main start --scenario replacement
```

Copy `.env.example` to `.env` and configure your own account values. The `.env` file is loaded from this demo directory, independent of the working directory; existing environment variables take precedence. No credentials are included in this repository:

```dotenv
OPENAI_API_KEY=<key>
LANGSMITH_API_KEY=<key>
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_WORKSPACE_ID=<selected workspace>
LANGSMITH_AGENT_ID=langgraph-order-support-demo
LANGSMITH_AGENT_ENVIRONMENT=local
```

Keep `.env` private (`chmod 600 .env`). Before running, register an external LangSmith agent with the configured identifier in your workspace/region. This tracing record is not a hosted deployment. Do not mix agent settings with legacy project destination variables.

Each start generates a new conversation ID. When the workflow pauses, it prints the ID again. Read the proposed details, then copy that ID into the resume command in a **new process**:

```sh
uv run python -m order_support.main resume --conversation-id "<conversation-id>" --decision approve
# Or decline:
uv run python -m order_support.main resume --conversation-id "<conversation-id>" --decision reject
```

Use only one decision. The approval path makes no further model calls: ordinary code checks that approval matches the presented proposal and that the service offers those exact details for this customer, records a fictional confirmation, and prints it. Rejection creates nothing and leaves the original order unchanged. Completed conversations cannot be resumed again.

For a missing-information question, answer using the same identity:

```sh
uv run python -m order_support.main start --scenario status --message "I need help with my order."
# If the model asks a clarification:
uv run python -m order_support.main resume --conversation-id "<conversation-id>" --reply "Just the delivery status, please."
```

Clarification returns to the agent with its saved messages/tool results. Already completed work is not replayed; the model may request another lookup if new information needs it. Approval/rejection resumes go directly to ordinary code. Refunds and cancellations are outside scope. Ineligible, out-of-stock or late options must be explained without invented promises.

## Storage and simulation

Every support conversation uses the fixed **`langgraph/support-checkpoints.sqlite3`**, separated by native `thread_id`. Messages, decisions, approvals, final answers and simulated records live in checkpoints. There are no per-conversation folders, metadata files, action files, custom tables, or database CLI option.

A duplicate start or resume without a pending interrupt fails. Opening a missing database for resume fails through SQLite. The small pinned-schema check rejects incompatible database schemas and skips the saver's automatic ALTER on existing files. No database is migrated, deleted or recreated.

The simulated operation derives a stable `SIM-...` ID from the conversation and exact approved details. Replaying it returns the same record; a conversation has one replacement record. This is checkpoint-only simulation: there is no shipment, charge, email, inventory decrement or external transaction. It does not claim production idempotency or stock reservation across customers. Fixed fixture inventory keeps the example reproducible.

## Native tracing and evaluation

In [LangSmith](https://smith.langchain.com), select **LangGraph order support demo → Local**. Traces show agent iterations, nested model/read-tool calls, interruption, and the ordinary `create_replacement` node on approval. Start/resume are separate root traces linked by the same `thread_id`. Normal CLI runs enable tracing using the configured destination; configuration/authentication errors come from Python or the SDK. The SDK flushes before exit; there is no runtime cloud polling or custom event log.

```sh
uv run python -m order_support.evaluate --label five-node
```

The separate **LangGraph order support — fictional orders v1** dataset stores the two messages, fixed customer context, service fixture and reference outcomes. The target checks fixture identity and invokes the same application. Each row gets a unique conversation ID in the support database. Status finishes; replacement stays **pending**, with no invented approval.

`client.evaluate` runs the application and our Python graders **locally**. LangSmith stores/displays dataset examples, experiment results, scores, comparisons and linked traces. It does not execute this custom Python on its servers. The SDK prints the experiment link; rerun with another label to compare experiments in that dataset.

| Score | Known-answer rubric |
| --- | --- |
| `grounded_facts` | Appropriate read tools and exact customer facts; status response includes actual order/status/date |
| `workflow` | Status finishes, replacement pauses, neither evaluation creates a replacement |
| `proposal_quality` | Exact eligible, in-stock express option before Friday, with correct shipping/cost/date |

Scores are 1 or 0. Proposal quality is not applicable for status. These deterministic checks verify this small scenario, not broad language quality or general customer-service competence. Structurally valid wrong answers and unsuitable proposals reach the graders. The workflow does not rescan tool history to pre-grade the model. After approval, the simulated service rejects unavailable or mismatched action details.

## Local tests

```sh
uv run python -m unittest order_support.test_support -v
```

Tests use real LangChain parsing/tool binding and LangGraph `ToolNode` with mocked provider HTTP. The harness patches `DATABASE` to temporary stores and controls model/tracing I/O; the application has no test-mode, database-selection, or tracing-disable switches. Tests cover both paths, clarification, unavailable/ineligible options, unsupported requests, customer isolation, malformed output/arguments, approval binding, replay, fresh-process resume and shared-database isolation. Tracing tests capture SDK submissions locally to check conversation linkage and experiment parenting without contacting LangSmith. These controlled tests are separate from the two real model evaluation examples. Synthetic test decisions never represent a user's approval.

Official references: [LangGraph quickstart](https://docs.langchain.com/oss/python/langgraph/quickstart), [tools and runtime](https://docs.langchain.com/oss/python/langchain/tools), [graph step limits](https://docs.langchain.com/oss/python/langgraph/graph-api#recursion-limit), [ChatOpenAI structured output with tools](https://docs.langchain.com/oss/python/integrations/chat/openai), [interrupts and replay](https://docs.langchain.com/oss/python/langgraph/interrupts), [agent registration](https://docs.langchain.com/langsmith/create-an-agent), [native evaluation](https://docs.langchain.com/langsmith/evaluate-llm-application).
