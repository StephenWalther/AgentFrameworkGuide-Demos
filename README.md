# AgentFrameworkGuide Demos

Runnable examples for the Agent Framework Guide. This public repository contains the demos; the Next.js guide website is maintained separately.

## Available demos

- [LangGraph order support](langgraph/README.md): a five-node workflow with read tools, human approval, SQLite checkpoints, and a simulated replacement.
- [Shared order-support fixtures](common/order-support/fixtures.json): fictional customer, order, and shipping data.

Other framework directories are placeholders for future examples.

## Run the LangGraph demo

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```sh
git clone https://github.com/StephenWalther/AgentFrameworkGuide-Demos.git
cd AgentFrameworkGuide-Demos/langgraph
uv sync --locked
cp .env.example .env
chmod 600 .env
```

Configure your own OpenAI and LangSmith credentials in `.env` and register the LangSmith agent described in the [demo setup instructions](langgraph/README.md#setup-and-run). Then run:

```sh
uv run python -m order_support.main start --scenario status
uv run python -m order_support.main start --scenario replacement
```

The replacement workflow pauses for explicit approval. All orders, shipping options, and replacement records are fictional. No real shipment or charge is created.

## Offline tests

From `langgraph/`:

```sh
uv run python -m unittest order_support.test_support -v
```

Tests mock provider and tracing requests and use temporary checkpoint stores. Personal `.env` files, virtual environments, and checkpoint databases are ignored by Git.
