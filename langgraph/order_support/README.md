# Order support

A command-line demo that looks up fictional orders and asks for approval before recording a simulated replacement. No real shipment or charge is created.

## Setup

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. From the repository root, install dependencies:

   ```sh
   cd langgraph
   uv sync --locked
   ```

3. If you have not configured this demo yet, create the configuration file:

   ```sh
   cp .env.example .env
   chmod 600 .env
   ```

4. Edit `langgraph/.env` with your `OPENAI_API_KEY`, `LANGSMITH_API_KEY`, and `LANGSMITH_WORKSPACE_ID`. In that LangSmith workspace, [register an external agent](https://docs.langchain.com/langsmith/create-an-agent) with the identifier `langgraph-order-support-demo`. Keep the other template values, adjusting `LANGSMITH_ENDPOINT` if your workspace uses another region.

## Run in VS Code

After setup, open the demos repository or the multi-root workspace in VS Code with the Microsoft Python and Python Debugger extensions installed.

1. Stop any existing debug session and open **Run and Debug**.
2. Select **Order support: status** or **Order support: replacement**.
3. Press **F5** to debug, or use **Run → Run Without Debugging**.

These launch configurations set the Python environment, module, arguments, and working directory. Use them instead of the editor's **Run Python File** button.

For a paused replacement, select **Order support: approve or reject**, run it, paste the printed Conversation ID, and choose your decision.

## Run in Terminal

Use these commands in Terminal or VS Code's integrated terminal. Start in `langgraph/`, the parent of this folder. If your prompt currently ends in `order_support`, first run `cd ..`.

Check an order's status:

```sh
uv run python -m order_support.main start --scenario status
```

Request a replacement:

```sh
uv run python -m order_support.main start --scenario replacement
```

When the demo pauses, read the proposal and copy the printed **Conversation ID**. Replace `PASTE_ID_HERE` below with that actual ID:

```sh
uv run python -m order_support.main resume --conversation-id "PASTE_ID_HERE" --decision approve
```

Use `--decision reject` to decline instead. If the demo asks a clarification question, resume with `--reply "your answer"` instead of `--decision approve`.

If you see `No module named 'order_support'`, check that you are running from `langgraph/`. Running `python -m order_support.main` inside `order_support/`, or running `main.py` directly, does not give Python the package location it needs.
