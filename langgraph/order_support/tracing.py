"""Native LangSmith tracing; start and resume share a conversation identity."""

import os
from contextlib import closing, contextmanager

from langchain_core.tracers.langchain import wait_for_all_tracers
from langsmith import Client, agent_address, tracing_context


@contextmanager
def tracing_session():
    address = agent_address(os.environ["LANGSMITH_AGENT_ID"], os.environ["LANGSMITH_AGENT_ENVIRONMENT"])
    with closing(Client()) as client:
        with tracing_context(enabled=True, address=address, client=client):
            try:
                yield
            finally:
                wait_for_all_tracers()
                client.flush(timeout=10)
    print(f"LangSmith: https://smith.langchain.com — {address['id']} / {address['environment']}")
