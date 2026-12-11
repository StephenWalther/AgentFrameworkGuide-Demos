"""Two factual read tools and a checkpoint-only simulated replacement service."""

import json
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime

FIXTURE = Path(__file__).resolve().parents[2] / "common/order-support/fixtures.json"


def load_fixture():
    return json.loads(FIXTURE.read_text())


def owned_orders(data, customer_id, order_id):
    return [{"order_id": identity, **order} for identity, order in data["orders"].items()
            if order["customer_id"] == customer_id and (order_id is None or identity == order_id)]


def options_for(data, customer_id, order_id):
    orders = owned_orders(data, customer_id, order_id)
    if not orders:
        return {"order_id": order_id, "found": False, "eligible": False, "reason": "Order not found for this customer.", "options": []}
    order = orders[0]
    return {"order_id": order_id, "found": True, "eligible": order["replacement_eligible"],
            "reason": order["eligibility_reason"],
            "options": [option for option in data["replacement_options"][order["sku"]] if option["stock"] > 0]
                       if order["replacement_eligible"] else []}


def read_tools(data):
    # ToolNode supplies runtime; customer identity is not a model-selected argument.
    @tool
    def lookup_order(order_id: str | None, runtime: ToolRuntime) -> dict:
        """Read this customer's orders and their actual delivery status. Use null if the order ID is unknown."""
        return {"orders": owned_orders(data, runtime.state["customer_id"], order_id)}

    @tool
    def replacement_options(order_id: str, runtime: ToolRuntime) -> dict:
        """Read damaged-item replacement eligibility, available stock, shipping dates and cost for an order."""
        return options_for(data, runtime.state["customer_id"], order_id)

    return [lookup_order, replacement_options]


def simulate_replacement(data, customer_id, conversation_id, approved):
    """Return one deterministic fictional record. No external side effect or inventory mutation."""
    options = options_for(data, customer_id, approved["order_id"])["options"]
    if not any(all(approved[key] == option[key] for key in approved if key != "order_id") for option in options):
        raise ValueError("Approved details must match an available replacement option for this customer.")
    action_id = uuid5(NAMESPACE_URL, conversation_id + json.dumps(approved, sort_keys=True))
    return {"replacement_id": f"SIM-{action_id}", "status": "simulated_created", **approved}
