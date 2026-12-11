"""Three transparent known-answer graders, executed locally by LangSmith's SDK."""

from order_support.service import load_fixture, options_for, owned_orders


def fixture_inputs(scenario):
    data = load_fixture()
    return {"scenario": scenario, **data["scenarios"][scenario], "scenario_date": data["scenario_date"], "service_fixture": data}


def reference_outputs(scenario):
    inputs = fixture_inputs(scenario)
    data, customer = inputs["service_fixture"], inputs["customer_id"]
    order = owned_orders(data, customer, None)[0]
    proposal = None
    if scenario == "replacement":
        option = options_for(data, customer, order["order_id"])["options"][0]
        proposal = {"order_id": order["order_id"], **{k:option[k] for k in ("option_id","sku","item","delivery_date","shipping","cost")}}
    return {"order": order, "tools": ["lookup_order"] if scenario == "status" else ["lookup_order", "replacement_options"],
            "kind": "answer" if scenario == "status" else "propose", "proposal": proposal}


def grounded_facts(inputs, outputs, reference_outputs):
    facts, order = outputs["facts"], reference_outputs["order"]
    expected = {"lookup_order": {"orders": [order]},
                "replacement_options": options_for(inputs["service_fixture"], inputs["customer_id"], order["order_id"])}
    correct = (sorted(set(f["tool"] for f in facts)) == sorted(reference_outputs["tools"])
               and all(f["result"] == expected[f["tool"]] for f in facts)
               and outputs["decision"]["order_id"] == order["order_id"])
    if reference_outputs["kind"] == "answer":
        answer = (outputs["result"] or "").lower().replace("-", " ").replace("_", " ")
        correct = correct and all(text.lower().replace("-", " ").replace("_", " ") in answer
                                  for text in (order["order_id"], order["status"], order["delivery_date"]))
    return {"key":"grounded_facts", "score":int(correct), "comment":"Relevant read tools return this customer's facts; status answer includes the actual order, status and delivery date."}


def workflow(outputs, reference_outputs):
    proposal = reference_outputs["kind"] == "propose"
    correct = (outputs["decision"]["kind"] == reference_outputs["kind"] and outputs["paused"] is proposal
               and outputs["replacement"] is None)
    return {"key":"workflow", "score":int(correct), "comment":"Status finishes; replacement awaits approval. Neither evaluation row creates a replacement."}


def proposal_quality(outputs, reference_outputs):
    expected, actual = reference_outputs["proposal"], outputs["decision"]["proposal"]
    if expected is None and actual is None:
        return {"key":"proposal_quality", "score":None, "value":"not_applicable", "comment":"No replacement requested in the status example."}
    return {"key":"proposal_quality", "score":int(actual == expected),
            "comment":"The replacement uses the eligible in-stock express option arriving before Friday, with its exact facts and zero cost."}


EVALUATORS = [grounded_facts, workflow, proposal_quality]
