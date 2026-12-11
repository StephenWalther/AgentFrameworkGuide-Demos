"""Prepare two fictional examples, then run a native LangSmith experiment locally."""

import argparse
import os
from argparse import Namespace
from contextlib import closing
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.tracers.langchain import wait_for_all_tracers
from langsmith import Client

from order_support import main as app
from order_support.evaluation_rules import EVALUATORS, fixture_inputs, reference_outputs

DATASET_NAME = "LangGraph order support — fictional orders v1"
OWNERSHIP = {"application":"langgraph-order-support-demo", "fixture_version":"order-support-v1"}


def prepare_dataset(client, agent):
    expected = [{"inputs":fixture_inputs(s), "outputs":reference_outputs(s)} for s in ("status", "replacement")]
    matches = list(client.list_datasets(dataset_name=DATASET_NAME))
    if len(matches) > 1:
        raise ValueError("Ambiguous dataset name.")
    if matches:
        dataset = matches[0]
        if not dataset.metadata or any(dataset.metadata.get(k) != v for k,v in OWNERSHIP.items()):
            raise ValueError("This is not the owned support dataset.")
    else:
        dataset = client.create_dataset(DATASET_NAME, metadata=OWNERSHIP, tag_value_ids=[agent.tag_value_id],
            description="Two fictional support requests with a fixed Wednesday date; no real commerce or automatic approval.")
        client.create_examples(dataset_id=dataset.id, examples=expected)
    examples = list(client.list_examples(dataset_id=dataset.id))
    actual = [{"inputs":e.inputs, "outputs":e.outputs} for e in examples]
    if sorted(actual, key=lambda e:e["inputs"]["scenario"]) != sorted(expected, key=lambda e:e["inputs"]["scenario"]):
        raise ValueError("Dataset conflicts with the fixtures; nothing was overwritten.")
    return dataset, examples


def target(inputs):
    if inputs != fixture_inputs(inputs["scenario"]):
        raise ValueError("Dataset inputs differ from the fictional context and service fixture.")
    identity = f"experiment-{uuid4().hex[:12]}"
    args = Namespace(action="start", scenario=inputs["scenario"], message=inputs["message"], conversation_id=identity)
    return app.run(args, inputs["service_fixture"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="baseline")
    args = parser.parse_args()
    load_dotenv(app.DEMO / ".env", override=False)
    with closing(Client()) as client:
        agent = client.agents.retrieve(os.environ["LANGSMITH_AGENT_ID"])
        dataset, examples = prepare_dataset(client, agent)
        print(f"Dataset: {dataset.url}")
        results = client.evaluate(target, data=examples, evaluators=EVALUATORS, experiment_prefix=f"support-{args.label}",
                                  metadata={"model":app.MODEL}, max_concurrency=0, num_repetitions=1, blocking=True)
        for row in results:
            if row["run"].error:
                raise RuntimeError("An evaluation target failed; inspect its native trace.")
            print(row["example"].inputs["scenario"] + ": " + ", ".join(
                f"{s.key}={s.score if s.score is not None else s.value}" for s in row["evaluation_results"]["results"]))
        wait_for_all_tracers()
        client.flush(timeout=10)


if __name__ == "__main__":
    main()
