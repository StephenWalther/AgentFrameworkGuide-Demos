"""Controlled offline tests: real graph/tools/parsing, mocked model and tracing I/O."""

import copy
import io
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from contextlib import closing, nullcontext, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import UUID, uuid4

import httpx2
from langchain_openai import ChatOpenAI
from langchain_core.tracers.langchain import wait_for_all_tracers
from langgraph.prebuilt.tool_node import ToolInvocationError
from langgraph.errors import GraphRecursionError
from langsmith import Client, trace, tracing_context
from order_support import main as app
from order_support import evaluate, tracing
from order_support.evaluation_rules import fixture_inputs, reference_outputs, grounded_facts, workflow, proposal_quality
from order_support.service import load_fixture


def call(name, **args):
    return {"calls":[{"id":f"call-{name}", "type":"function", "function":{"name":name, "arguments":json.dumps(args)}}]}


def decision(kind="answer", message="ORD-1001 is in transit; delivery is expected 2026-06-11.", order_id="ORD-1001", proposal=None):
    return dict(kind=kind, message=message, order_id=order_id, proposal=proposal)


def script(scenario):
    steps = [call("lookup_order", order_id=None)]
    if scenario == "status":
        return steps + [decision()]
    return steps + [call("replacement_options", order_id="ORD-2002"), decision("propose",
        "Express replacement can arrive 2026-06-11, before Friday. Confirm?", "ORD-2002", reference_outputs("replacement")["proposal"])]


def mock_model(responses):
    requests = []
    def respond(request):
        requests.append(json.loads(request.content))
        response = responses[len(requests)-1]  # Unexpected additional model calls fail.
        message = ({"role":"assistant", "content":None, "tool_calls":response["calls"]} if "calls" in response
                   else {"role":"assistant", "content":json.dumps(response)})
        return httpx2.Response(200, request=request, json={"id":"chatcmpl-test", "object":"chat.completion", "created":0,
            "model":app.MODEL, "choices":[{"index":0,"message":message,"finish_reason":"tool_calls" if "calls" in response else "stop"}]})
    model = ChatOpenAI(model=app.MODEL, api_key="synthetic-test-key", max_retries=0,
                      http_client=httpx2.Client(transport=httpx2.MockTransport(respond)))
    return model, requests


class SupportTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="support-test-")
        self.addCleanup(folder.cleanup)
        self.database = Path(folder.name) / "support.sqlite3"
        self.enterContext(patch.object(app, "DATABASE", self.database))
        self.enterContext(tracing_context(enabled=False))

    def start(self, scenario="replacement", identity="test", responses=None, data=None, message=None):
        model, requests = mock_model(responses if responses is not None else script(scenario))
        self.addCleanup(model.root_client.close)
        args = Namespace(action="start", scenario=scenario, message=message, conversation_id=identity)
        with patch.object(app, "chat_model", return_value=model), redirect_stdout(io.StringIO()):
            result = app.run(args, data if data is not None else load_fixture())
        return result, requests

    def snapshot(self, identity):
        with app.checkpoint_store(create=False) as saver:
            return app.build_graph(saver, load_fixture()).get_state({"configurable":{"thread_id":identity}})

    def resume_process(self, identity, flag, answer, responses=None):
        code = """import json,sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch
from langsmith import tracing_context
from order_support import main as app
from order_support.test_support import mock_model
responses = json.load(sys.stdin) or []
model, requests = mock_model(responses)
with tracing_context(enabled=False), patch.object(app, 'tracing_session', return_value=nullcontext()), \\
     patch.object(app, 'DATABASE', Path(sys.argv[1])), patch.object(app, 'load_dotenv'), patch.object(app, 'chat_model', return_value=model):
    result = app.main(sys.argv[2:])
assert len(requests) == len(responses)
model.root_client.close()
print('RESULT:' + json.dumps(result))
"""
        process = subprocess.run([sys.executable, "-c", code, str(self.database),
            "resume", "--conversation-id", identity, flag, answer], input=json.dumps(responses),
            cwd=app.DEMO, capture_output=True, text=True, timeout=20)
        self.assertEqual(process.returncode, 0, process.stderr)
        return json.loads(next(line[7:] for line in process.stdout.splitlines() if line.startswith("RESULT:")))

    def test_status_and_replacement_use_native_tools_and_structured_outputs(self):
        for scenario, calls in [("status",2),("replacement",3)]:
            result, requests = self.start(scenario, scenario)
            self.assertEqual(len(requests), calls)
            self.assertEqual(result["paused"], scenario == "replacement")
            self.assertIsNone(result["replacement"])
            self.assertEqual([f["tool"] for f in result["facts"]], reference_outputs(scenario)["tools"])
            self.assertEqual(requests[0]["response_format"]["json_schema"]["name"], "Decision")
            self.assertEqual({t["function"]["name"] for t in requests[0]["tools"]}, {"lookup_order","replacement_options"})
            self.assertTrue(all(not {"customer_id","runtime"} & t["function"]["parameters"]["properties"].keys() for t in requests[0]["tools"]))
            self.assertTrue(any(m["role"] == "tool" for m in requests[-1]["messages"]))
            self.assertEqual(workflow(result, reference_outputs(scenario))["score"], 1)
            self.assertEqual(grounded_facts(fixture_inputs(scenario),result,reference_outputs(scenario))["score"],1)
        self.assertEqual([p.name for p in self.database.parent.iterdir()], ["support.sqlite3"])

    def test_fresh_process_approve_reject_isolation_and_stable_action(self):
        for choice in ("approve","reject"):
            self.start(identity=choice)
        for choice in ("approve","reject"):
            other = "reject" if choice == "approve" else "approve"
            untouched = self.snapshot(other)
            result = self.resume_process(choice, "--decision", choice)
            self.assertEqual(self.snapshot(other), untouched)
            if choice == "approve":
                record = result["replacement"]
                self.assertEqual(record["status"], "simulated_created")
                state = self.snapshot(choice).values
                replay = app.create_replacement(state, {"configurable":{"thread_id":choice}}, load_fixture())
                self.assertEqual(replay["replacement"], record)
                self.assertIn("No real order or shipment", result["result"])
            else:
                self.assertIsNone(result["replacement"])
                self.assertIn("No replacement", result["result"])
            with self.assertRaisesRegex(ValueError,"not awaiting"):
                app.run(Namespace(action="resume",conversation_id=choice,reply=None,decision="approve"), load_fixture())

    def test_fresh_process_clarification_uses_saved_facts(self):
        result, requests = self.start("status", responses=[call("lookup_order",order_id=None),
            decision("clarify","Do you need delivery status or help with a damaged item?","ORD-1001")], message="I need help with my order.")
        self.assertTrue(result["paused"])
        after = self.resume_process("test", "--reply", "Just delivery status, please.", [decision()])
        self.assertFalse(after["paused"])
        self.assertEqual(after["facts"], result["facts"])

    def test_replacement_action_requires_exact_approved_details(self):
        self.start()
        state = self.snapshot("test").values
        config = {"configurable":{"thread_id":"test"}}
        with self.assertRaisesRegex(ValueError,"explicit approval"):
            app.create_replacement(state,config,load_fixture())
        state.update(approved={**state["decision"]["proposal"],"option_id":"standard-black"})
        with self.assertRaisesRegex(ValueError,"exact details"):
            app.create_replacement(state,config,load_fixture())

    def test_ineligible_out_of_stock_and_unavailable_deadline(self):
        for case in ("ineligible","out-of-stock","late"):
            data = load_fixture()
            if case == "ineligible":
                data["orders"]["ORD-2002"].update(replacement_eligible=False, eligibility_reason="Replacement window expired.")
            for option in data["replacement_options"]["HP-BLACK"]:
                if case == "out-of-stock": option["stock"] = 0
                if case == "late": option["delivery_date"] = "2026-06-15"
            message = {"ineligible":"Your replacement window expired.","out-of-stock":"No replacement stock is available.",
                       "late":"No delivery before Friday is available; the earliest option is 2026-06-15."}[case]
            result,_ = self.start(identity=case,data=data,responses=script("replacement")[:2]+[decision(message=message,order_id="ORD-2002")])
            self.assertFalse(result["paused"])
            self.assertIsNone(result["replacement"])
            pending,_ = self.start(identity=case+"-invalid",data=data,responses=script("replacement"))
            self.assertTrue(pending["paused"])
            with self.assertRaisesRegex(ValueError,"available replacement option"):
                app.run(Namespace(action="resume",conversation_id=case+"-invalid",reply=None,decision="approve"),data)
            self.assertNotIn("replacement",self.snapshot(case+"-invalid").values)

    def test_unsupported_request_and_customer_scope(self):
        result,requests = self.start("status",responses=[decision(message="Refunds and cancellations are outside this demo's scope.",order_id=None)],message="Refund and cancel my order.")
        self.assertFalse(result["paused"])
        self.assertEqual(len(requests),1)
        self.assertEqual(result["facts"],[])
        self.assertIsNone(result["replacement"])
        result,_ = self.start("status",identity="other-order",responses=[call("lookup_order",order_id="ORD-2002"),
            decision("clarify","That order was not found for your account. Which order do you mean?",None)])
        self.assertEqual(result["facts"][0]["result"],{"orders":[]})
        result,_ = self.start("status",identity="spoofed-argument",responses=[call("lookup_order",order_id=None,customer_id="customer-riley"),decision()])
        self.assertEqual(result["facts"][0]["result"]["orders"][0]["order_id"],"ORD-1001")

    def test_invalid_model_output_tools_and_loop_bound_fail_fast(self):
        for i,bad in enumerate([{**decision(),"extra":True},decision("propose",proposal=None)]):
            with self.assertRaises(ValueError): self.start("status",identity=f"schema-{i}",responses=[bad])
        with self.assertRaisesRegex(ValueError,"read-tool"):
            self.start(identity="mutation",responses=[call("create_replacement",order_id="ORD-2002")])
        for i,args in enumerate([{}, {"order_id":12}]):
            with self.assertRaises(ToolInvocationError):
                self.start(identity=f"args-{i}",responses=[call("lookup_order",**args)])
        data = load_fixture()
        del data["orders"]
        with self.assertRaises(KeyError): self.start(identity="tool-error",data=data)
        with self.assertRaises(GraphRecursionError):
            self.start(identity="loop",responses=[call("lookup_order",order_id=None)]*20)

    def test_conversation_lookup_and_sqlite_schema_guard(self):
        args = Namespace(action="resume",conversation_id="unknown",reply=None,decision="approve")
        with self.assertRaises(sqlite3.OperationalError): app.run(args, load_fixture())
        self.assertFalse(self.database.exists())
        self.start("status")
        before = self.database.read_bytes()
        with self.assertRaisesRegex(ValueError,"already exists"): self.start()
        with self.assertRaisesRegex(ValueError,"not awaiting"): app.run(args, load_fixture())
        args.conversation_id = "test"
        with self.assertRaisesRegex(ValueError,"not awaiting"): app.run(args, load_fixture())
        self.assertEqual(self.database.read_bytes(),before)
        wrong = self.database.parent / "wrong.sqlite3"
        with closing(sqlite3.connect(wrong)) as db, db: db.execute("CREATE TABLE writes (unexpected TEXT)")
        before = wrong.read_bytes()
        with patch.object(app,"DATABASE",wrong),self.assertRaisesRegex(ValueError,"schema"):
            app.run(args, load_fixture())
        self.assertEqual(wrong.read_bytes(),before)

    def test_graders_reject_wrong_facts_route_and_proposal(self):
        result,_ = self.start()
        ref = reference_outputs("replacement")
        self.assertEqual(proposal_quality(result,ref)["score"],1)
        wrong = copy.deepcopy(result)
        wrong["decision"]["proposal"]["delivery_date"] = "2026-06-15"
        self.assertEqual(proposal_quality(wrong,ref)["score"],0)
        wrong = {**result,"paused":False}
        self.assertEqual(workflow(wrong,ref)["score"],0)
        wrong = {**result,"facts":[]}
        self.assertEqual(grounded_facts(fixture_inputs("replacement"),wrong,ref)["score"],0)
        late = {**ref["proposal"],"option_id":"standard-black","shipping":"standard","delivery_date":"2026-06-15"}
        responses = script("replacement")[:2]+[decision("propose","Standard delivery arrives Monday. Confirm?","ORD-2002",late)]
        result,_ = self.start(identity="late-choice",responses=responses)
        self.assertTrue(result["paused"])
        self.assertEqual(proposal_quality(result,ref)["score"],0)
        result,_ = self.start("status",identity="wrong-answer",responses=[call("lookup_order",order_id=None),decision(order_id="invented")])
        self.assertEqual(grounded_facts(fixture_inputs("status"),result,reference_outputs("status"))["score"],0)

    def test_wrong_confirmation_cannot_execute_action(self):
        self.start()
        with self.assertRaisesRegex(ValueError,"exactly approve or reject"):
            app.run(Namespace(action="resume",conversation_id="test",reply="change it to something else",decision=None), load_fixture())
        self.assertNotIn("replacement",self.snapshot("test").values)

    def test_dataset_ownership_and_fixture_drift_fail_without_overwrites(self):
        client = MagicMock()
        dataset = SimpleNamespace(id="owned",metadata={**evaluate.OWNERSHIP,"runtime":"LangSmith-added"})
        client.list_datasets.return_value = [dataset]
        examples = [SimpleNamespace(inputs=fixture_inputs(s),outputs=reference_outputs(s)) for s in ("status","replacement")]
        client.list_examples.return_value = examples
        self.assertEqual(evaluate.prepare_dataset(client,SimpleNamespace(tag_value_id="tag")),(dataset,examples))
        examples[0].outputs["kind"]="propose"
        with self.assertRaisesRegex(ValueError,"conflicts"):
            evaluate.prepare_dataset(client,SimpleNamespace(tag_value_id="tag"))
        dataset.metadata={"application":"someone-else"}
        with self.assertRaisesRegex(ValueError,"owned"):
            evaluate.prepare_dataset(client,SimpleNamespace(tag_value_id="tag"))
        client.create_dataset.assert_not_called()
        client.create_examples.assert_not_called()
        inputs=fixture_inputs("status")
        inputs["customer_id"]="customer-riley"
        with patch.object(app,"run") as run,self.assertRaisesRegex(ValueError,"inputs differ"):
            evaluate.target(inputs)
        run.assert_not_called()

    def test_cli_generates_start_id_and_requires_resume_id(self):
        actions = [["start","--scenario","status"],["resume","--decision","reject"]]
        with patch.object(app,"load_dotenv") as configuration, \
             patch.object(app,"tracing_session",return_value=nullcontext()) as tracing_session, \
             patch.object(app,"run",return_value={"paused":False,"result":"done"}) as run, redirect_stdout(io.StringIO()):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as failure:
                app.main(actions[0]+["--conversation-id","custom-id"])
            self.assertEqual(failure.exception.code,2)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as failure:
                app.main(actions[1])
            self.assertEqual(failure.exception.code,2)
            configuration.assert_not_called()
            tracing_session.assert_not_called()
            run.assert_not_called()
            app.main(actions[0])
            self.assertEqual(UUID(run.call_args.args[0].conversation_id).version,4)
            app.main(actions[1]+["--conversation-id"," custom-id "])
            self.assertEqual(run.call_args.args[0].conversation_id," custom-id ")
        self.assertFalse(self.database.exists())

    def test_cli_traces_start_and_resume_with_the_same_identity(self):
        model, requests = mock_model(script("replacement"))
        self.addCleanup(model.root_client.close)
        output = io.StringIO()
        environment = {"LANGSMITH_TRACING":"true", "LANGSMITH_API_KEY":"synthetic-test-key",
                       "LANGSMITH_ENDPOINT":"http://127.0.0.1:1", "LANGSMITH_AGENT_ID":"langgraph-order-support-demo",
                       "LANGSMITH_AGENT_ENVIRONMENT":"local"}
        with closing(Client(api_url=environment["LANGSMITH_ENDPOINT"], api_key="synthetic-test-key", auto_batch_tracing=False)) as client, \
             patch.object(Client,"create_run",autospec=True) as creates, patch.object(Client,"update_run",autospec=True), \
             patch.dict(os.environ,environment,clear=True), patch.object(app,"load_dotenv"), \
             patch.object(tracing,"Client",return_value=client), patch.object(app,"chat_model",return_value=model), redirect_stdout(output):
            pending = app.main(["start","--scenario","replacement"])
            identity = pending["conversation_id"]
            self.assertIn(f"Conversation ID: {identity}",output.getvalue())
            approved = app.main(["resume","--conversation-id",identity,"--decision","approve"])
        self.assertTrue(pending["paused"])
        self.assertEqual(approved["replacement"]["status"],"simulated_created")
        self.assertEqual(len(requests),3)
        spans = [call.kwargs for call in creates.call_args_list]
        roots = [s for s in spans if s.get("parent_run_id") is None]
        self.assertEqual([s["name"] for s in roots],["Order support start","Order support resume"])
        self.assertTrue(all(s["extra"]["metadata"]["thread_id"]==identity for s in spans))
        self.assertTrue(all(s["address"]["id"]=="langgraph-order-support-demo" for s in spans))
        self.assertIn("create_replacement",[s["name"] for s in spans])

    def test_evaluation_inherits_native_parent_for_both_examples(self):
        for scenario in ("status","replacement"):
            model, requests = mock_model(script(scenario))
            self.addCleanup(model.root_client.close)
            with closing(Client(api_url="http://127.0.0.1:1",api_key="synthetic-test-key",auto_batch_tracing=False)) as client, \
                 patch.object(Client,"create_run",autospec=True) as creates, patch.object(Client,"update_run",autospec=True), \
                 tracing_context(enabled=True,client=client,project_name="offline-experiment",address=None), \
                 trace("evaluation-target",client=client,project_name="offline-experiment",reference_example_id=uuid4()) as parent, \
                 patch.object(app,"chat_model",return_value=model),redirect_stdout(io.StringIO()):
                result = evaluate.target(fixture_inputs(scenario))
                wait_for_all_tracers()
            spans = [call.kwargs for call in creates.call_args_list]
            graph = next(s for s in spans if s["name"]=="Order support start")
            self.assertEqual(graph["parent_run_id"],parent.id)
            self.assertTrue(all(s["trace_id"]==parent.trace_id and s["session_name"]==parent.session_name for s in spans))
            self.assertEqual(sum(s["run_type"]=="llm" for s in spans),len(requests))
            self.assertEqual([s["name"] for s in spans if s["run_type"]=="tool"],reference_outputs(scenario)["tools"])
            self.assertEqual(workflow(result,reference_outputs(scenario))["score"],1)
            self.assertEqual(grounded_facts(fixture_inputs(scenario),result,reference_outputs(scenario))["score"],1)


if __name__ == "__main__":
    unittest.main()
