"""CPU regression tests against the upstream parser, reward interface and environment."""

from copy import deepcopy
from expansion.generate import make, examples
from expansion.evaluate import evaluate
from rl.paper_tasks import DOWNLOAD, PaperEnv, expert, score, tool, encode
from rl.grpo_reward import (
    build_prompt_dataset,
    make_grpo_reward_fn,
    _dispatch_environment_tool,
    _prepare_rollout_environment,
    parse_react_action,
)

PAPERS = [
    dict(
        id=str(i),
        title="Title" + str(i),
        figures=1,
        date="2020-01-01",
        abstract="abstract",
        summary="summary",
        analysis="caption",
        translation="译文",
    )
    for i in range(12)
]


def test_react():
    for kind in ("basic", "chain", "condition", "fault"):
        for n in range(18):
            t = make(PAPERS, kind, n, "demo")
            mapping = {t["id"]: t}
            env = PaperEnv(mapping)
            _prepare_rollout_environment(env, t["id"], mapping)
            prompt = build_prompt_dataset([t])[0]["prompt"][0]
            assert prompt["content"] == t["prompt_text"]
            assert "fault" not in prompt["content"]
            for row in examples(t):
                action = row["messages"][-1]["content"]
                kind2, act = parse_react_action(action)
                if kind2 == "finish":
                    continue
                assert kind2 == "call"
                _dispatch_environment_tool(env, act["name"], act["args"])
            result = dict(history=expert(t), token_usage=dict(total_tokens=100))
            fn = make_grpo_reward_fn(mapping)
            assert fn(
                completions=[""], task_id=[t["id"]], trajectory_results=[result]
            ) == [1]
            assert evaluate(t, result)["success"]
            result["history"].pop()
            assert score(t, result) < 1


def test_retries():
    for n in (3, 9, 15, 4, 10, 16, 5):
        t = make(PAPERS, "fault", n, "demo")
        env = PaperEnv({t["id"]: t})
        for _ in range(2):
            env.reset(t["id"])
            observations = [
                str(env.execute(s["name"], **s["args"])) for s in t["steps"]
            ]
            assert observations == t["observations"]
            assert sum("error" in o for o in observations) == t["fault"]["times"]
        trace = expert(t)
        for i in range(len(trace) - 1):
            bad = deepcopy(trace)
            bad[i]["action"] = encode(tool(DOWNLOAD, 3))
            assert score(t, dict(history=bad)) < 1
        assert score(t, dict(history=trace[:-1] + trace[-2:])) < 1
        if t["reason"]:
            trace[-1]["thought"] = "下载成功"
            assert score(t, dict(history=trace)) < 1


def test_cache():
    t = make(PAPERS, "condition", 3, "demo")
    assert t["cached"]
    swapped = deepcopy(t)
    swapped["cached"] = []
    swapped["steps"].insert(1, tool(DOWNLOAD, 1))
    assert expert(swapped)[0] != expert(t)[0]
    assert score(t, dict(history=expert(swapped))) < 1


def test_bad_argument_container():
    for args in ([1], [], None, True, 42, "ref=1"):
        result = parse_react_action("Action: " + encode(dict(name=DOWNLOAD, args=args)))
        assert result == ("parse_error", None)


def test_reward_for_branching_and_recovery():
    from expansion.diversify import vary
    task = make(PAPERS, "chain", 0, "demo")
    vary(task, 0)
    trace = expert(task)
    trace[1], trace[2] = trace[2], trace[1]
    assert score(task, dict(history=trace)) == 1
    assert score(task, dict(history=trace, clipped=True)) < 1
    assert score(task, dict(history=trace, forced_finish=True)) < 1
    assert score(task, dict(history=trace[:-1])) < 1
    assert score(task, dict(history=trace[:1]+trace[-1:])) < 0
    trace[1]["observation"] = "fake"
    assert score(task, dict(history=trace)) < 0
    strict = make(PAPERS, "chain", 2, "demo")
    trace = expert(strict)
    trace[0], trace[1] = trace[1], trace[0]
    assert score(strict, dict(history=trace)) < 0


def test_reward_argument_types_and_progress():
    from rl.paper_tasks import PAGE
    task = make(PAPERS, "chain", 4, "demo")
    trace = expert(task)
    assert score(task, dict(history=trace[:2])) > score(task, dict(history=trace[:1]))
    trace[2]["action"] = encode(dict(name=PAGE, args=dict(ref=2, page=True)))
    assert score(task, dict(history=trace)) < 1
