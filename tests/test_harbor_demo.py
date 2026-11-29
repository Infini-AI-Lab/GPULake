"""harbor_demo's coordinator config: each task's agents get the GPU-hour budget the task declares."""
import importlib.util
import json
import os

from gpulake.config import deep_merge, load_config
from gpulake.policy import Policy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("harbor_demo", os.path.join(ROOT, "experiments", "timeshare",
                                                                          "harbor_demo.py"))
hd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hd)

TASKS = ["hy4-flash-fp8-moe", "imagegen-zimage-turbo", "serverbench-gemma4-e4b-it"]


def limits(cfg_path, agent):
    pol = Policy(deep_merge(load_config(None), json.load(open(cfg_path)))["policy"])
    return pol.agent_limits("demo", agent)


def test_tasks_declare_their_budgets_and_flags_override():
    assert hd.task_gpu_budgets(TASKS) == {"hy4-flash-fp8-moe": 4.0, "imagegen-zimage-turbo": 8.0}
    assert hd.task_gpu_budgets(TASKS, explicit=2) == dict.fromkeys(TASKS, 2.0)     # --agent-gpu-hours: every task
    assert hd.task_gpu_budgets(TASKS, explicit=2, overrides="imagegen-zimage-turbo=6")["imagegen-zimage-turbo"] == 6
    # a 1.5 h run of the 8 h tasks gets the same share of their budgets; explicit budgets are not scaled
    assert hd.task_gpu_budgets(TASKS, run_s=5400) == {"hy4-flash-fp8-moe": 0.75, "imagegen-zimage-turbo": 1.5}
    assert hd.task_gpu_budgets(TASKS, explicit=2, run_s=5400) == dict.fromkeys(TASKS, 2.0)


def test_per_task_budgets_reach_the_policy_and_graders_stay_outside(tmp_path):
    path, _ = hd.coord_config(str(tmp_path), [2, 8], 100, task_gpu_hours=hd.task_gpu_budgets(TASKS))
    budget = lambda a: [b.gpu_hours for b in limits(path, a).budgets]  # noqa: E731
    assert budget("imagegen-zimage-turbo__Z9z7b4X__env") == [8.0]
    assert budget("hy4-flash-fp8-moe__fJJuF7U__env") == [4.0]
    assert budget("serverbench-gemma4-e4b-it__abc__env") == [100.0]                 # no declared budget: default
    assert budget("imagegen-zimage-turbo__Z9z7b4X__env.verify") == [100.0]          # the grader's own
    assert list(json.load(open(path))["policy"]["agents"])[-1] == "*/*.verify"
    path, _ = hd.coord_config(str(tmp_path), [2], 100, agent_backends=["vast"], task_gpu_hours={"imagegen-zimage-turbo": 8})
    lim = limits(path, "imagegen-zimage-turbo__Q__env")
    assert [b.gpu_hours for b in lim.budgets] == [8.0] and lim.backends == ["vast"]


def test_task_priority_reaches_agents_and_graders_without_touching_budgets(tmp_path):
    path, _ = hd.coord_config(str(tmp_path), [5], 100, task_gpu_hours={"imagegen-zimage-turbo": 2, "hy4-flash-fp8-moe": 1},
                              task_priority={"hy4-flash-fp8-moe": 1, "hy4-flash-dsa-indexer": 1})
    pol = Policy(deep_merge(load_config(None), json.load(open(path)))["policy"])
    assert pol.priority("demo", "hy4-flash-fp8-moe__a1__env") == 1
    assert pol.priority("demo", "hy4-flash-dsa-indexer__b2__env") == 1          # a priority without a budget entry
    assert pol.priority("demo", "hy4-flash-fp8-moe__a1__env.verify") == 1      # its grader too
    assert pol.priority("demo", "imagegen-zimage-turbo__c3__env") == 0
    budget = lambda a: [b.gpu_hours for b in limits(path, a).budgets]  # noqa: E731
    assert budget("hy4-flash-fp8-moe__a1__env") == [1.0]
    assert budget("hy4-flash-dsa-indexer__b2__env") == [100.0]                  # the default budget
    assert budget("hy4-flash-fp8-moe__a1__env.verify") == [100.0]              # graders stay outside every budget
    assert list(json.load(open(path))["policy"]["agents"])[-1] == "*/*.verify"
