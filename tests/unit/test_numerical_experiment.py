import hashlib
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from rsi.anchor.data_vault import ReadOnlyDataVault
from rsi.anchor.numerical_python import Program
from rsi.m3.computational import ComputationalExperiment
from rsi.m4.computational import execute_computational_experiment
from rsi.types import CallerContext, ModuleRole


def data_program():
    return {
        "scientific_question":"比较不同服务能力下的队列长度。",
        "assumptions":["单队列，先到先服务，无等待上限。"],
        "hypothesis_links":{"H0":"服务能力不变作对照。"},
        "conditions":[{"name":"基线","parameters":{"capacity":2}},{"name":"扩容","parameters":{"capacity":4}}],
        "baseline_condition":"基线", "cells":1, "steps":4,
        "initial_state":{"queue":"0"}, "update_state":{"queue":"max(0,queue+arrivals-capacity)"},
        "data_columns":{"arrivals":"vehicle_arrivals"},
        "metric":{"name":"平均排队车辆数","units":"辆","expression":"queue","aggregation":"mean"},
    }


def test_source_driven_queue_executes_verified_measurements(tmp_path):
    project = tmp_path / "研究档案"
    vault = ReadOnlyDataVault(project/"vault")
    source = tmp_path/"counts.csv"
    source.write_text("vehicle_arrivals\n4\n3\n1\n2\n", encoding="utf-8")
    mounted = vault.mount_file(CallerContext(role=ModuleRole.M0), source)
    design = SimpleNamespace(execution_spec={"computational_experiment":data_program()}, title="服务能力对照")
    proto = SimpleNamespace(protocol_id="proto_queue", selected_design=design, protocol_hash="test",
                            parent_objective_id="obj_queue", hypothesis_set_id="hset_queue", preregistration_hash="test")
    result = execute_computational_experiment(project, CallerContext(role=ModuleRole.M4), proto,
                                              {"H0":"signed model"}, vault,
                                              SimpleNamespace(seeds=[42,43], dataset_id=mounted.dataset_id))
    assert [row["mean"] for row in result["metrics"]["measurements"]] == [2.25, 0]
    assert result["dataset_sha256"] == mounted.sha256
    folder = project / result["metrics"]["experiment_directory"]
    assert json.loads((folder/"inputs.json").read_text("utf-8"))["data_series"]["arrivals"] == [4,3,1,2]
    assert "sha256:"+hashlib.sha256((folder/"manifest.json").read_bytes()).hexdigest() == result["metrics"]["artifact_files"]["manifest.json"]


@pytest.mark.parametrize("expression", ["print(queue)", "queue.real", "10**100", "name_not_in_protocol"])
def test_non_numerical_or_unbounded_program_refused(expression):
    program = data_program()
    program["metric"]["expression"] = expression
    with pytest.raises(ValueError):
        ComputationalExperiment.model_validate(program)


def test_multi_file_python_queue_uses_csv_and_preserves_source_for_replay(tmp_path):
    project = tmp_path/"numerics"
    vault = ReadOnlyDataVault(project/"vault")
    source = tmp_path/"observed.csv"
    source.write_text("vehicle_arrivals\n4\n3\n1\n2\n")
    mounted = vault.mount_file(CallerContext(role=ModuleRole.M0), source)
    spec = data_program()
    for key in ["cells","steps","initial_state","update_state","metric"]:
        spec.pop(key)
    spec.update(metric_name="平均排队长度",metric_units="辆",metric_definition="各时间步等待数的均值。",
                data_rows=4,files={
        "experiment.py": "from queue_model import waiting\n\ndef run(parameters, data, seed):\n    values = waiting(data['arrivals'], parameters['capacity'])\n    return sum(values) / len(values)\n",
        "queue_model.py": "def waiting(arrivals, capacity):\n    result = []\n    waiting_now = 0\n    for count in arrivals:\n        waiting_now = max(0, waiting_now + count - capacity)\n        result.append(waiting_now)\n    return result\n",
    })
    design = SimpleNamespace(execution_spec={"python_experiment":spec}, title="服务能力")
    proto = SimpleNamespace(protocol_id="proto_queue", selected_design=design, protocol_hash="test",
                            parent_objective_id="obj_queue", hypothesis_set_id="hset_queue", preregistration_hash="test")
    ctx = CallerContext(role=ModuleRole.M4)
    req = SimpleNamespace(seeds=[4,5,6],dataset_id=mounted.dataset_id)
    def execute():
        return execute_computational_experiment(project,ctx,proto,{"H0":"signed model"},vault,req)
    out = execute()
    assert out["status"] == "EXECUTED", out["infeasible_reason"]
    assert [m["mean"] for m in out["metrics"]["measurements"]] == [2.25,0]
    folder = project/out["metrics"]["experiment_directory"]
    assert (folder/"queue_model.py").read_text("utf-8") == spec["files"]["queue_model.py"]
    before = (folder/"results.json").read_bytes()
    subprocess.run([sys.executable,"-I","-S","replay.py"],cwd=folder,check=True)
    assert (folder/"results.json").read_bytes() == before
    spec["files"]["queue_model.py"] = "def waiting(arrivals, capacity):\n    return 1/0\n"
    bad = execute()
    assert bad["status"] == "PROTOCOL_INFEASIBLE" and "queue_model.py:2" in bad["infeasible_reason"]
    failed_folder = project/bad["metrics"]["experiment_directory"]
    assert json.loads((failed_folder/"manifest.json").read_text("utf-8"))["status"] == "failed"
    assert (failed_folder/"queue_model.py").is_file()


def test_multifile_interpreter_rejects_external_imports_bounded_work_and_module_shadowing():
    prefix = "def run(parameters, data, seed):\n"
    with pytest.raises(ValueError,match="module os is unavailable"):
        Program({"experiment.py":"import os\n"+prefix+"    return 0"})
    with pytest.raises(ValueError,match="module filenames"):
        Program({"experiment.py":prefix+"    return 0","json.py":""})
    with pytest.raises(ValueError,match="budget"):
        Program({"experiment.py":prefix+"    while True:\n        pass\n    return 1"}).run({}, {}, 42)
