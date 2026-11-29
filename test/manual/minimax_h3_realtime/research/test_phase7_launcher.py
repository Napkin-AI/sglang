# SPDX-License-Identifier: Apache-2.0
"""Host-only launcher isolation regressions; never invoke a real container."""

import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

REPO = Path(__file__).resolve().parents[4]
LAUNCHER = REPO / "test/manual/minimax_h3_realtime/research/run_a3_windowing.sh"
EXTRA = {
    "ASCEND_RT_VISIBLE_DEVICES",
    "SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS",
    "SGLANG_DIFFUSION_SYNC_STAGE_PROFILING",
    "SGLANG_DIFFUSION_TORCH_PROFILER_DIR",
    "SGLANG_DIFFUSION_DISABLE_STAGE_NAN_CHECK",
    "SGLANG_PROFILE_RECORD_SHAPES",
}
PREFIXES = ("H3_", "SGLANG_H3_", "SGLANG_CACHE_DIT_", "SGLANG_LORA")


def run_with_stale_container(tmp_path, overrides):
    fake = tmp_path / "docker"
    fake.write_text(
        f"#!{sys.executable}\n"
        + textwrap.dedent(r"""
        import json
        import os
        import subprocess
        import sys
        args = sys.argv[1:]
        assert args[:1] == ['exec'] and args[2:4] == ['bash', '-c']
        assert args[5] == 'phase7-env'
        rest = args[6:]
        index = next(i for i, value in enumerate(rest) if '=' not in value)
        env = dict(os.environ)
        env.update(H3_QUANT_CASE='Q2', SGLANG_H3_WINDOW_COUNT='3',
            SGLANG_H3_NPU_FRAME_TRANSFER='1', SGLANG_H3_UNKNOWN='stale',
            SGLANG_CACHE_DIT_ENABLED='true', SGLANG_LORA_PATH='stale',
            SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS='9',
            SGLANG_DIFFUSION_SYNC_STAGE_PROFILING='1',
            SGLANG_DIFFUSION_TORCH_PROFILER_DIR='/stale/profiles',
            SGLANG_DIFFUSION_DISABLE_STAGE_NAN_CHECK='0',
            SGLANG_PROFILE_RECORD_SHAPES='1', ASCEND_RT_VISIBLE_DEVICES='99')
        env['PHASE7_TARGET'] = json.dumps(rest[index:])
        capture = "import json, os\nextra = {'ASCEND_RT_VISIBLE_DEVICES', 'SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS', 'SGLANG_DIFFUSION_SYNC_STAGE_PROFILING', 'SGLANG_DIFFUSION_TORCH_PROFILER_DIR', 'SGLANG_DIFFUSION_DISABLE_STAGE_NAN_CHECK', 'SGLANG_PROFILE_RECORD_SHAPES'}\ndata = {key: value for key, value in os.environ.items() if key.startswith(('H3_', 'SGLANG_H3_', 'SGLANG_CACHE_DIT_', 'SGLANG_LORA')) or key in extra}\ndata['target'] = json.loads(os.environ['PHASE7_TARGET'])\nwith open(os.environ['PHASE7_OUTPUT'], 'w') as handle:\n    json.dump(data, handle)\n"
        command = ['bash', '-c', args[4], args[5], *rest[:index], sys.executable, '-c', capture]
        raise SystemExit(subprocess.run(command, env=env).returncode)
    """)
    )
    fake.chmod(0o755)
    output = tmp_path / "result.json"
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(PREFIXES) and key not in EXTRA
    }
    env.update(PATH=f"{tmp_path}:{env['PATH']}", PHASE7_OUTPUT=str(output), **overrides)
    subprocess.run(
        ["bash", str(LAUNCHER), "W2"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(output.read_text())


def test_omitted_controls_do_not_inherit_container_defaults(tmp_path):
    result = run_with_stale_container(tmp_path, {})
    assert {key: value for key, value in result.items() if key != "target"} == {
        "SGLANG_H3_NPU_SWIGLU_QUANT": "0"
    }
    assert result["target"][0] == "bash" and result["target"][2] == "--inside"


def test_explicit_controls_survive_isolation_without_shell_evaluation(tmp_path):
    sentinel = tmp_path / "must-not-exist"
    explicit = dict(
        H3_PROMPT=f'$(touch {sentinel}) with "quotes"',
        H3_SEAM_POLICY="shifted",
        SGLANG_H3_WINDOW_COUNT="2",
        SGLANG_H3_NPU_FRAME_TRANSFER="1",
        SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS="2",
        SGLANG_DIFFUSION_DISABLE_STAGE_NAN_CHECK="0",
        ASCEND_RT_VISIBLE_DEVICES="0,1,2,3",
    )
    result = run_with_stale_container(tmp_path, explicit)
    for key, value in explicit.items():
        assert result[key] == value
    assert "H3_QUANT_CASE" not in result and "SGLANG_H3_UNKNOWN" not in result
    assert not sentinel.exists()


@pytest.mark.parametrize("inside", [False, True])
def test_artifact_guard_keeps_outputs_outside_source(tmp_path, inside):
    source = LAUNCHER.read_text()
    start = source.index('output="${2:-')
    end = source.index("port=${H3_PORT:", start)
    prefix = REPO / "must-not-create" if inside else tmp_path / "outside"
    result = subprocess.run(
        [
            "bash",
            "-eu",
            "-c",
            'case_id="B0"\n' + source[start:end],
            "--",
            "B0",
            str(prefix),
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    assert result.returncode == (2 if inside else 0)
    assert not prefix.exists()


def test_enabled_nan_validation_is_excluded_from_timing():
    import ast
    from types import SimpleNamespace

    lines = LAUNCHER.read_text().splitlines()
    expressions = []
    for i, line in enumerate(lines):
        if "<<'PY" not in line:
            continue
        end = line.split("<<'", 1)[1].split("'", 1)[0]
        j = lines.index(end, i + 1)
        tree = ast.parse("\n".join(lines[i + 1 : j]))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "comparison"
                for target in node.targets
            ):
                expressions.extend(
                    keyword.value
                    for keyword in node.value.keywords
                    if keyword.arg == "diagnostic"
                )
    assert len(expressions) == 1
    code = compile(ast.Expression(expressions[0]), "<comparison diagnostic>", "eval")
    for value, expected in [("1", False), ("0", True)]:
        env = {"SGLANG_DIFFUSION_DISABLE_STAGE_NAN_CHECK": value}
        assert (
            eval(code, {"os": SimpleNamespace(environ=env, getenv=env.get)}) is expected
        )
