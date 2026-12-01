from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from flash_forge import guard
from flash_forge.guard import (
    _build_compiled_command,
    _extract_valid_reproducer,
    _run_compiled_reproducer_in_sandbox,
    _run_reproducer_in_sandbox,
    detect_runner,
)
from flash_forge.tools import AgentToolbelt, is_real_test_command


@pytest.mark.parametrize(
    ("path", "runner"),
    [
        ("main.c", "c"), ("header.h", "c"),
        ("main.cpp", "cpp"), ("main.cc", "cpp"), ("main.cxx", "cpp"), ("header.hpp", "cpp"),
        ("main.f90", "fortran"), ("main.f95", "fortran"), ("main.f03", "fortran"),
        ("main.f08", "fortran"), ("main.f", "fortran"), ("main.F90", "fortran"),
    ],
)
def test_detects_compiled_runner_extensions(path: str, runner: str):
    assert detect_runner([path]) == runner


@pytest.mark.parametrize(
    ("runner", "tag", "source"),
    [
        ("c", "c", "int main(void) { return 0; }"),
        ("cpp", "cpp", "int main() { return 0; }"),
        ("fortran", "fortran", "program p\nend program"),
    ],
)
def test_extracts_compiled_reproducer_blocks(runner: str, tag: str, source: str):
    assert _extract_valid_reproducer(f"```{tag}\n{source}\n```", runner=runner) == source


@pytest.mark.parametrize(
    ("runner", "source", "compiler", "omp_flag", "mpi_runner"),
    [
        ("c", "#include <omp.h>\nint main(void) { return 0; }", "gcc", "-fopenmp", None),
        ("cpp", "#pragma omp parallel\nint main() { return 0; }", "g++", "-fopenmp", None),
        ("fortran", "program p\n!$omp parallel\nend program", "gfortran", "-fopenmp", None),
        ("c", "#include <mpi.h>\nint main(void) { return 0; }", "mpicc", None, "mpirun"),
        ("cpp", "#include <mpi.h>\nint main() { return 0; }", "mpicxx", None, "mpirun"),
        ("fortran", "use mpi_f08\nprogram p\nend program", "mpif90", None, "mpirun"),
    ],
)
def test_compiled_command_detects_openmp_and_mpi(monkeypatch, runner, source, compiler, omp_flag, mpi_runner):
    monkeypatch.setattr(guard.shutil, "which", lambda name: f"/usr/bin/{name}" if name in {compiler, "mpirun"} else None)
    command = _build_compiled_command(runner, source, "{TMPDIR}/reproducer", "{TMPDIR}/program")
    assert command.compile_argv[0] == f"/usr/bin/{compiler}"
    assert "-O2" in command.compile_argv and "-Wall" in command.compile_argv and "-Wextra" in command.compile_argv
    assert (omp_flag in command.compile_argv) if omp_flag else ("-fopenmp" not in command.compile_argv)
    if runner == "cpp" and mpi_runner:
        assert "-DOMPI_SKIP_MPICXX" in command.compile_argv
    assert (command.run_argv[0] == f"/usr/bin/{mpi_runner}") if mpi_runner else command.run_argv[-1] == "{TMPDIR}/program"
    assert command.extra_env.get("OMP_NUM_THREADS") == ("2" if omp_flag else None)


@pytest.mark.parametrize("runner", ["c", "cpp", "fortran"])
def test_missing_compiler_is_explicit(monkeypatch, runner):
    monkeypatch.setattr(guard.shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="compiler.*required"):
        _build_compiled_command(runner, "int main(void) {}", "src", "bin")


def test_real_test_commands_include_hpc_tools():
    assert is_real_test_command("mpirun -np 2 ./tests")
    assert is_real_test_command("mpiexec -n 2 ./tests")
    assert is_real_test_command("gfortran -fsyntax-only test.f90")
    assert is_real_test_command("ifx test.f90")


@pytest.mark.parametrize(
    ("compiler", "source"),
    [("gfortran", "program p\n!$omp parallel\nend program\n"), ("mpif90", "use mpi\nprogram p\nend program\n")],
)
def test_fortran_syntax_hook_uses_compiler_and_openmp(monkeypatch, tmp_path: Path, compiler: str, source: str):
    calls = []
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}" if name == compiler else None)
    monkeypatch.setattr("flash_forge.tools.subprocess.run", lambda argv, **kwargs: calls.append(argv) or type("P", (), {"returncode": 0, "stderr": ""})())
    tb = AgentToolbelt(tmp_path)
    assert tb.write_file("valid.F90", source).ok
    assert calls and calls[0][0] == f"/usr/bin/{compiler}"
    assert "-fsyntax-only" in calls[0]
    assert ("-fopenmp" in calls[0]) == ("!$omp" in source)


@pytest.mark.parametrize(
    ("filename", "source", "compiler", "expected_flag"),
    [
        ("valid.c", "#include <omp.h>\nint main(void) { return 0; }", "clang", "-fopenmp"),
        ("valid.cpp", "#include <mpi.h>\nint main() { return 0; }", "mpicxx", "-DOMPI_SKIP_MPICXX"),
    ],
)
def test_c_and_cpp_syntax_hooks_select_hpc_compilers(monkeypatch, tmp_path: Path, filename, source, compiler, expected_flag):
    calls = []
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}" if name == compiler else None)
    monkeypatch.setattr("flash_forge.tools.subprocess.run", lambda argv, **kwargs: calls.append(argv) or type("P", (), {"returncode": 0, "stderr": ""})())
    assert AgentToolbelt(tmp_path).write_file(filename, source).ok
    assert calls and calls[0][0] == f"/usr/bin/{compiler}"
    assert expected_flag in calls[0]


def _bwrap_network_namespace_works() -> bool:
    if not shutil.which("bwrap"):
        return False
    try:
        return subprocess.run(
            ["bwrap", "--unshare-net", "--ro-bind", "/", "/", "--", "true"],
            capture_output=True, timeout=5,
        ).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


@pytest.mark.skipif(not all(shutil.which(c) for c in ("gfortran", "g++", "mpicxx", "mpirun")), reason="Requires GNU Fortran, C++, and MPI")
@pytest.mark.skipif(not _bwrap_network_namespace_works(), reason="Host does not allow bwrap network namespaces")
def test_compiled_reproducers_run_in_os_sandbox(tmp_path: Path):
    for runner, source in [
        ("fortran", "program p\nimplicit none\n!$omp parallel num_threads(2)\n!$omp end parallel\nend program\n"),
        ("cpp", "#include <omp.h>\nint main() { int n=0;\n#pragma omp parallel reduction(+:n)\n n += 1;\nreturn n == 2 ? 0 : 1; }\n"),
        ("cpp", "#include <mpi.h>\nint main(int argc, char **argv) { MPI_Init(&argc,&argv); int n=0; MPI_Comm_size(MPI_COMM_WORLD,&n); MPI_Finalize(); return n == 2 ? 0 : 1; }\n"),
    ]:
        result = _run_compiled_reproducer_in_sandbox(source, runner, tmp_path, 10)
        assert result.exec_result.ok, result.clean_output


@pytest.mark.skipif(not shutil.which("gfortran"), reason="Requires gfortran")
@pytest.mark.skipif(not _bwrap_network_namespace_works(), reason="Host does not allow bwrap network namespaces")
def test_fortran_case_clash_and_bad_openmp_are_rejected(tmp_path: Path):
    clash = "program p\ninteger :: y, Y\nend program\n"
    bad_omp = "program p\n!$omp parallel\n!$omp end sections\nend program\n"
    for source in (clash, bad_omp):
        result = _run_reproducer_in_sandbox(source, tmp_path, tmp_path, 10, runner="fortran")
        assert not result.exec_result.ok
        assert result.exc_name == "CompileError"
        assert result.last_in_repro


@pytest.mark.skipif(not shutil.which("gfortran"), reason="Requires gfortran")
def test_toolbelt_rejects_broken_and_accepts_valid_fortran(tmp_path: Path):
    tb = AgentToolbelt(tmp_path)
    assert not tb.write_file("broken.f90", "program p\ninteger :: y, Y\nend program\n").ok
    assert tb.write_file("valid.f90", "program p\nimplicit none\nprint *, 'ok'\nend program\n").ok


def test_ifx_flags_and_ompi_env(monkeypatch):
    from flash_forge.guard import _build_compiled_command

    monkeypatch.setattr(shutil, "which", lambda name: "/opt/intel/bin/ifx" if name == "ifx" else None)
    cmd = _build_compiled_command("fortran", "program p\n!$omp parallel\nend program\n", "r.f90", "r")
    assert "-qopenmp" in cmd.compile_argv
    assert "-warn" in cmd.compile_argv and "all" in cmd.compile_argv
    assert "-fopenmp" not in cmd.compile_argv

    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}" if name in {"mpicxx", "mpirun"} else None)
    mpi_cmd = _build_compiled_command("cpp", "#include <mpi.h>\nint main(){return 0;}\n", "r.cpp", "r")
    assert mpi_cmd.extra_env.get("OMPI_MCA_btl") == "self,vader"

