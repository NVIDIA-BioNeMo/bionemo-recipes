# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Apache2
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib
import sys
import types

import Bio.Align
import pytest

from bionemo.evo2_phage_gen import external_assets, lovis4u_compat
from bionemo.evo2_phage_gen.arc_pipeline import PATCHED_LOVIS4U_COMMAND


def test_shim_registers_align_info_when_biopython_lacks_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "Bio.Align.AlignInfo", None)
    monkeypatch.setattr(Bio.Align, "AlignInfo", None, raising=False)

    lovis4u_compat.ensure_lovis4u_importable()

    module = importlib.import_module("Bio.Align.AlignInfo")
    assert isinstance(module, types.ModuleType)
    assert Bio.Align.AlignInfo is module


def test_shim_keeps_real_align_info_module(monkeypatch):
    real = types.ModuleType("Bio.Align.AlignInfo")
    monkeypatch.setitem(sys.modules, "Bio.Align.AlignInfo", real)

    lovis4u_compat.ensure_lovis4u_importable()

    assert sys.modules["Bio.Align.AlignInfo"] is real


def test_main_runs_installed_lovis4u_script_with_shim(tmp_path, monkeypatch):
    script = tmp_path / "lovis4u"
    output = tmp_path / "argv.txt"
    script.write_text(
        f"import sys\nimport Bio.Align.AlignInfo\nopen({str(output)!r}, 'w').write(' '.join(sys.argv))\n"
    )
    monkeypatch.setattr(lovis4u_compat.shutil, "which", lambda name: str(script) if name == "lovis4u" else None)
    monkeypatch.setitem(sys.modules, "Bio.Align.AlignInfo", None)
    monkeypatch.setattr(Bio.Align, "AlignInfo", None, raising=False)
    monkeypatch.setattr(sys, "argv", ["lovis4u_compat", "--linux"])

    lovis4u_compat.main()

    assert output.read_text() == f"{script} --linux"


def test_main_requires_lovis4u_executable(monkeypatch):
    monkeypatch.setattr(lovis4u_compat.shutil, "which", lambda name: None)

    with pytest.raises(SystemExit, match="lovis4u executable not found"):
        lovis4u_compat.main()


def test_lovis4u_commands_run_through_compat_module(tmp_path, monkeypatch):
    mmseqs = tmp_path / "mmseqs"
    mmseqs.touch()
    calls = []
    monkeypatch.setattr(external_assets.subprocess, "run", lambda command, check: calls.append(command))

    external_assets.configure_lovis4u_mmseqs(mmseqs)

    wrapper = [sys.executable, "-m", "bionemo.evo2_phage_gen.lovis4u_compat"]
    assert calls == [[*wrapper, "--linux"], [*wrapper, "-smp", str(mmseqs.resolve())]]
    assert '"-m", "bionemo.evo2_phage_gen.lovis4u_compat"' in PATCHED_LOVIS4U_COMMAND
