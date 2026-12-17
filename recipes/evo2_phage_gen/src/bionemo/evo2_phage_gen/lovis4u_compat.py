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

"""Keep LoVis4u importable on Biopython releases without ``Bio.Align.AlignInfo``."""

import importlib
import runpy
import shutil
import sys
import types


ALIGN_INFO_MODULE = "Bio.Align.AlignInfo"


def ensure_lovis4u_importable() -> None:
    """Register an empty ``Bio.Align.AlignInfo`` when Biopython no longer ships it.

    LoVis4u 0.2.x imports this module at load time but never uses it, and Biopython 1.89 removed it.
    """
    if sys.modules.get(ALIGN_INFO_MODULE) is not None:
        return
    try:
        importlib.import_module(ALIGN_INFO_MODULE)
    except ModuleNotFoundError as error:
        if error.name != ALIGN_INFO_MODULE:
            raise
        import Bio.Align

        stub = types.ModuleType(ALIGN_INFO_MODULE)
        sys.modules[ALIGN_INFO_MODULE] = stub
        Bio.Align.AlignInfo = stub


def main() -> None:
    """Run the installed ``lovis4u`` command-line script with the compatibility shim applied."""
    script = shutil.which("lovis4u")
    if script is None:
        raise SystemExit("lovis4u executable not found on PATH")
    ensure_lovis4u_importable()
    sys.argv[0] = script
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
