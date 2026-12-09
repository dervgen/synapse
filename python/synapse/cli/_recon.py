"""Recon CLI subcommand handlers & parser registration facade (decomposed in PR-M95-03)."""

from __future__ import annotations

from synapse.cli._recon_cmds_3d import (
    _cmd_recon_closed_loop as _cmd_recon_closed_loop,
)
from synapse.cli._recon_cmds_3d import (
    _cmd_recon_compress_3dgs as _cmd_recon_compress_3dgs,
)
from synapse.cli._recon_cmds_3d import (
    _cmd_recon_convert_3dgs as _cmd_recon_convert_3dgs,
)
from synapse.cli._recon_cmds_3d import (
    _cmd_recon_export_glb as _cmd_recon_export_glb,
)
from synapse.cli._recon_cmds_3d import (
    _cmd_recon_export_gltf_3dgs as _cmd_recon_export_gltf_3dgs,
)
from synapse.cli._recon_cmds_3d import (
    _cmd_recon_invert_video as _cmd_recon_invert_video,
)
from synapse.cli._recon_cmds_3d import (
    _load_fgpp_exr_dir as _load_fgpp_exr_dir,
)
from synapse.cli._recon_cmds_3d import (
    _write_obj as _write_obj,
)
from synapse.cli._recon_cmds_3d import (
    logger as logger,
)
from synapse.cli._recon_cmds_motion import (
    _cmd_recon_run_interaction_experiment as _cmd_recon_run_interaction_experiment,
)
from synapse.cli._recon_cmds_motion import (
    _cmd_recon_track_combat_weapons as _cmd_recon_track_combat_weapons,
)
from synapse.cli._recon_dispatch import (
    _cmd_recon_eval_e2e as _cmd_recon_eval_e2e,
)
from synapse.cli._recon_dispatch import (
    _cmd_recon_extract_motion as _cmd_recon_extract_motion,
)
from synapse.cli._recon_dispatch import (
    _cmd_recon_face_texture as _cmd_recon_face_texture,
)
from synapse.cli._recon_dispatch import (
    _cmd_recon_list_domains as _cmd_recon_list_domains,
)
from synapse.cli._recon_dispatch import (
    _cmd_recon_run_domain as _cmd_recon_run_domain,
)
from synapse.cli._recon_dispatch import (
    _cmd_recon_text_to_motion as _cmd_recon_text_to_motion,
)
from synapse.cli._recon_dispatch import (
    dispatch_recon as dispatch_recon,
)
from synapse.cli._recon_parsers import (
    register_recon_subparser as register_recon_subparser,
)
from synapse.cli.common import Any as Any
from synapse.cli.common import AssetNotFoundError as AssetNotFoundError
from synapse.cli.common import ContractValidationError as ContractValidationError
from synapse.cli.common import ExitCode as ExitCode
from synapse.cli.common import Path as Path
from synapse.cli.common import SynapseError as SynapseError
from synapse.cli.common import _run_with_json_mode as _run_with_json_mode
from synapse.cli.common import argparse as argparse
from synapse.cli.common import json as json
from synapse.cli.common import sys as sys
