"""Google Drive mocap library index & shard builder (sunk from scripts/ in PR-M95-05)."""

from __future__ import annotations

from synapse.mocap._gdrive.bvh_sources import (
    _convert_single_bvh_task as _convert_single_bvh_task,
)
from synapse.mocap._gdrive.bvh_sources import (
    _download_one_sfu as _download_one_sfu,
)
from synapse.mocap._gdrive.bvh_sources import (
    _ingest_aistpp as _ingest_aistpp,
)
from synapse.mocap._gdrive.bvh_sources import (
    _ingest_cmu as _ingest_cmu,
)
from synapse.mocap._gdrive.bvh_sources import (
    _ingest_style100 as _ingest_style100,
)
from synapse.mocap._gdrive.bvh_sources import (
    _pack_entries_into_shards as _pack_entries_into_shards,
)
from synapse.mocap._gdrive.bvh_sources import (
    _run_cpu_jobs_and_shard as _run_cpu_jobs_and_shard,
)
from synapse.mocap._gdrive.bvh_sources import (
    _stage_bandai as _stage_bandai,
)
from synapse.mocap._gdrive.bvh_sources import (
    _stage_lafan1 as _stage_lafan1,
)
from synapse.mocap._gdrive.bvh_sources import (
    _stage_sfu as _stage_sfu,
)
from synapse.mocap._gdrive.cli_entry import (
    main as main,
)
from synapse.mocap._gdrive.kinematics import (
    AISTPP_GENRE_MAP as AISTPP_GENRE_MAP,
)
from synapse.mocap._gdrive.kinematics import (
    AISTPP_MOTIONS_URL as AISTPP_MOTIONS_URL,
)
from synapse.mocap._gdrive.kinematics import (
    ALL_SOURCE_META as ALL_SOURCE_META,
)
from synapse.mocap._gdrive.kinematics import (
    BANDAI_REPO_URL as BANDAI_REPO_URL,
)
from synapse.mocap._gdrive.kinematics import (
    CMU_REPO_URL as CMU_REPO_URL,
)
from synapse.mocap._gdrive.kinematics import (
    INTERHUMAN_ANNOTS_URL as INTERHUMAN_ANNOTS_URL,
)
from synapse.mocap._gdrive.kinematics import (
    INTERHUMAN_MOTIONS_URL as INTERHUMAN_MOTIONS_URL,
)
from synapse.mocap._gdrive.kinematics import (
    INTERX_TRAIN_H5_URL as INTERX_TRAIN_H5_URL,
)
from synapse.mocap._gdrive.kinematics import (
    INTERX_ZIP_URL as INTERX_ZIP_URL,
)
from synapse.mocap._gdrive.kinematics import (
    LAFAN1_ZIP_URL as LAFAN1_ZIP_URL,
)
from synapse.mocap._gdrive.kinematics import (
    MOTIONX_BASE_URL as MOTIONX_BASE_URL,
)
from synapse.mocap._gdrive.kinematics import (
    R_ZUP_TO_YUP as R_ZUP_TO_YUP,
)
from synapse.mocap._gdrive.kinematics import (
    REPO_ROOT as REPO_ROOT,
)
from synapse.mocap._gdrive.kinematics import (
    SFU_BASE_URL as SFU_BASE_URL,
)
from synapse.mocap._gdrive.kinematics import (
    SFU_INDEX_URL as SFU_INDEX_URL,
)
from synapse.mocap._gdrive.kinematics import (
    STYLE100_TAR_URL as STYLE100_TAR_URL,
)
from synapse.mocap._gdrive.kinematics import (
    USER_AGENT as USER_AGENT,
)
from synapse.mocap._gdrive.kinematics import (
    _apply_up_axis_and_floor as _apply_up_axis_and_floor,
)
from synapse.mocap._gdrive.kinematics import (
    _classify_clip as _classify_clip,
)
from synapse.mocap._gdrive.kinematics import (
    _download_file as _download_file,
)
from synapse.mocap._gdrive.kinematics import (
    _finalize_positions_job as _finalize_positions_job,
)
from synapse.mocap._gdrive.kinematics import (
    _kinematics_from_yup_positions as _kinematics_from_yup_positions,
)
from synapse.mocap._gdrive.kinematics import (
    _resample_indices as _resample_indices,
)
from synapse.mocap._gdrive.kinematics import (
    _safe_clip_id as _safe_clip_id,
)
from synapse.mocap._gdrive.kinematics import (
    _sha256_file as _sha256_file,
)
from synapse.mocap._gdrive.kinematics import (
    _Smpl22FastFK as _Smpl22FastFK,
)
from synapse.mocap._gdrive.smpl_sources import (
    _ingest_amass as _ingest_amass,
)
from synapse.mocap._gdrive.smpl_sources import (
    _ingest_beat2 as _ingest_beat2,
)
from synapse.mocap._gdrive.smpl_sources import (
    _ingest_interhuman as _ingest_interhuman,
)
from synapse.mocap._gdrive.smpl_sources import (
    _ingest_interx as _ingest_interx,
)
from synapse.mocap._gdrive.smpl_sources import (
    _ingest_motionx_subset as _ingest_motionx_subset,
)
from synapse.mocap._gdrive.smpl_sources import (
    _pull_existing_index as _pull_existing_index,
)
