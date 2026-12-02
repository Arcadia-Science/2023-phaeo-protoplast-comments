"""Repository paths, BioImage Archive links, and session mapping for the protoplast reanalysis.

Raw microscopy files are publicly deposited in the BioImage Archive under
accession S-BIAD4433 (DOI: 10.6019/S-BIAD4433).
"""

from __future__ import annotations
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

# Public BioImage Archive dataset (1,649 files, 210.63 GB across five components).
BIA_ACCESSION = os.environ.get("PHAEO_BIA_ACCESSION", "S-BIAD4433")
BIA_DOI = "10.6019/S-BIAD4433"
BIA_STUDY_URL = f"https://www.ebi.ac.uk/biostudies/bioimages/studies/{BIA_ACCESSION}"
BIA_FILES_URL = f"https://www.ebi.ac.uk/biostudies/files/{BIA_ACCESSION}"

# Morphology counting-field sessions analyzed with Cellpose-SAM -> figure_group folder.
CORE_SESSIONS: dict[str, str] = {
    "5_11_22_Pt_AlcalaseGradient": "fig3_alcalase_gradient",
    "7_15_22_PtAlc": "fig5_silica_alcalase",
    "6_9_22_PtActinDrugs": "fig7_trial1",
    "6_15_22_Pt_ActinDrugs": "fig7_trial2",
    "8_23_22_Pt_ActinDrugs_646_2560": "fig7_replication_0823",
    "8_24_22_Pt_ActinDrugs_646": "fig7_replication_0824",
    "10_06_22_PtActinDrugs": "fig7_replication_1006",
    "220225_PtPhal_ActinDrugs": "fig6_phalloidin",
    "220301_PtPhal_ActinDrugs_2": "fig6_phalloidin_2",
    "9_29_22_PtPDMPO": "fig10_pdmpo",
}

# Mapping from BioImage Archive (S-BIAD4433) component paths to canonical session names.
BIA_ARCHIVE_SESSIONS: dict[str, str] = {
    "alcalase_gradient_and_timelapse/5_11_22": "5_11_22_Pt_AlcalaseGradient",
    "silica_deprivation_and_alcalase": "7_15_22_PtAlc",
    "cytoskeletal_inhibitor_trials/6_9_22_trial1": "6_9_22_PtActinDrugs",
    "cytoskeletal_inhibitor_trials/6_15_22_trial2": "6_15_22_Pt_ActinDrugs",
    "cytoskeletal_inhibitor_trials/8_23_22_replication1": "8_23_22_Pt_ActinDrugs_646_2560",
    "cytoskeletal_inhibitor_trials/8_24_22_replication2": "8_24_22_Pt_ActinDrugs_646",
    "cytoskeletal_inhibitor_trials/10_06_22_replication3": "10_06_22_PtActinDrugs",
    "phalloidin_actin_staining/2022_02_25": "220225_PtPhal_ActinDrugs",
    "phalloidin_actin_staining/2022_03_01": "220301_PtPhal_ActinDrugs_2",
    "pdmpo_and_live_actin_staining": "9_29_22_PtPDMPO",
}

# Files above this byte size are time-lapses or large Z-stacks skipped during 2D runs.
MAX_BYTES = 1_500_000_000

# Truncated/blank-header ND2 stems (original and BioImage Archive sanitized) skipped on read.
SKIP_STEMS = frozenset(
    {
        "646_Si+_1%DMSO_002",
        "646_Siplus_1pctDMSO_002",
        "646_SiPlus_1pDMSO_003",
        "2560_SiPlus_010",
    }
)


def figure_group(session: str) -> str:
    """Published-figure sessions keep their folder; other sessions map to other_{session}."""
    return CORE_SESSIONS.get(session, f"other_{session}")
