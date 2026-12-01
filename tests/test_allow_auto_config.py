"""
`allow_auto` on a file argument makes the website offer "Use the parent's output (auto)" in the
picker (F9, issue 056). pyp reads no such key; it only resolves the value "auto" for the arguments
below, so the flag must stay on exactly these, and a block list may only name blocks that show it.
"""
from pathlib import Path

import tomllib

CONFIG = Path(__file__).resolve().parents[1] / "config" / "pyp_config.toml"

REFINE_BLOCKS = ["spr_coarse_refine", "spr_fine_refine", "spr_flexible_refine", "tomo_coarse_refine"]

# argument -> True (every block that shows it) or the blocks where pyp resolves "auto"
EXPECTED = {
    "refine_parfile": REFINE_BLOCKS,            # pyp_main.py csp: latest_parfile if == "auto"
    "refine_parfile_tomo": ["tomo_coarse_refine"],
    "refine_model": REFINE_BLOCKS,              # pyp_main.py csp: latest_reference if == "auto"
    "reconstruct_dose_weighting_weights": True,  # pyp_main.csp_split: get_weight_from_projects
    "tomodrgn_vae_train_input_star": True,      # pyp_main.py tomoDRGN train
    "cryodrgn_input_star": True,                # pyp_main.py cryoDRGN train ("", "None", "auto")
    "clean_parfile": True,                      # pyp_main.py clean: parent's *_r01_??.bz2
    "mask_model": True,                         # pyp_main.py mask: parent's *_r01_??.mrc
    "sharpen_input_map": True,                  # pyp_main.py post-processing: parent's *_r01_half1.mrc
    "tomo_denoise_isonet_model": ["tomo_denoise_eval"],          # isonet_tools.isonet_predict
    "tomo_denoise_isonet2_predict_model": ["tomo_denoise_eval"],  # isonet_tools.resolve_isonet2_predict_model
    "tomo_denoise_cryocare_model": ["tomo_denoise_eval"],        # cryocare
    "detect_nn3d_ref": ["tomo_particles_eval"],  # detect/tomo/core.py, detect/joint.py
    "detect_milo_read_patches": True,           # joint._resolve_milo_auto_inputs
    "detect_milo_patch_coordinates": True,
    "detect_milo_model": True,                  # joint.miloeval -> include_model=True
    "relion_gui_io_ref": True,                  # relion5._is_unresolved_relion_reference
    "image_handler_input": ["spr_tomo_image_handler"],  # relion5.resolve_image_handler_input (not stacks)
    "helix_toolbox_input": True,                # relion5 helix toolbox -> image handler auto
}


def _config():
    with open(CONFIG, "rb") as f:
        return tomllib.load(f)


def _args(config):
    for tab, table in config["tabs"].items():
        if not isinstance(table, dict):
            continue
        for arg, spec in table.items():
            if arg.startswith("_") or not isinstance(spec, dict):
                continue
            yield tab, f"{tab}_{arg}", spec


def test_allow_auto_only_where_pyp_resolves_auto():
    config = _config()
    found = {full: spec["allow_auto"] for _, full, spec in _args(config) if "allow_auto" in spec}
    assert found == EXPECTED


def test_allow_auto_is_on_file_fields_and_names_blocks_that_show_them():
    config = _config()
    blocks = {name: spec for name, spec in config["blocks"].items() if isinstance(spec, dict)}
    for tab, full, spec in _args(config):
        if "allow_auto" not in spec:
            continue
        assert spec["type"] == "path" and "input" in spec, full
        if spec["allow_auto"] is True:
            continue
        hidden = spec.get("hidden") or []
        for block in spec["allow_auto"]:
            assert block in blocks, (full, block)
            assert tab in blocks[block]["tabs"], (full, block)
            assert block not in hidden, (full, block)
