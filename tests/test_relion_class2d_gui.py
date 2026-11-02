import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.refine.relion import relion5


def _class2d_base(**overrides):
    params = {
        "relion_classify_optimize_K": 25,
        "relion_classify_optimize_tau2_fudge": 2.0,
        "relion_classify_optimize_optimizer": "em",
        "relion_classify_optimize_em_iterations": 25,
        "relion_classify_optimize_particle_diameter": 100,
        "relion_classify_optimize_strict_lowres_exp": -1,
        "slurm_relion_tasks": 6,
        "slurm_relion_j": 2,
    }
    params.update(overrides)
    return params


def test_class2d_compute_defaults_match_hardcoded_command():
    opts = relion5._relion_compute_cli_options({})
    assert "--pool 3" in opts
    assert "--pad 2" in opts
    assert "--dont_combine_weights_via_disc" in opts
    assert "--no_parallel_disc_io" not in opts
    assert "--preread_images" not in opts
    assert "--scratch_dir" not in opts
    assert "--gpu" not in opts


def test_class2d_compute_overrides():
    opts = relion5._relion_compute_cli_options(
        {
            "relion_gui_compute_pool": 10,
            "relion_gui_compute_pad": True,
            "relion_gui_compute_parallel_disc_io": False,
            "relion_gui_compute_preread_images": True,
            "relion_gui_compute_combine_thru_disc": True,
            "relion_gui_compute_gpu": True,
        }
    )
    assert "--pool 10" in opts
    assert "--pad 1" in opts
    assert "--no_parallel_disc_io" in opts
    assert "--preread_images" in opts
    assert "--dont_combine_weights_via_disc" not in opts
    assert "--gpu" in opts
    assert "--scratch_dir" not in opts


def test_relion_gpu_ids_are_comma_separated(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,5,7")
    monkeypatch.delenv("SLURM_STEP_GPUS", raising=False)
    assert relion5._relion_managed_gpu_ids({}) == "0,1,2"
    opts = relion5._relion_gpu_options({"relion_gui_compute_gpu": True})
    assert '--gpu "0,1,2"' in opts
    assert ":" not in opts


def test_class2d_compute_scratch_when_not_preread(monkeypatch, tmp_path):
    monkeypatch.setenv("PYP_SCRATCH", str(tmp_path))
    opts = relion5._relion_compute_cli_options(
        {
            "relion_gui_compute_preread_images": False,
            "relion_gui_compute_scratch_dir": True,
        }
    )
    assert f"--scratch_dir {tmp_path}" in opts
    assert "--preread_images" not in opts


def test_scratch_checkbox_off_does_not_use_pyp_scratch(monkeypatch, tmp_path):
    monkeypatch.setenv("PYP_SCRATCH", str(tmp_path))
    opts = relion5._relion_compute_cli_options(
        {
            "micromon_block": "tomo-relion-class3d",
            "relion_gui_compute_preread_images": False,
            "relion_gui_compute_scratch_dir": False,
        }
    )
    assert "--scratch_dir" not in opts


def test_scratch_checkbox_uses_pyp_scratch_not_legacy_path(monkeypatch, tmp_path):
    monkeypatch.setenv("PYP_SCRATCH", str(tmp_path))
    opts = relion5._relion_compute_cli_options(
        {
            "micromon_block": "tomo-relion-class3d",
            "relion_gui_compute_scratch_dir": True,
            "relion_refine_computation_scratch_dir": "/not/used",
        }
    )
    assert f"--scratch_dir {tmp_path}" in opts
    assert "/not/used" not in opts


def test_scratch_checkbox_does_not_alias_onto_legacy_path():
    params = {
        "micromon_block": "tomo-relion-class3d",
        "relion_gui_compute_scratch_dir": False,
        "relion_refine_computation_scratch_dir": "",
    }
    relion5.apply_relion_gui_aliases(params)
    assert params["relion_gui_compute_scratch_dir"] is False
    assert params["relion_refine_computation_scratch_dir"] == ""


def test_scratch_alias_clears_boolean_leftover_on_legacy_path():
    params = {
        "micromon_block": "tomo-relion-class3d",
        "relion_gui_compute_scratch_dir": False,
        "relion_refine_computation_scratch_dir": False,
    }
    relion5.apply_relion_gui_aliases(params)
    assert params["relion_refine_computation_scratch_dir"] == ""
    assert relion5._relion_copy_to_scratch_enabled(params) is False


def test_class2d_old_general_keys_still_emit_flags():
    opts = relion5._class2d_classify_options(
        _class2d_base(
            relion_classify_general_ctf=True,
            relion_classify_general_intact_first_peak=True,
            relion_classify_general_psi_step=12,
            relion_classify_general_offset_range=6,
            relion_classify_general_offset_step=2,
            relion_classify_general_allow_coarser_sampling=True,
            relion_classify_general_helix=True,
            relion_classify_general_search_range=9,
            relion_classify_general_helical_outer_diameter=180,
            relion_classify_general_bimodal_psi=True,
            relion_classify_general_ignore_helical_symmetry=False,
        )
    )
    assert "--ctf" in opts
    assert "--intact_first_peak" in opts
    assert "--psi_step 12" in opts
    assert "--offset_range 6" in opts
    assert "--offset_step 2" in opts
    assert "--allow_coarser_sampling True" in opts
    assert "--helix" in opts
    assert "--bimodal_psi" in opts
    assert "--ignore_helical_symmetry" in opts
    assert "--helical_outer_diameter 180" in opts
    assert "--sigma_psi 3.0" in opts
    assert "--pool 3" in opts
    assert "--pad 2" in opts
    assert "--dont_combine_weights_via_disc" in opts
    assert "--flatten_solvent" in opts
    assert "--j 2" in opts
    assert "--j 6" not in opts


def test_class2d_new_tab_keys_emit_same_flags():
    opts = relion5._class2d_classify_options(
        _class2d_base(
            relion_classify_ctf_ctf=True,
            relion_classify_sampling_psi_step=8,
            relion_classify_helix_helix=True,
            relion_classify_helix_search_range=6,
            relion_classify_helix_ignore_helical_symmetry=True,
            relion_classify_helix_helical_rise_initial=4.75,
        )
    )
    assert "--ctf" in opts
    assert "--psi_step 8" in opts
    assert "--helix" in opts
    assert "--helical_rise_initial 4.75" in opts
    assert "--ignore_helical_symmetry" not in opts


def test_class2d_j_follows_relion_j_not_tasks():
    opts = relion5._class2d_classify_options(
        _class2d_base(slurm_relion_tasks=12, slurm_relion_j=4)
    )
    assert "--j 4" in opts
    assert "--j 12" not in opts


def test_class2d_j_defaults_when_unset():
    opts = relion5._class2d_classify_options(
        _class2d_base(slurm_relion_j=None)
    )
    assert "--j 2" in opts


def test_reference_tab_aliases_from_new_keys():
    params = {
        "relion_gui_ref_firstiter_cc": True,
        "relion_gui_ref_trust_ref_size": False,
        "relion_gui_ref_ini_high": 40,
        "relion_gui_ref_sym": "C2",
    }
    relion5.apply_relion_gui_aliases(params)
    assert params["relion_refine_init_firstiter_cc"] is True
    assert params["relion_refine_expert_trust_ref_size"] is False
    assert params["relion_refine_init_ini_high"] == 40
    assert relion5._relion_symmetry(params) == "C2"


def test_reference_tab_aliases_from_io_keys():
    params = {
        "relion_gui_io_firstiter_cc": True,
        "relion_gui_io_trust_ref_size": True,
        "relion_gui_io_ini_high": 50,
        "relion_gui_io_sym": "D2",
    }
    relion5.apply_relion_gui_aliases(params)
    assert params["relion_gui_ref_firstiter_cc"] is True
    assert params["relion_gui_ref_trust_ref_size"] is True
    assert params["relion_gui_ref_ini_high"] == 50
    assert params["relion_refine_init_firstiter_cc"] is True
    assert params["relion_refine_init_ini_high"] == 50
    assert relion5._relion_symmetry(params) == "D2"


def test_sampling_healpix_order_accepts_degrees_and_saved_orders():
    assert relion5._relion_sampling_healpix_order({"relion_gui_sampling_healpix_order": "1_8"}, default=4) == 4
    assert relion5._relion_sampling_healpix_order({"relion_gui_sampling_healpix_order": "7.5"}, default=4) == 2
    assert relion5._relion_sampling_healpix_order({"relion_gui_autosampling_healpix_order": "7_5"}, default=4) == 2
    assert relion5._relion_sampling_healpix_order({"relion_gui_autosampling_healpix_order": "0_1"}, default=4) == 8
    assert relion5._relion_sampling_healpix_order({"relion_refine_orientations_healpix_order": 2}, default=4) == 2
    assert relion5._relion_sampling_healpix_order({}, default=4) == 4


def test_auto_local_healpix_order_accepts_degrees_and_saved_orders():
    assert relion5._relion_auto_local_healpix_order({"relion_gui_autosampling_auto_local_healpix_order": "1_8"}) == 4
    assert relion5._relion_auto_local_healpix_order({"relion_gui_autosampling_auto_local_healpix_order": "7.5"}) == 2
    assert relion5._relion_auto_local_healpix_order({"relion_refine_orientations_auto_local_healpix_order": 4}) == 4
    assert relion5._relion_auto_local_healpix_order({"relion_gui_autosampling_auto_local_healpix_order": 30}) == 0


def test_helical_class2d_is_detected_without_the_dendrogram_checkbox():
    assert relion5.class2d_classifies_helical_segments({"relion_classify_helix_helix": True}) is True
    assert relion5.class2d_classifies_helical_segments({"relion_classify_general_helix": True}) is True
    assert relion5.class2d_classifies_helical_segments({
        "relion_classify_helix_helix": False,
        "relion_classify_general_helical_selection_by_dendrogram": True,
    }) is False


def test_class_selection_runs_filament_selection_with_the_form_threshold(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    class2d = tmp_path / "relion" / "Class2D"
    class2d.mkdir(parents=True)
    (class2d / "run_it025_optimiser.star").write_text("data_\n")
    commands = []

    def capture(command, *args, **kwargs):
        commands.append(command)
        return None

    monkeypatch.setattr(relion5.local_run, "stream_shell_command", capture)
    monkeypatch.setattr(relion5, "get_relion_path", lambda *args, **kwargs: "/usr/local/bin")
    monkeypatch.setattr(relion5, "_link_relion_subfolder", lambda *args, **kwargs: None)
    monkeypatch.setattr(relion5, "_require_relion_success", lambda proc, command: proc)

    relion5.run_class_selection({
        "select_filaments_enable": True,
        "select_ranker_class_ranker": False,
        "select_filaments_threshold": 0.6,
        "select_filaments_min_class_size": 1000,
    })
    assert len(commands) == 1
    assert "relion_filament_selection" in commands[0]
    assert "--threshold 0.6" in commands[0]
    assert "--classmin 1000" in commands[0]
    assert "--classmin -1000" not in commands[0]
    assert "--i Class2D/run_it025_optimiser.star" in commands[0]
    assert "--o Select/" in commands[0]


def test_class_selection_keeps_the_class_ranker_when_that_option_is_on(monkeypatch):
    calls = []
    monkeypatch.setattr(relion5, "select_filaments", lambda parameters: calls.append("filaments"))
    monkeypatch.setattr(relion5, "class_ranker", lambda parameters: calls.append("ranker"))
    monkeypatch.setattr(
        relion5, "_materialize_manual_class_selection", lambda parameters: calls.append("manual")
    )
    relion5.run_class_selection({
        "select_filaments_enable": True,
        "select_ranker_class_ranker": True,
    })
    relion5.run_class_selection({
        "select_ranker_class_ranker": False,
        "select_filaments_enable": False,
        "select_metadata_enable": False,
    })
    relion5.run_class_selection({
        "select_ranker_class_ranker": False,
        "select_filaments_enable": False,
        "select_metadata_enable": True,
    })
    assert calls == ["ranker", "manual", "manual"]


def _class2d_particle_star(rows):
    lines = [
        "data_particles",
        "",
        "loop_",
        "_rlnImageName #1",
        "_rlnClassNumber #2",
        *rows,
        "",
    ]
    return "\n".join(lines)


def test_class_selection_without_automatic_options_keeps_the_manual_classes(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    class2d = tmp_path / "relion" / "Class2D"
    class2d.mkdir(parents=True)
    (class2d / "run_it003_data.star").write_text(
        _class2d_particle_star([
            "1@particles.mrcs 1",
            "2@particles.mrcs 2",
            "3@particles.mrcs 1",
        ])
    )
    select = tmp_path / "relion" / "Select"
    select.mkdir()
    (select / "selected_classes.txt").write_text("1\n")
    (select / "particles.star").write_text(_class2d_particle_star(["2@particles.mrcs 2"]))

    def fail(parameters):
        raise AssertionError("automatic class selection must not run")

    monkeypatch.setattr(relion5, "class_ranker", fail)
    monkeypatch.setattr(relion5, "select_filaments", fail)
    relion5.run_class_selection({
        "select_ranker_class_ranker": False,
        "select_filaments_enable": False,
        "select_metadata_enable": False,
    })
    text = (select / "particles.star").read_text()
    assert "1@particles.mrcs 1" in text
    assert "3@particles.mrcs 1" in text
    assert "2@particles.mrcs" not in text


def test_class_selection_without_a_saved_class_list_fails(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "relion" / "Class2D").mkdir(parents=True)
    with pytest.raises(Exception, match="No selected 2D classes"):
        relion5.run_class_selection({})


def test_class_selection_summary_skips_ranker_scores_for_a_manual_run(monkeypatch, tmp_path):
    select = tmp_path / "relion" / "Select"
    select.mkdir(parents=True)
    (select / "selected_classes.txt").write_text("1\n3\n")
    (select / "rank_model.star").write_text(
        "\n".join([
            "data_model_classes",
            "",
            "loop_",
            "_rlnClassNumber #1",
            "_rlnClassScore #2",
            "2 0.9",
            "",
        ])
    )
    published = {}

    def capture(**fields):
        published.update(fields)

    monkeypatch.setattr("pyp.system.db_comm.save_block_summary_to_website", capture)
    relion5.publish_class_selection_summary(tmp_path, include_scores=False)
    assert published["selection"]["selected_class_nums"] == [1, 3]
    assert "class_scores" not in published["selection"]


def test_filament_selection_writes_the_dendrogram_without_subset_stars(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    class2d = tmp_path / "Class2D"
    class2d.mkdir()
    (class2d / "run_it025_optimiser.star").write_text("data_\n")
    commands = []

    def capture(command, *args, **kwargs):
        commands.append(command)
        return None

    monkeypatch.setattr(relion5.local_run, "stream_shell_command", capture)
    monkeypatch.setattr(relion5, "get_relion_path", lambda *args, **kwargs: "/usr/local/bin")
    relion5.filament_selection({"relion_classify_helix_helical_selection_classmin": 1000})
    assert len(commands) == 1
    assert "--threshold 0.85" in commands[0]
    assert "--classmin -1000" in commands[0]
    assert "--classmin 1000" not in commands[0]
    assert "--i Class2D/run_it025_optimiser.star" in commands[0]
    assert "--o Select/" in commands[0]


def test_reference_tab_aliases_from_legacy_refine_keys():
    params = {
        "relion_refine_init_firstiter_cc": True,
        "relion_refine_expert_trust_ref_size": False,
        "relion_refine_init_ini_high": 70,
    }
    relion5.apply_relion_gui_aliases(params)
    assert params["relion_gui_ref_firstiter_cc"] is True
    assert params["relion_gui_ref_trust_ref_size"] is False
    assert params["relion_gui_ref_ini_high"] == 70
