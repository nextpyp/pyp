import numpy as np

from pyp.inout.utils.pyp_edit_box_files import _imod_sphere_radius, coordinates_to_model_file


def test_imod_sphere_radius_rounds_fractional_values():
    assert _imod_sphere_radius(3.1746031746031744) == 3
    assert _imod_sphere_radius(0.4) == 1
    assert _imod_sphere_radius("10.6") == 11
    assert _imod_sphere_radius(None) == 50


def test_coordinates_to_model_file_passes_integer_sphere(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    commands = []

    def capture(command):
        commands.append(command)

    monkeypatch.setattr(
        "pyp.inout.utils.pyp_edit_box_files.run_shell_command", capture
    )
    coordinates_to_model_file(
        np.array([[10.0, 20.0, 30.0, 4.0]]),
        "tilt7.spk",
        radius=3.1746031746031744,
    )
    assert any("-sphere 3 " in command for command in commands)
    assert not any("3.174" in command for command in commands)
