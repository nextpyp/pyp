import pytest

from pyp.detect import isonet_tools


PREFIX = "tomo_denoise_isonet2_refine"


def _parameters(**overrides):
    refine = dict(
        method="isonet2", arch="unet-medium", cube_size=96, epochs=1, loss_func="L2",
        save_interval=1, learning_rate=3e-4, learning_rate_min=3e-4, mixed_precision=True,
        mw_weight=-1, bfactor=0, clip_first_peak_mode=1, do_phaseflip_input=True,
        noise_level=0, noise_mode="nofilter", random_rot_weight=0.2, with_preview=False,
        snrfalloff=0, deconvstrength=1, highpassnyquist=0.02, CTF_mode="network",
        prev_tomo_idx="1", isCTFflipped=False, pretrained_model="", batch_size=0,
        input_column="rlnDeconvTomoName",
    )
    refine.update(overrides)
    parameters = {f"{PREFIX}_{key}": value for key, value in refine.items()}
    parameters.update(tomo_denoise_isonet2_mask=True, slurm_tasks=4)
    return parameters


def _refine_command(monkeypatch, parameters):
    commands = []
    monkeypatch.setattr(isonet_tools.local_run, "stream_shell_command", lambda command, observer=None: commands.append(command))
    monkeypatch.setattr(isonet_tools, "get_isonet2_path", lambda: "")
    monkeypatch.setenv("SLURM_STEP_GPUS", "0")
    isonet_tools.isonet2_refine("tomograms.star", parameters)
    assert len(commands) == 1
    return commands[0]


# IsoNet-2.1.0 runs the isonet2 single-map CTF filter on float16 output, and cuFFT only does
# half-precision FFTs on power-of-two sizes (issue 148)
@pytest.mark.parametrize("overrides, mixed_precision", [
    (dict(), False),
    (dict(CTF_mode="wiener"), False),
    (dict(cube_size=80), False),
    (dict(cube_size=64), True),
    (dict(cube_size=128), True),
    (dict(CTF_mode="none"), True),
    (dict(CTF_mode="phase_only"), True),
    (dict(method="isonet2-n2n"), True),
    (dict(mixed_precision=False), False),
])
def test_mixed_precision_off_only_where_half_precision_fft_fails(monkeypatch, overrides, mixed_precision):
    parameters = _parameters(**overrides)
    before = dict(parameters)

    command = _refine_command(monkeypatch, parameters)

    assert f"--mixed_precision {mixed_precision}" in command
    assert f"--mixed_precision {not mixed_precision}" not in command
    assert parameters == before
