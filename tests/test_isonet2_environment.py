from pyp.detect.isonet_tools import get_isonet2_path


def test_volta_uses_cuda121_environment(monkeypatch):
    monkeypatch.setattr("pyp.detect.isonet_tools.get_compute_capability", lambda: (7, 0))

    command = get_isonet2_path()

    assert "/opt/pixi/IsoNet2-volta/.pixi/envs/default" in command


def test_ampere_and_blackwell_use_cuda128_environment(monkeypatch):
    for capability in ((8, 0), (10, 0)):
        monkeypatch.setattr("pyp.detect.isonet_tools.get_compute_capability", lambda capability=capability: capability)

        command = get_isonet2_path()

        assert "/opt/pixi/IsoNet2/.pixi/envs/default" in command
        assert "IsoNet2-volta" not in command


def test_unknown_gpu_uses_cuda128_environment(monkeypatch):
    monkeypatch.setattr("pyp.detect.isonet_tools.get_compute_capability", lambda: None)

    command = get_isonet2_path()

    assert "/opt/pixi/IsoNet2/.pixi/envs/default" in command
    assert "IsoNet2-volta" not in command
