"""Regression tests for splitting movie frames into odd/even half stacks."""

from pathlib import Path

import numpy as np
import pytest

from pyp.merge import core
from pyp.preprocess import core as preprocess_core


def _disable_gain_correction(monkeypatch):
    monkeypatch.setattr(core.project_params, 'resolve_project_dir', lambda: Path('.'))
    monkeypatch.setattr(
        core.project_params,
        'resolve_tilt_series_source_path',
        lambda *args, **kwargs: Path("source"),
    )
    monkeypatch.setattr(
        'pyp.inout.image.core.get_gain_reference',
        lambda *args, **kwargs: (None, None),
    )


def test_convert_mrc_returns_number_of_frames(monkeypatch):
    _disable_gain_correction(monkeypatch)
    monkeypatch.setattr(core, 'get_image_dimensions', lambda filename: (8, 8, 5))

    raw_image, frame_count = core.convert_eer_and_tif_to_mrc_and_gain_correct(
        'movie.mrc', {}
    )

    assert raw_image == 'movie.mrc'
    assert frame_count == 5


def test_convert_eer_returns_averaged_frame_count(monkeypatch):
    _disable_gain_correction(monkeypatch)
    commands = []
    monkeypatch.setattr(core, 'get_image_dimensions', lambda filename: (8, 8, 20))
    monkeypatch.setattr(preprocess_core, 'adjust_eer_frames', lambda *args: 4)
    monkeypatch.setattr(core, 'get_imod_path', lambda: "/imod")
    monkeypatch.setattr(core, 'run_shell_command', commands.append)
    parameters = {'movie_eer_frames': 1, 'movie_eer_reduce': 2}

    raw_image, frame_count = core.convert_eer_and_tif_to_mrc_and_gain_correct(
        'movie.eer', parameters
    )

    assert raw_image == 'movie.mrc'
    assert frame_count == 5  # 20 / 4
    assert parameters['movie_eer_frames'] == 4
    assert commands == [
        '/imod/bin/clip flipx -es 1 -ez 4 movie.eer movie.mrc; rm -f movie.eer'
    ]


@pytest.mark.parametrize(
    ('frame_count', 'expected_sections'),
    [
        (4, ['0,2', '1,3']),
        (5, ['0,2,4', '1,3']),
    ],
)
def test_generate_half_micrographs_uses_only_valid_frame_indices(
    tmp_path, monkeypatch, frame_count, expected_sections,
):
    monkeypatch.chdir(tmp_path)
    Path('movie.xf').write_text(
        ''.join(f'alignment-{index}\n' for index in range(frame_count))
    )
    monkeypatch.setattr(
        core,
        'convert_eer_and_tif_to_mrc_and_gain_correct',
        lambda *args: ('movie.mrc', frame_count),
    )
    monkeypatch.setattr(core, 'get_imod_path', lambda: '/imod')

    commands = []
    monkeypatch.setattr(core, 'run_shell_command', commands.append)

    def create_average(stack, output, parameters, method):
        Path(f'{output}.avg').touch()

    monkeypatch.setattr(core.align, 'apply_alignments_and_average', create_average)
    monkeypatch.setattr(core.align, 'generate_thumbnail', lambda *args: None)
    monkeypatch.setattr(core.mrc, 'read', lambda *args: np.zeros((2, 2)))

    core.generate_half_micrographs('movie.mrc', {})

    assert [
        command.split(' -secs ', 1)[1].split(' ', 1)[0] for command in commands
    ] == expected_sections
    assert Path('movie_half1.xf').read_text().splitlines() == [
        f'alignment-{index}' for index in range(0, frame_count, 2)
    ]
    assert Path('movie_half2.xf').read_text().splitlines() == [
        f'alignment-{index}' for index in range(1, frame_count, 2)
    ]


@pytest.mark.parametrize(
    ('frame_count', 'expected_sections'),
    [
        (4, ['0,2', '1,3']),
        (5, ['0,2,4', '1,3']),
    ],
)
def test_reconstruct_tomo_halves_uses_only_valid_frame_indices(
    tmp_path, monkeypatch, frame_count, expected_sections,
):
    monkeypatch.chdir(tmp_path)
    Path('frame_list.txt').write_text('movie.mrc')
    Path('movie.xf').write_text(
        ''.join(f'alignment-{index}\n' for index in range(frame_count))
    )
    for suffix in ('xf', 'tlt', 'order'):
        Path(f'series.{suffix}').touch()

    monkeypatch.setattr(
        core,
        'retrieve_and_prepare_frames',
        lambda *args: (['movie.mrc'], frame_count),
    )
    monkeypatch.setattr(core, 'get_imod_path', lambda: '/imod')
    commands = []
    monkeypatch.setattr(core.mpi, 'submit_jobs_to_workers', commands.extend)
    monkeypatch.setattr(core, 'get_image_dimensions', lambda filename: (8, 8, 1))
    monkeypatch.setattr(core, 'symlink_force', lambda *args: None)

    # NOTE: Hook to stop the reconstruction process before it actually runs. We only want to test
    # that the correct frame indices are calculated.
    def stop_before_reconstruction(*args, **kwargs):
        raise RuntimeError('half stacks prepared')

    monkeypatch.setattr(
        core.preprocess, 'regenerate_average_quick', stop_before_reconstruction
    )

    with pytest.raises(RuntimeError, match='half stacks prepared'):
        core.reconstruct_tomo_halves_from_frames('series', {}, tmp_path)

    assert [
        command.split(' -secs ', 1)[1].split(' ', 1)[0]
        for command in commands
    ] == expected_sections
