import os
import warnings
from optparse import OptionParser
from pathlib import Path

warnings.filterwarnings('ignore')

import numpy as np  # noqa
from fulltilt.util import inference  # noqa


def load_fulltilt_angles(path_stem):
    """Load angles prepared for Fulltilt ({stem}_fulltilt.tlt), else fall back to {stem}.tlt."""
    fulltilt_tlt = f"{path_stem}_fulltilt.tlt"
    if os.path.exists(fulltilt_tlt):
        return np.loadtxt(fulltilt_tlt, dtype=float, ndmin=1).tolist()
    print(f"Fulltilt angle file {fulltilt_tlt} not found; falling back to {path_stem}.tlt.")
    return np.loadtxt(f"{path_stem}.tlt", dtype=float, ndmin=1).tolist()


def run_fulltilt(
    dimensions,
    tiltseries_file,
    tilt_angles,
    prompts_xyz,
    prompts_label,
    diameters,
    num_queries,
    nms_threshold,
    confidence_score_threshold,
    device,
    checkpoint_path,
    config_file,
):

    # ---------------------------------------------------------
    # 1. Configuration & Initialization
    # ---------------------------------------------------------

    print(f'Initializing model using {checkpoint_path} and {config_file}...')
    model, processor_3d, _ = inference.init_model(
        config_file=config_file,
        checkpoint_path=checkpoint_path,
        num_queries=num_queries,
        device=device,
    )

    # ---------------------------------------------------------
    # 2. Data Loading & Preprocessing
    # ---------------------------------------------------------
    # Define the 3D dimensions of the reconstructed tomogram (Width, Height, Depth)
    tomogram_whd = (dimensions[0], dimensions[2], dimensions[1])

    # Load the aligned tilt-series images
    # Shape should be (Channels/Tilts, Height, Width)
    tiltseries = np.load(tiltseries_file)

    # Normalize pixel intensities to the range [0, 255] for image processing
    ts_min, ts_max = tiltseries.min(), tiltseries.max()
    tiltseries = (tiltseries - ts_min) / (ts_max - ts_min) * 255

    # ---------------------------------------------------------
    # 4. Run Inference Pipeline
    # ---------------------------------------------------------

    # same instance
    if os.path.exists(f"{Path(tiltseries_file).stem.replace('_tiltseries','')}_prompts.npy"):
        print('Running same-instance inference pipeline...')
        centers, diameters, labels, scores = inference.pipeline(
            model=model,
            processor_3d=processor_3d,
            tomogram_whd=tomogram_whd,
            tiltseries=tiltseries,
            thetas=tilt_angles,
            prompts_xyz=prompts_xyz,
            prompts_label=prompts_label,
            diameters=diameters,
            nms_threshold=nms_threshold,
            confidence_score_threshold=confidence_score_threshold,
            device=device,
        )
    # cross-instance
    else:
        # Source tomogram dimensions are independent of the target dimensions.
        prompt_nx, prompt_ny, prompt_nz = np.load('prompts_dimensions.npy')
        prompt_tomogram_whd = (prompt_nx, prompt_nz, prompt_ny)

        # load tilt-series where prompt was defined
        prompt_tiltseries = np.load('prompts_tiltseries.npy')
        ts_min, ts_max = prompt_tiltseries.min(), prompt_tiltseries.max()
        prompt_tiltseries = (prompt_tiltseries - ts_min) / (ts_max - ts_min) * 255

        # use prompt series angles when available (must match prompt_tiltseries channels)
        if os.path.exists('prompts_fulltilt.tlt'):
            prompt_tilt_angles = np.loadtxt('prompts_fulltilt.tlt', dtype=float, ndmin=1).tolist()
        else:
            prompt_tilt_angles = tilt_angles

        print('Getting prototypes...')
        prototypes_dict = inference.pipeline_get_prototypes(
            model=model,
            tomogram_whd=prompt_tomogram_whd,
            tiltseries=prompt_tiltseries,
            thetas=prompt_tilt_angles,
            prompts_xyz=prompts_xyz,
            prompts_label=prompts_label,
            diameters=diameters,
            device=device,
        )

        print('Running cross-instance inference pipeline...')
        centers, diameters, labels, scores = inference.pipeline_inference_with_prototypes(
            model=model,
            processor_3d=processor_3d,
            tomogram_whd=tomogram_whd,
            tiltseries=tiltseries,
            thetas=tilt_angles,
            prototypes_dict=prototypes_dict,
            nms_threshold=nms_threshold,
            confidence_score_threshold=confidence_score_threshold,
            device=device,
        )

    if len(centers) > 0:
        # ---------------------------------------------------------
        # 5. Output Results
        # ---------------------------------------------------------
        print('\n--- Top 10 Predictions ---')
        print(f'Centers: {centers[:10]}')
        print(f'Diameters: {diameters[:10]}')
        print(f'Labels: {labels[:10]}')
        print(f'Confidence scores: {scores[:10]}')

        # reverse z-dimension to match pyp convention
        centers[:, 2] = dimensions[1] - centers[:, 2]

    return centers


def fulltilt_predict(
    name,
    dimensions,
    diameter,
    num_queries,
    nms_threshold,
    confidence_score_threshold,
    device='cuda',
    checkpoint_path='weights/fulltilt.pth',
    config_file='configs/cfg_cryo.py',
):

    particle_coordinates = np.array([])

    # read manual cordinates if they exist
    if os.path.exists('prompts.npy'):
        # read unbinned coordinates from website
        prompts_xyz = np.load('prompts.npy')

        # Assign a class label to each 3D prompt
        prompts_label = [1] * prompts_xyz.shape[0]

        # Provide diameter (in pixels) for the target objects
        diameters = diameter * np.ones((prompts_xyz.shape[0]), dtype='float')

        tilt_angles = load_fulltilt_angles(name)

        particle_coordinates = run_fulltilt(
            dimensions,
            name + "_tiltseries.npy",
            tilt_angles,
            prompts_xyz,
            prompts_label,
            diameters,
            num_queries,
            nms_threshold,
            confidence_score_threshold,
            device,
            checkpoint_path,
            config_file,
        )
    else:
        print("No prompts found!")

    return particle_coordinates


def main():

    parser = OptionParser()
    parser.add_option(
        "--name", type="string", default='postprocess', help="Output rootname",
    )
    parser.add_option(
        "--dimensions", type="string", default="", help="Comma separated dimensions (x,y,z)",
    )
    parser.add_option(
        "--diameter", type="float", default=0, help="Particle diameter in binned voxels",
    )
    parser.add_option(
        "--device", type="string", default="cuda", help="Use GPU acceleration",
    )
    parser.add_option(
        "--num_queries", type="int", default=900, help="Number of queries",
    )
    parser.add_option(
        "--nms_threshold", type="float", default=-1, help="Threshold for non-maximum suppression",
    )
    parser.add_option(
        "--confidence_score_threshold",
        type="float",
        default=0.0,
        help="Threshold for confidence score",
    )
    parser.add_option(
        "--checkpoint_path",
        type="string",
        default="weights/fulltilt.pth",
        help="Path to trained model weights (*.pth)",
    )
    parser.add_option(
        "--config_file",
        type="string",
        default="configs/cfg_cryo.py",
        help="Path to model configuration file (*.py)",
    )
    (options, args) = parser.parse_args()

    # Parse the dimensions
    if options.dimensions:
        x, y, z = map(int, options.dimensions.split(','))
    else:
        x, y, z = 0, 0, 0
    dimensions = np.array([x, y, z])
    coordinates = fulltilt_predict(
        options.name,
        dimensions,
        options.diameter,
        options.num_queries,
        options.nms_threshold,
        options.confidence_score_threshold,
        options.device,
        options.checkpoint_path,
        options.config_file,
    )

    # save results to file
    if len(coordinates) > 0:
        np.save(f"{options.name}_coordinates.npy", coordinates)


if __name__ == '__main__':
    main()
