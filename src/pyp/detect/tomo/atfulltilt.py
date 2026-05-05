import os
import sys

import numpy as np

from optparse import OptionParser

import warnings

warnings.filterwarnings('ignore')

import numpy as np  # noqa

from fulltilt.util import inference  # noqa

def run_fulltilt(dimensions,tiltseries_file,tilt_angles,prompts_xyz, prompts_label, diameters, device):

    # ---------------------------------------------------------
    # 1. Configuration & Initialization
    # ---------------------------------------------------------

    print('Initializing model...')
    model, processor_3d, _ = inference.init_model(
        config_file='configs/cfg_cryo.py',
        checkpoint_path='weights/fulltilt.pth',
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
    print('Running inference pipeline...')
    centers, diameters, labels, scores = inference.pipeline(
        model=model,
        processor_3d=processor_3d,
        tomogram_whd=tomogram_whd,
        tiltseries=tiltseries,
        thetas=tilt_angles,
        prompts_xyz=prompts_xyz,
        prompts_label=prompts_label,
        diameters=diameters,
        device=device,
    )

    # ---------------------------------------------------------
    # 5. Output Results
    # ---------------------------------------------------------
    print('\n--- Top 10 Predictions ---')
    print(f'Centers: {centers[:10]}')
    print(f'Diameters: {diameters[:10]}')
    print(f'Labels: {labels[:10]}')
    print(f'Confidence scores: {scores[:10]}')
    
    # reverse z-dimension to match pyp convention
    centers[:,2] = dimensions[1] - centers[:,2]
    
    return centers

def fulltilt_predict( name, dimensions, diameter, device = 'cuda' ):

    particle_coordinates = np.array([])
    
    # read manual cordinates if they exist
    if os.path.exists('prompts.npy'):
        # read unbinned coordinates from website
        prompts_xyz = np.load('prompts.npy')

        # Assign a class label to each 3D prompt
        prompts_label = [1] * prompts_xyz.shape[0]

        # Provide diameter (in pixels) for the target objects
        diameters = diameter * np.ones((prompts_xyz.shape[0]), dtype='float')

        tilt_angles = np.loadtxt( name + ".tlt", dtype='float').tolist()

        particle_coordinates = run_fulltilt( dimensions, name + "_tiltseries.npy", tilt_angles, prompts_xyz, prompts_label, diameters, device )
    else:
        print("No prompts found!")
        
    return particle_coordinates

def main():

    parser = OptionParser()

    parser.add_option("--name", type="string", default='postprocess', help="Output rootname")

    parser.add_option("--dimensions", type="string", default="", help="Comma separated dimensions (x,y,z)")

    parser.add_option("--diameter", type="float", default=0, help="Particle diameter in binned voxels")

    parser.add_option("--device", type="string", default="cuda", help="Use GPU acceleration")

    (options, args) = parser.parse_args()
    
    # Parse the dimensions
    if options.dimensions:
        x, y, z = map(int, options.dimensions.split(','))
    else:
        x, y, z = 0, 0, 0
    dimensions = np.array([x, y, z])
    coordinates = fulltilt_predict( options.name, dimensions, options.diameter, options.device )

    # save results to file
    if len(coordinates) > 0:
        np.save( f"{options.name}_coordinates.npy", coordinates )

if __name__ == '__main__':
    main()
