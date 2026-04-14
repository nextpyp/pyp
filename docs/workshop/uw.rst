###############
UW walk through
###############

Session 1 - Pre-processing, segmentation, and denoising
=======================================================

For this session, we will use a subset of 26 tilt-series from the dataset **Imm-ADA-Oct18-dataset**.

Import data and pre-processing
------------------------------

.. nextpyp:: Step 1: Import raw tilt-series
  :collapsible: open

  * Click :bdg-primary:`Import Data` and select :bdg-primary:`Tomography (from Raw Data)`

  * On the **Raw data** tab:

    - Set the ``Location`` by clicking on the :fa:`search` icon and browsing to */nfs/bartesaghilab2/data/KellyLee/Imm-ADA-Oct18-dataset*

    - Type ``Oct18-b4g1-TS-1*.tif`` into the filter box (lower right) and click the :fa:`filter` icon. You should see 10 matches.

    - Click :bdg-primary:`Choose File Pattern` to save your selection

    - Set ``Binning`` to 2 (we do this to accelerate processing because the data is in super-resolution mode)

  * On the **Microscope parameters** tab:

    - Set ``Pixel size (A)`` to 0.6818

    - Set ``Acceleration voltage (kV)`` to 300

    - Set ``Tilt-axis angle (degrees)`` to 90

  * Click :bdg-primary:`Save` and :bdg-primary:`Run` the block.

.. nextpyp:: Step 2: Pre-processing
  :collapsible: open

  * Click on ``Tilt-series`` (output of the :bdg-secondary:`Tomography (from Raw Data)` block) and select :bdg-primary:`Pre-processing`

  * On the **Frame alignment** tab:

    - Set ``Alignment method`` to *motioncor3*

  * On the **Tilt-series alignment** tab:

    - Set ``Alignment method`` to *aretomo3*

    - Disable ``Auto binning``

    - Set ``Binning for tilt-series alignment`` to 2

    - Disable ``Reshape tilt-images into squares``

  * On the  **CTF determination** tab:

    - Set ``Max resolution (A)`` to 6

    - Set ``Min defocus (A)`` to 15000

    - Set ``Max defocus (A)`` to 70000

  * On the **Tomogram reconstruction** tab:

    - Set ``Tomogram thickness (unbinned voxels)`` to 1536

    - Set ``2D filtering`` to *none*

    - Enable ``Generate half-tomograms``

  * On the **Resources** tab

    - Set ``Split, Threads`` to 11

  * Click :bdg-primary:`Save`, :bdg-primary:`Run`, and :bdg-primary:`Start Run for 1 block`. Follow the status of the run in the **Jobs** panel

Tomogram segmentation
---------------------

For segmenting tomograms, we will use a pre-trained `MemBrain-Seg <https://github.com/teamtomo/membrain-seg>`_ model that can be directly applied to tomograms produced by the pre-processing block. In addition, we will clean up the segmentation results using geometric criteria.

.. nextpyp:: Step 3: Segmentation
  :collapsible: open

  * Click on ``Tomograms`` (output of the :bdg-secondary:`Pre-processing` block) and select :bdg-primary:`Segmentation (membrain/tardis)`

  * On the  **Tomogram segmentation** tab:

    - Enable ``Pre-process tomograms``

      - Set ``Pixel size rescaling`` to 11

      - Enable ``Deconvolution filter``

    - Set ``Pre-trained model (*.ckpt)`` to */nfs/bartesaghilab/membrain-seg-models/MemBrain_seg_v10_alpha.ckpt*

    - Set ``Filter connected components`` to *by number*

      - Set ``Components to keep`` to 16

    - Enable ``Test time augmentation``

    - Set ``Sliding window size`` to 96

  * On the  **Resources** tab (make sure *Show advanced options* is enabled):

    - Set ``Split, Bundle size`` to 26
    
  * Click :bdg-primary:`Save`, :bdg-primary:`Run`, and :bdg-primary:`Start Run for 1 block`. Follow the status of the run in the **Jobs** panel

Tomogram denoising
------------------

For denoising tomograms, we will demonstrate the use of `IsoNet2 <https://github.com/IsoNet-cryoET/IsoNet2>`_. Unlike segmentation models that can generalize well to different types of data, denoising models typically require re-training to achieve the best performance.

.. nextpyp:: Step 1: Training
  :collapsible: open

  * Click on ``Tomograms`` (output of the :bdg-secondary:`Pre-processing` block) and select :bdg-primary:`Denoising (train)`

  * On the  **Tomogram denoising** tab:

    - Set ``Method`` to *isonet2*

    - Enable ``Use masking``

      - Set ``Epochs for training`` to 30

      - Set ``Loss function`` to *Huber*

      - Set ``CTF mode`` to *"None"*

      - Set ``B-factor`` to 200

    - Set ``Epochs for training`` to 30

    - Set ``Loss function`` to *Huber*

    - Set ``Missing wedge weight in loss`` to 200

    - Set ``B-factor`` to 200

  * Click :bdg-primary:`Save`, :bdg-primary:`Run`, and :bdg-primary:`Start Run for 1 block`. Follow the status of the run in the **Jobs** panel

.. nextpyp:: Step 2: Evaluation
  :collapsible: open

  * Click on ``Denoising model`` (output of the :bdg-secondary:`Denoising (train)` block) and select :bdg-primary:`Denoising (eval)`

  * On the  **Tomogram denoising** tab:

    - Set ``Method`` to *isonet2*

    - Set ``Trained model`` to *isonet2/isonet_network_isonet2-n2n_unet-medium_96_full.pt*

  * On the  **Resources** tab:

    - Set ``Split, Bundle size`` to 26

  * Click :bdg-primary:`Save`, :bdg-primary:`Run`, and :bdg-primary:`Start Run for 1 block`. Follow the status of the run in the **Jobs** panel
