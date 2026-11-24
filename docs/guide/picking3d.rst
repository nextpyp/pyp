===================
3D particle picking
===================

``nextPYP`` offers size-based, geometry-based, template-search, neural-network, and Fulltilt picking for tomograms,
plus interactive manual picking and import/export of coordinates.

Start from ``Tomograms`` produced by :bdg-secondary:`Pre-processing`.
(:bdg-secondary:`Pre-processing (warp)` is currently disabled; when it returns, it will also produce ``Tomograms``.)
See the :doc:`classification tutorial</tutorials/tomo_empiar_10304>` for a worked example.


Main particle picking block
===========================

The :bdg-secondary:`Particle picking` block takes ``Tomograms`` and implements the core methods below.


Import coordinates
------------------

Import IMOD models (``*.spk``) or plain-text ``*.box`` coordinates:

#. Click ``Tomograms`` on :bdg-secondary:`Pre-processing` and choose :bdg-primary:`Particle picking`

#. Set ``Detection method`` to ``import``

#. Choose the import location and set ``Particle radius (A)``

#. Click :fa:`play` **Run**

#. Confirm green markers in :bdg-secondary:`Particle picking`

.. tip::

    The project header shows the total particle count for the dataset.


Manual picking
--------------

#. Create :bdg-secondary:`Particle picking` with ``Detection method`` = ``manual`` and set ``Particle radius (A)``

#. Click :fa:`play` **Run**

#. In the block, scrub tomogram slices and click to add particles; right-click to remove. Coordinates save as you edit.


Size-based picking
------------------

Described in `Jin et al. (2024) <https://cryoem.cs.duke.edu/node/accurate-size-based-protein-localization-from-cryo-et-tomograms/>`_:

#. Set ``Detection method`` to ``size-based``, set ``Particle radius (A)`` and related thresholds

#. Click :fa:`play` **Run**

#. Inspect results in :bdg-secondary:`Particle picking`

.. tip::

    To edit automatic picks, copy the block with ``Copy files and data`` and ``Make automatically-picked particles editable``, then add or delete markers manually.


Template search
---------------

Uses `pytom-match-pick <https://sbc-utrecht.github.io/pytom-match-pick/>`_ (GPU required):

#. Set ``Detection method`` to ``template-search (pytom)``

#. Provide a ``Template``, ``Particle radius (A)``, and search options

#. Click :fa:`play` **Run**

.. tip::

    For EMDB templates with white density on a dark background, enable ``Invert`` so contrast matches your tomograms.

Template search (WarpTools)
---------------------------

Uses the CTF-aware ``ts_template_match`` command from `WarpTools <https://warpem.github.io/warp/>`_ (GPU required).
Each tilt-series is matched with its ``nextPYP`` alignment and per-tilt CTF, so picks land directly in the ``nextPYP`` tomograms:

#. Set ``Detection method`` to ``template-search (WarpTools)``

#. Provide a ``Template``, its ``Template symmetry``, and ``Particle radius (A)`` (the template diameter is twice the radius)

#. Adjust ``Angular subdivisions`` (``3`` = 7.5° steps), ``Score threshold``, and the other search options as needed

#. Click :fa:`play` **Run**

Scores are normalized per tomogram (median 0, standard deviation 1), so one ``Score threshold`` works across a dataset; ``3`` is a good starting point.
Correlation volumes are kept, and with ``Use existing scores, if available`` enabled you can change the threshold or the maximum number of particles without repeating the search.
Matching runs at the pixel size of the ``nextPYP`` tomograms, and each pick keeps the orientation found by WarpTools as its initial orientation.
By default the existing ``nextPYP`` tomograms are matched. Enable ``Recalculate tomograms with WarpTools`` to have WarpTools reconstruct each tomogram from the ``nextPYP`` alignments and CTF instead; this is slower because the motion-corrected tilt-series has to be rebuilt.

.. tip::

    Use a map with positive (white) density, such as an EMDB entry, and do not invert it: WarpTools inverts the tomogram contrast before matching.
    For apoferritin (EMPIAR-10491) use EMD-15854 with ``O`` symmetry and a particle radius of 65 A.


Fulltilt picking
----------------

:bdg-secondary:`Fulltilt (eval)` runs Fulltilt-based particle picking with same-instance and cross-instance inference (CPU or GPU, depending on options).

#. From a compatible upstream (typically particles or pre-processing outputs shown in the add-block menu), choose :bdg-primary:`Fulltilt (eval)`

#. Optionally choose a tomogram ``Filter`` if the form offers one

#. Set Fulltilt / denoised-input options as needed (for example ``use_denoised`` when picking on denoised tomograms)

#. Click :fa:`play` **Run**

#. Inspect tilt-series views and picks inside :bdg-secondary:`Fulltilt (eval)`

easymode picking
----------------

:bdg-secondary:`Particle picking (easymode eval)` segments a feature with a pre-trained `easymode <https://mgflast.github.io/easymode/>`_ network and places particles in the resulting segmentation. No training or templates are needed (GPU recommended).

#. Click ``Tomograms`` on :bdg-secondary:`Pre-processing` (or :bdg-secondary:`Denoising (eval)`) and choose :bdg-primary:`Particle picking (easymode eval)`

#. Select the ``Feature`` (e.g. ribosome, TRiC, proteasome, or filaments such as microtubule and actin) and set ``Particle radius (A)``. Features marked ``(provide model)`` need a ``Model file (*.h5, *.scnm)``. You can also select a model file to use a different network for any feature, as described in :doc:`segmentation`

#. Adjust ``Minimum spacing (A)`` (about half the particle diameter) and ``Minimum blob volume (A^3)`` to reject small fragments. Enable ``Filament mode`` to place particles along filaments

#. Click :fa:`play` **Run**

#. Inspect picks inside :bdg-secondary:`Particle picking (easymode eval)`. Enable ``Save segmentation`` to also keep the thresholded feature segmentation


Geometry-based picking blocks
=============================

Geometry-based picking targets membrane proteins on virions or vesicles, as in `Liu et al. (2023) <https://cryoem.cs.duke.edu/node/nextpyp-a-comprehensive-and-scalable-platform-for-characterizing-protein-variability-in-situ-using-single-particle-cryo-electron-tomography/>`_.


Detection of virion centers
---------------------------

#. In :bdg-secondary:`Particle picking`, set ``Detection method`` to ``virions`` and set ``Virion radius (A)``

#. Click :fa:`play` **Run**

.. tip::

    Any picking method can supply centers; if radius was not estimated, the constant ``Virion radius (A)`` is applied to all virions.


Virion segmentation
-------------------

Uses the energy-based approach in `Bartesaghi et al. (2005) <https://cryoem.cs.duke.edu/node/energy-based-segmentation-of-cryo-em-tomograms/>`_:

#. Click ``Particles`` and choose :bdg-primary:`Segmentation (closed surfaces)`

#. Adjust parameters (defaults work for EMPIAR-10164-like data)

#. Click :fa:`play` **Run**

#. In :bdg-secondary:`Segmentation (closed surfaces)`, open the **Segmentation** tab and pick a threshold column (1–8) per virion, or ``-`` to ignore

Selections save when you click a column.

.. figure:: ../images/tutorial_tomo_pre_process_segmentation.webp
    :alt: Virion segmentation


Particle picking from virions
-----------------------------

#. Click the closed-surface segmentation output and choose :bdg-primary:`Particle picking (closed surfaces)`

#. Choose ``uniform`` spacing or ``template search`` on the surface

#. Click :fa:`play` **Run**

For open membranes and filaments, use :bdg-secondary:`Segmentation (pre-trained models)` followed by :bdg-secondary:`Particle picking (surfaces, filaments)` (see :doc:`/guide/segmentation`).


Neural-network picking blocks
=============================

Train/eval picking follows `Huang et al. (2024) <https://cryoem.cs.duke.edu/node/accurate-detection-of-proteins-in-cryo-electron-tomograms-from-sparse-labels/>`_.


Model training
--------------

#. Click ``Particles`` (from :bdg-secondary:`Particle picking` or surface picking) or ``MiLoPYP particles`` from :bdg-secondary:`MiLoPYP (eval)`, then choose :bdg-primary:`Particle picking (train)`

#. Set training parameters (see :doc:`/guide/milopyp` when starting from MiLoPYP)

#. Click :fa:`play` **Run**

#. Watch training loss in :bdg-secondary:`Particle picking (train)`

.. note::

    * Roughly 40–50 particles from 2–3 tomograms is often enough
    * Models land under ``train/YYYYMMDD_HHMMSS/*.pth``


Model evaluation
----------------

#. Click ``Particles model`` and choose :bdg-primary:`Particle picking (eval)`

#. Select the ``Trained model (*.pth)`` (browser defaults to the upstream ``train/`` folder)

#. Click :fa:`play` **Run**

.. tip::

    * Re-train with more labels if accuracy is weak
    * Enable ``Fiber mode`` to group neighbors, fit a trajectory, and resample along filaments


Tilt exclusion
==============

On pre-processing **Tilt Series** / **Tomograms** views, use the tilt navigation bar to ignore bad frames before picking:

* **Ignore this image** / **Include this image** for the current tilt
* **Ignore all before** / **Ignore all after** (or the matching **Include** actions)
* Apply the same ignore/include by image index or tilt angle across every tilt-series in the block

Excluded tilts stay out of alignment and reconstruction until you include them again.
