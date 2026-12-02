########################################################################
SciLifeLab workshop: molecular pattern mining and sub-tomogram averaging
########################################################################

In this session we use **MiLoPYP-2** to find spike proteins on SARS-CoV-2 virions (EMPIAR-10453) without telling it what a spike looks like, then average the particles it finds into a 3D structure.

.. dropdown:: 🔎 How does MiLoPYP-2 work?
  :open:

  MiLoPYP-2 picks particles in two stages:

  #. **Exploration**: it cuts small patches around candidate positions, learns to group similar-looking patches, and shows you the groups (clusters). You decide which clusters contain the molecule you want.
  #. **Refinement**: a picker is trained on the clusters you chose, and then finds all instances in the tomograms.

  It is **membrane-aware**: using the segmentation from Session 2, it keeps only candidates at a sensible distance from a membrane, and orients patches perpendicular to the membrane, so all spikes look alike.

  **Iterative exploration**: each iteration re-embeds a subset of the patches, and you decide which strategy to use: **keep the good clusters** (those that contain your molecule), or **remove the bad ones**. Removing bad clusters is often easier at first: good patches are usually rare, so a cluster of only good ones is hard to find, while clusters of *bad* patches are easy to recognize.

You need the denoised tomograms and the segmentation from **Stockholm 2026 S2 - EMPIAR-10453 denoising and segmentation**, launched in :doc:`Session 2 </workshops/stockholm2026_s2>`.

MiLoPYP-2 exploration (50 min)
==============================

.. nextpyp:: Iteration 1
  :collapsible: open

  .. md-tab-set::

    .. md-tab-item:: Training

      * Click on ``Tomograms`` (output of the :bdg-secondary:`Denoising (eval)` block) and select :bdg-primary:`MiLoPYP (train)`

      * On the **Pattern Mining** tab:

        - Set ``Input type`` to *3D only*

        - Set ``Epochs`` to 50, ``Bounding box (binned voxels)`` to 72, ``Interval to perform validation`` to 5 and ``Gaussian filter`` to 0

        - Set ``DoG sizes`` to 2,5, ``DoG cutoff (std multiplier)`` to 2, ``DoG diameter (binned voxels)`` to 20 and ``DoG boundary margin (binned voxels)`` to 0

        - Enable ``Surface constrained``

          - Set ``Segmentation directory`` to the ``mrc`` folder of the segmentation block (block menu → ``Show filesystem location``)

          - Set ``Use DoG`` to *DoG* and ``Min distance`` to 5

        - Enable ``Save patches``

      * Click :fa:`play` **Run**

      .. list-table::
        :header-rows: 1
        :widths: 22 12 33 33

        * - Parameter
          - Value
          - Why
          - For your own data
        * - ``Bounding box (binned voxels)`` :bdg-danger:`critical`
          - 72
          - Patch size; large enough to include the spike and some surrounding context.
          - About 1.5–2× the particle diameter in binned voxels.
        * - ``DoG sizes`` / ``DoG cutoff`` :bdg-danger:`critical`
          - 2,5 / 2
          - Controls how many candidate positions are generated (difference-of-Gaussians blob detection).
          - If too few candidates are found, lower the cutoff or adjust the sizes.
        * - ``Min distance`` (surface) :bdg-danger:`critical`
          - 5
          - Keeps only candidates at a plausible distance from the membrane.
          - Depends on how far your molecule sticks out of the membrane.

    .. md-tab-item:: Evaluation

      * Click on ``MiLoPYP model`` (output of the **first** :bdg-secondary:`MiLoPYP (train)` block) and select :bdg-primary:`MiLoPYP (eval)`

      * On the **Pattern mining** tab:

        - Set ``Trained model (*.pth)`` to the trained model, e.g. ``YYYYMMDD_HHMMSS/model_50.pth``

        - Set ``Clusters`` to 30

        - Set ``Read patches`` to the ``train/3d_patch_info_train.npz`` file of the training block

      * Click :fa:`play` **Run**, then look at the clusters and note the ones that contain spikes

      .. list-table::
        :header-rows: 1
        :widths: 22 12 33 33

        * - Parameter
          - Value
          - Why
          - For your own data
        * - ``Clusters`` :bdg-success:`forgiving`
          - 30
          - More clusters make it easier to separate good from bad patches, but there are more to inspect.
          - 20–50 is typical.

.. nextpyp:: Iteration 2
  :collapsible: open

  .. md-tab-set::

    .. md-tab-item:: Training

      * Click on ``MiLoPYP particles`` (output of the **first** :bdg-secondary:`MiLoPYP (eval)` block) and select :bdg-primary:`MiLoPYP (train)`

      * On the **Pattern mining** tab:

        - Set ``Epochs`` to 100, ``Bounding box (binned voxels)`` to 36 and ``Interval to perform validation`` to 10

        - Enable ``Surface constrained``, with the same ``Segmentation directory``, ``Use DoG`` set to *DoG* and ``Min distance`` set to 5

        - Disable ``Remove segmentation``

        - Enable ``Iterate``

        - Set ``Patch coordinate location`` to the ``train/interactive_info_parquet.gzip`` file of the **first** evaluation block

        - Set ``Class labels`` to the comma-separated list of clusters that contain spikes

        - Enable ``Save patches`` and clear ``Read patches``

      * Click :fa:`play` **Run**

    .. md-tab-item:: Evaluation

      * Click on ``MiLoPYP Model`` (output of the **second** :bdg-secondary:`MiLoPYP (train)` block) and select :bdg-primary:`MiLoPYP (eval)`

      * Set ``Trained model (*.pth)``, set ``Clusters`` to 30, and set ``Read patches`` to the ``train/3d_patch_info_train.npz`` file of the second training block

      * Click :fa:`play` **Run**

Refinement evaluation (5 min)
=============================

.. nextpyp:: Pick all spikes with a pre-trained refinement model
  :collapsible: open

  * Click on ``MiLoPYP particles`` (output of the **last** :bdg-secondary:`MiLoPYP (eval)` block) and select :bdg-primary:`Particle picking (train)`. :bdg-secondary:`Particle picking (eval)` cannot connect here: that block only accepts a particles model. You do not need to run training

  * Click on ``Particles model`` (output of :bdg-secondary:`Particle picking (train)`) and select :bdg-primary:`Particle picking (eval)`

  * On the **Training/Evaluation** tab:

    - Set ``Trained model (*.pth)`` to ``/fastrs/bartesaghi/nextpyp/workshop/10453/20261201_052817_model_last.pth``

    - Set ``Particle radius (A)`` to 80

    - Set ``Initial particle orientation(s)`` to *from segmentation(s)*, with ``Path to segmentation(s)`` set to the ``mrc`` folder of the segmentation block

  * On the **Particle extraction** tab (sub-volumes for averaging):

    - Set ``Sub-volume export format`` to *3davg (do not invert contrast)*, ``Sub-tomogram size (voxels)`` to 64 and ``Sub-tomogram binning`` to 4

    - Disable ``Use existing reconstruction settings``; set ``2D filtering`` to *none*, enable ``Erase fiducials``, and set ``Radial filtering`` to *fakeSIRT (mimic SIRT reconstruction)*

  * Click :fa:`play` **Run**

  .. dropdown:: ⚙️ Expert note: training your own refinement model

    Instead of the pre-trained model, connect :bdg-primary:`Particle picking (train)` to the last :bdg-secondary:`MiLoPYP (eval)` block with ``Coordinates for training`` set to *class labels from MiLoPYP*, then evaluate the trained model. See :doc:`/guide/milopyp` and the :doc:`UW walk-through </workshops/uw>`.

.. admonition:: Checkpoint 2
  :class: tip

  You should now have spike particles with sub-volumes extracted.

  If this step failed or you fell behind, you have two options:

  * **Import the Checkpoint 2 blocks with their results.** Click :bdg-primary:`Import Blocks` and choose **Archive**. The blocks are added to your project together with their results, so you can catch up.

  * **Import the Session 3 workflow and run it.** Click ``Tomograms`` on the :bdg-secondary:`Denoising (eval)` block, open the **Workflows** tab, and choose **Stockholm 2026 S3 - EMPIAR-10453 MiLoPYP-2**. When asked, set each segmentation folder to the ``mrc`` folder of the segmentation block. On each iterative :bdg-secondary:`MiLoPYP (train)` block, set ``Class labels`` to the spike clusters before you run that block.

Sub-tomogram averaging (55 min)
===============================

.. dropdown:: 🔎 What is sub-tomogram averaging?
  :open:

  Each sub-volume is a noisy 3D copy of the same molecule. By aligning and averaging thousands of them, noise cancels out and the structure emerges. In ``nextPYP`` each round uses four blocks: **centering** (place particles in the middle of the box), **classification** (group similar particles and discard bad ones), **refinement** (align the classes), and **alignment** (align every particle to the reference).

.. nextpyp:: Iteration 1
  :collapsible: open

  .. md-tab-set::

    .. md-tab-item:: STA centering

      * Click ``Particles`` on :bdg-secondary:`Particle picking (eval)` and choose :bdg-primary:`STA centering`
      * Set ``Alignments from sub-volume averaging (*.txt)`` to the ``*_original_volumes.txt`` file in the ``frealign`` directory of the upstream block
      * Set ``Centering iterations`` to 1, ``Translation tolerance (binned voxels)`` to 20, ``Mask radius (binned voxels)`` to 24,24,26, ``Mask apodization (binned voxels)`` to 0 and ``Low-pass filter (cutoff, decay)`` to 0.2,0.05
      * Click :fa:`play` **Run** and review the results on **View**

    .. md-tab-item:: STA classification

      * Click ``Particles`` on :bdg-secondary:`STA centering` and choose :bdg-primary:`STA classification`
      * Click :fa:`play` **Run**
      * On **View**, include or exclude classes and pick the reference class

    .. md-tab-item:: STA refinement

      * Click ``Particles`` on :bdg-secondary:`STA classification` and choose :bdg-primary:`STA refinement`
      * Set ``C symmetry order`` to 12 and ``Out-of-plane rotation tolerance (degrees)`` to 30
      * Click :fa:`play` **Run** and review the aligned class averages on **View**

    .. md-tab-item:: STA alignment

      * Click ``Particles`` on :bdg-secondary:`STA refinement` and choose :bdg-primary:`STA alignment`
      * Set ``C symmetry order`` to 1
      * Click :fa:`play` **Run** and review the aligned reference on **View**

  .. list-table::
    :header-rows: 1
    :widths: 22 12 33 33

    * - Parameter
      - Value
      - Why
      - For your own data
    * - ``Mask radius (binned voxels)`` :bdg-danger:`critical`
      - 24,24,26
      - Restricts alignment to the particle and excludes neighbours and membrane.
      - Slightly larger than your particle in binned voxels.
    * - ``Low-pass filter (cutoff, decay)`` :bdg-success:`forgiving`
      - 0.2,0.05
      - Early rounds align low-resolution features only, which avoids aligning noise.
      - Increase the cutoff in later iterations as the map improves.
    * - ``C symmetry order`` (refinement) :bdg-danger:`critical`
      - 12
      - Rotational symmetry used to align class averages at this stage.
      - Use the symmetry of your molecule, or 1 if unknown.

.. nextpyp:: Iterations 2–4 (time permitting)
  :collapsible: closed

  Add another :bdg-secondary:`STA classification` after :bdg-secondary:`STA alignment` to start the next round (classification → refinement → alignment). Repeat through iteration 4.

If everything went well, you should have a low-resolution map of the SARS-CoV-2 spike. Its alignments can be sent to :bdg-primary:`Calculate reconstruction` to continue with constrained single-particle tomography, which is what we do with HIV-1 Gag in Session 4.

Applying this to your own data
==============================

* **Use MiLoPYP-2 for an unknown or crowded sample**, where you don't have a template or don't know what to look for. It works whether or not your sample has membranes: enable ``Surface constrained`` for membrane-associated molecules, and leave it off otherwise.
* **Segmentation quality matters**: surface-constrained exploration is only as good as the membrane segmentation.
* **Patch size and candidate detection** (bounding box, DoG settings) depend on your particle size.
* **Iterate on bad clusters**: removing clusters of junk is easier than finding a perfectly clean cluster.

Next: :doc:`Session 4 </workshops/stockholm2026_s4>`.
