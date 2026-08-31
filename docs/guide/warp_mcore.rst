=========================
Warp/M and M-core
=========================

``nextPYP`` integrates pieces of the Warp/M ecosystem for tomography:

* :bdg-secondary:`Pre-processing (warp)` — WarpTools-style tilt-series pre-processing producing ``Tomograms``
* :bdg-secondary:`M-core refinement` — M / MCore high-resolution refinement that consumes Relion Refine3D-style outputs

Both blocks are preview integrations. Upstream Relion stages are documented in :doc:`/guide/relion`.


When to use
-----------

* You want Warp-based pre-processing instead of (or in addition to) native :bdg-secondary:`Pre-processing`
* You have finished :bdg-secondary:`Relion refinement` and want M-core for further high-resolution refinement
* You are following a hybrid pipeline such as native/Warp pre-process → pick → Relion → M-core


Pre-processing (warp)
---------------------

.. nextpyp:: WarpTools-oriented tomogram pre-processing
  :collapsible: open

  #. Click ``Tilt-series`` on :bdg-secondary:`Tomography (from Raw Data)` (or another import block) and choose :bdg-primary:`Pre-processing (warp)`

  #. Set microscope and Warp/M pre-processing parameters to match your dataset

  #. Configure :fa:`cogs` **Resources** (GPU partitions are typically required)

  #. Click :fa:`play` **Run**

  #. Open :bdg-secondary:`Pre-processing (warp)` to inspect tomograms and logs

Downstream picking, denoising, and segmentation work the same way as after native :bdg-secondary:`Pre-processing`
(see :doc:`/guide/picking3d`, :doc:`/guide/denoising`, :doc:`/guide/segmentation`).


M-core refinement
-----------------

M-core expects Relion Refine3D-style products (half-maps and particle STAR metadata).
In ``nextPYP`` those are produced by :bdg-secondary:`Relion refinement` and passed through as particles sockets—no separate metadata converter is required.

.. nextpyp:: Run M / MCore after Relion refinement
  :collapsible: open

  #. Click ``Particles`` on :bdg-secondary:`Relion refinement` and choose :bdg-primary:`M-core refinement`

  #. Review M-core / shape-mask and related options on the form

  #. Configure :fa:`cogs` **Resources** (GPU recommended)

  #. Click :fa:`play` **Run**

  #. Open :bdg-secondary:`M-core refinement` to inspect reconstructions, masks, and logs

You can chain :bdg-secondary:`M-core refinement` into another M-core block when you want successive M stages.


Connection rules
----------------

.. list-table::
  :header-rows: 1
  :widths: 40 40 20

  * - From
    - To
    - Allowed?
  * - :bdg-secondary:`Relion refinement`
    - :bdg-secondary:`M-core refinement`
    - Yes
  * - :bdg-secondary:`M-core refinement`
    - :bdg-secondary:`M-core refinement`
    - Yes
  * - :bdg-secondary:`Relion initial refinement`
    - :bdg-secondary:`M-core refinement`
    - No
  * - :bdg-secondary:`M-core refinement`
    - :bdg-secondary:`Relion refinement`
    - No

.. tip::

  Half-map denoising during refinement can use Warp's `Noise2Map <https://warpem.github.io/warp/reference/noise2map/noise2map/>`_ wrappers where those options appear on the form.
  Tomogram denoising methods (including IsoNet2) are covered in :doc:`/guide/denoising`.


Tips
----

* Keep pixel size, particle diameter, and symmetry aligned with the Relion stage that produced the inputs.
* If M-core fails to find Relion products, confirm the upstream :bdg-secondary:`Relion refinement` finished successfully and that you did not wire from :bdg-secondary:`Relion initial refinement`.
* Related overview of all tomography blocks: :doc:`/guide/overview`.
