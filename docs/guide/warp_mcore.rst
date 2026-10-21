=========================
Warp/M and M-core
=========================

``nextPYP`` integrates pieces of the Warp/M ecosystem for tomography.

:bdg-secondary:`M-core refinement` is the supported Warp/M stage today: M / MCore high-resolution refinement that consumes Relion Refine3D-style outputs.

:bdg-secondary:`Pre-processing (warp)` exists in the block catalog but is **disabled** until its implementation is complete.
It does not appear in **Import Data** or socket menus. Use native :bdg-secondary:`Pre-processing` for tilt-series alignment and tomogram reconstruction.

Upstream Relion stages are documented in :doc:`/guide/relion`.


When to use
-----------

* You have finished :bdg-secondary:`Relion refinement` and want M-core for further high-resolution refinement
* You are following a hybrid pipeline such as native pre-process → pick → Relion → M-core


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
  * - :bdg-secondary:`Relion 3D initial reference`
    - :bdg-secondary:`M-core refinement`
    - No
  * - :bdg-secondary:`Relion 3D classification`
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
* If M-core fails to find Relion products, confirm the upstream :bdg-secondary:`Relion refinement` finished successfully and that you did not wire from :bdg-secondary:`Relion 3D initial reference`.
* Related overview of all tomography blocks: :doc:`/guide/overview`.
