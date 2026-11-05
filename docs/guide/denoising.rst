=========
Denoising
=========

``nextPYP`` wraps neural denoisers for **tomograms** and **micrographs**.
Train and eval are separate blocks so you can reuse models and keep graphs explicit.


Tomogram denoising
==================

Supported methods include `cryoCARE <https://github.com/juglab/cryoCARE_pip>`_,
`Topaz-Denoise <https://github.com/tbepler/topaz>`_,
`IsoNet <https://github.com/IsoNet-cryoET/IsoNet>`_ / `IsoNet2 <https://github.com/IsoNet-cryoET/IsoNet2>`_,
and Warp `Noise2Map <https://warpem.github.io/warp/reference/noise2map/noise2map/>`_ where those options appear on the form.

Use :bdg-secondary:`Denoising (train)` then :bdg-secondary:`Denoising (eval)`.
Skip training when you already have a compatible pre-trained model.
Training applies to cryoCARE and IsoNet/IsoNet2; Topaz-Denoise typically uses pre-trained models.


Training
~~~~~~~~

* Click ``Tomograms`` on :bdg-secondary:`Pre-processing` and choose :bdg-primary:`Denoising (train)`

* Pick the method and training parameters

* Optionally limit training tomograms with a :doc:`Filter</guide/filters>` via ``Filter tomograms``

* Click :fa:`play` **Run**

* Open :bdg-secondary:`Denoising (train)` to monitor training


Evaluation
~~~~~~~~~~

* Click ``Denoising model`` on :bdg-secondary:`Denoising (train)` and choose :bdg-primary:`Denoising (eval)`
  (or attach eval with a pre-trained Topaz model)

* Select the algorithm and model

* Click :fa:`play` **Run**

* Open :bdg-secondary:`Denoising (eval)` → **View** → **Tomograms**, then use the ``Denoised`` nested tab (download badge included).
  If you enabled ``Generate half-tomograms`` upstream, the ``Half 1`` / ``Half 2`` tabs show the even/odd half-tomograms used for training-style methods such as cryoCARE

.. tip::

    * Train on a subset; evaluate on the full set
    * cryoCARE and IsoNet/IsoNet2 need a GPU; Topaz can run on CPU (default) or GPU
    * IsoNet2 runs on CUDA 12.8 for Blackwell GPUs. Installs that still need Volta keep a separate IsoNet2 environment. IsoNet2 refinement no longer has ``Apply missing wedge``
    * Denoised tomograms feed picking, segmentation, and related blocks
    * Downstream refinements still use the raw movie/tilt data for alignment even if you picked on denoised volumes


Micrograph denoising (single-particle)
======================================

Single-particle projects can denoise micrographs with Topaz using:

* :bdg-secondary:`Denoising` — convenience path when a single block is enough
* :bdg-secondary:`Denoising (train)` / :bdg-secondary:`Denoising (eval)` — explicit train → eval graph

#. Click ``Micrographs`` on :bdg-secondary:`Pre-processing` and choose the appropriate denoising block

#. Set Topaz options (multi-GPU / newer architectures when available on your install)

#. Click :fa:`play` **Run**

#. Open the block **View** → **Micrographs**. Switch between the datum-id tab (original) and ``Denoised``;
   enable ``Generate half-micrographs`` on :bdg-secondary:`Pre-processing` if you also want ``Half 1`` / ``Half 2``.
   Each tab has its own download badge

Denoised micrographs can feed :bdg-secondary:`Particle Picking` and related SPA blocks.
