=====================
Tomogram segmentation
=====================

Segment closed surfaces (virions / vesicles) or open membranes and filaments, then hand results to geometry-aware picking (:doc:`/guide/picking3d`).


Closed surfaces
---------------

Energy-based segmentation follows `Bartesaghi et al. (2005) <https://cryoem.cs.duke.edu/node/energy-based-segmentation-of-cryo-em-tomograms/>`_.


Find centers
~~~~~~~~~~~~

Place a marker inside each virion or vesicle with any :doc:`3D picking</guide/picking3d>` method:

* Click ``Tomograms`` on :bdg-secondary:`Pre-processing` and choose :bdg-primary:`Particle picking`

* Prefer the ``virions`` method when you also need a radius estimate

* Click :fa:`play` **Run**

* Inspect centers in the particles view


Segment surfaces
~~~~~~~~~~~~~~~~

* Click ``Particles`` and choose :bdg-primary:`Segmentation (closed surfaces)`

* Set ``Segmentation radius tolerance`` (and related options)

* Click :fa:`play` **Run**

* Open :bdg-secondary:`Segmentation (closed surfaces)` → **Segmentation**

Implicit surfaces use one threshold per virion. Pick columns ``1``–``8``, or ``-`` to ignore that object.
Selections save when you click a column. Repeat for every tilt-series you care about.

Continue with :bdg-secondary:`Particle picking (closed surfaces)` as described in :doc:`/guide/picking3d`.


Open surfaces and filaments
---------------------------

Open membranes, actin, and microtubules use `MemBrain-Seg <https://github.com/teamtomo/membrain-seg>`_ and `TARDIS <https://github.com/SMLC-NYSBC/TARDIS>`_:

* Click ``Tomograms`` and choose :bdg-primary:`Segmentation (pre-trained models)`

* Select the method and parameters. For MemBrain-Seg, point at a pre-trained ``*.ckpt`` from their GitHub releases

* Click :fa:`play` **Run**

* Inspect results in :bdg-secondary:`Segmentation (pre-trained models)`

The same block can also segment cellular features with the pre-trained networks from `easymode <https://mgflast.github.io/easymode/>`_:

* Set ``Method`` to ``easymode (pre-trained features)``

* Choose the ``Feature`` (for example membrane, microtubule, actin, mitochondrion, or void for the lamella boundary) and the probability ``Threshold``. To pick particles such as ribosomes or proteasomes, use :bdg-secondary:`Particle picking (easymode eval)` instead (see :doc:`/guide/picking3d`)

* Optionally enable ``Use denoised`` (denoising generally helps) and ``Store probabilities`` to keep the probability map

For most features no model file is needed: the weights ship with nextPYP and the tomograms are rescaled internally to the pixel size the networks were trained on. Features marked ``(provide model)`` are not included. For those features, a different ``Model version``, or your own network, set ``Model file (*.h5, *.scnm)`` to a model obtained with ``easymode download <feature>`` on a computer with internet access. You can also use a network you trained with easymode (``*.h5``, with its ``.json`` file in the same folder) or with Ais (``*.scnm``). When set, the model file takes precedence over the stored model.

.. tip::

    When picking membrane proteins, normal vectors from these segmentations can initialize particle orientations in downstream picking blocks.

.. note::

    Segmented ``*.rec`` volumes are written under ``mrc/`` in the project directory.

Continue with :bdg-secondary:`Particle picking (surfaces, filaments)` when you want geometry-based picks on open surfaces.
