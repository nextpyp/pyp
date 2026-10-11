===================
2D particle picking
===================

In current ``nextPYP`` builds, single-particle picking lives in the dedicated :bdg-secondary:`Particle Picking` block
(fed by ``Micrographs`` from :bdg-secondary:`Pre-processing`).
Older projects may still use :bdg-secondary:`Pre-processing (legacy)`, which embeds the same picking methods inside pre-processing.

Particle positions are stored as named **lists**. You can keep several lists per picking block.

For an end-to-end example, see the :doc:`single-particle tutorial</tutorials/spa_empiar_10025>`.


Import coordinates
==================

External coordinates can be imported as EMAN box files (``*.box``) or IMOD model files (``*.spk``):

#. Click ``Micrographs`` on :bdg-secondary:`Pre-processing` and choose :bdg-primary:`Particle Picking`

#. Open the block settings and go to the **Particle detection** tab

#. Set ``Method`` to ``import``

#. Set ``Particle radius (A)`` (for visualization)

#. Set ``Import particle coordinates (*.box, *.spk)`` to a folder that contains one ``.box`` or ``.spk`` file per micrograph

#. Click :fa:`play` **Run**

#. Open :bdg-secondary:`Particle Picking` and check the **Micrographs** tab


Manual picking
==============

#. Open :bdg-secondary:`Particle Picking` and go to the **Micrographs** tab

#. Create a list: enter a name and click :bdg-primary:`New`

#. Click particles on the current micrograph; move through the dataset with the navigation bar

#. Open settings → **Particle detection**, set ``Method`` to ``manual``, set the radius, and choose the list under ``Select list for training``

#. Click :fa:`play` **Run**

.. tip::

    - Right-click a green marker to delete a particle
    - Positions save as you add or remove them
    - Use :bdg-primary:`Copy`, :bdg-primary:`Delete`, and :bdg-primary:`Load` to manage lists


Size-based picking
==================

#. In :bdg-secondary:`Particle Picking` settings → **Particle detection**, set ``Method`` to ``auto`` or ``all``
   (``auto`` is more conservative; ``all`` tends to overpick)

#. Set ``Particle radius (A)`` and related options

#. Click :fa:`play` **Run**

#. Inspect picks on the **Micrographs** tab


Amyloid / filament picking
==========================

For amyloid or filamentous samples, set ``Method`` to ``amyloid`` to use Relion's amyloid detection tools inside :bdg-secondary:`Particle Picking`.
Tune radius and amyloid-specific options on **Parameters**, then click :fa:`play` **Run**.
Inspect results on the **Micrographs** tab (including amyloid preview imagery when available).


Neural-network picking
======================

NN methods need a particle list for training, then an evaluation pass on the full dataset.
``nextPYP`` includes a self-supervised picker and a `Topaz <https://github.com/tbepler/topaz>`_ wrapper.

You can either:

* Use train/eval ``Method`` values inside :bdg-secondary:`Particle Picking` (``pyp-train`` / ``pyp-eval``, ``topaz-train`` / ``topaz-eval``), or
* Use the dedicated :bdg-secondary:`Particle picking (train)` and :bdg-secondary:`Particle picking (eval)` blocks when you want an explicit train → eval graph


Training
^^^^^^^^

#. Set ``Method`` to ``pyp-train`` or ``topaz-train`` (or create :bdg-secondary:`Particle picking (train)`)

#. On the **Training/Evaluation** tab, set parameters and choose ``Select list for training``

#. Click :fa:`play` **Run**

.. tip::

    - Training needs a GPU (standalone GPU host or a properly configured SLURM GPU partition)
    - Models are saved under ``train/YYYYMMDD_HHMMSS/`` in the project
    - Hard datasets may need more labeled particles


Evaluation
^^^^^^^^^^

#. Set ``Method`` to ``pyp-eval`` or ``topaz-eval`` (matching the trainer), or use :bdg-secondary:`Particle picking (eval)`

#. Point at the trained model file

#. Click :fa:`play` **Run**

#. Inspect picks on the **Micrographs** tab


Class Selection
===============

After :bdg-secondary:`2D Classification`, add :bdg-secondary:`Class Selection` to include or exclude 2D classes interactively.
Tiles show class and particle counts; invert the selection, restore the automatic selection, or use **Select only this class**.
Selected classes can feed another :bdg-secondary:`2D Classification`, Relion 3D blocks, or :bdg-secondary:`Relion helical reconstruction`. See :doc:`/guide/relion`.


Legacy note
===========

If your project still uses :bdg-secondary:`Pre-processing (legacy)`, the same **Particle detection** methods appear inside that block instead of a separate :bdg-secondary:`Particle Picking` node.
New projects should prefer :bdg-secondary:`Pre-processing` → :bdg-secondary:`Particle Picking`.
