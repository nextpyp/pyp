======================
Sub-tomogram averaging
======================

Traditional alignment-through-classification is a strong *de novo* strategy: classify and average sub-volumes,
align class averages, then align particles to the combined reference, as in `Bartesaghi et al., 2008 <https://doi.org/10.1016/j.jsb.2008.02.008>`_.
High-SNR references from this path can seed later high-resolution refinement on 2D projections.


Requirements
------------

- A :bdg-secondary:`Particle picking` block (or compatible particles) with picks you trust
- Sub-volumes exported for 3DAVG (see Step 0)


Modes of operation
------------------

:bdg-secondary:`Sub-tomogram averaging` supports four modes:

#. **Mode 0 – Global averaging and iterative centering**. Average all sub-volumes; optionally center with translation-only alignment (optionally against a radially symmetrized average).

#. **Mode 1 – 3D classification**. Cluster sub-volumes from the latest alignments and form class averages.

#. **Mode 2 – Class average alignment**. Align selected class averages to a reference class, then average the keepers into a new reference.

#. **Mode 3 – Sub-volume alignment to reference**. Align each sub-tomogram to that reference (global SO(3) or restricted in-plane search around a normal).


Masks and filters for alignment and classification
--------------------------------------------------

- **Masking**: radii in x, y, z and apodization width (binned pixels)

- **Filtering**: low- and high-pass cutoffs and decays as fractions of Nyquist (for example ``0.05,0.01``)


Step 0. Preparation
-------------------

#. In :bdg-secondary:`Particle picking`, open **Particle extraction**, set ``Sub-volume export format`` to ``3davg``, and choose ``Sub-tomogram size (voxels)`` and ``Sub-tomogram binning``

#. Click :fa:`play` **Run**

.. note::

    A 64-voxel box with binning chosen so the box is ~2.5× particle diameter is a good starting point.
    Larger boxes increase cost quickly.


Step 1. Global average and centering
------------------------------------

#. Click ``Particles`` and choose :bdg-primary:`Sub-tomogram averaging`

#. Under ``Alignments from sub-volume averaging (*.txt)``, open the upstream ``frealign`` folder and select ``*_original_volumes.txt``

#. Set ``Refinement mode`` to ``mode 0 - global average and centering``

#. Optionally enable ``Rotational symmetry``, set centering iterations, and adjust masks/filters

#. Click :fa:`play` **Run**

#. Review the **Global averages** tab


Step 2. 3D classification
-------------------------

#. On the project Graph, open the block menu :fa:`ellipsis-v` and choose :fa:`edit` Edit

#. Set ``Refinement mode`` to ``mode 1 - classification`` and choose the class count

#. Click :fa:`play` **Run**

#. Inspect the **Classes** tab


Step 3. Selection and alignment of class averages
-------------------------------------------------

#. Edit the block; set ``Refinement mode`` to ``mode 2 - alignment of averages``

#. List classes with the reference first (for example ``5,1,3,4`` aligns 1, 3, and 4 to 5)

#. Click :fa:`play` **Run**

#. Review **Classes (aligned)**

.. note::

    Steps 1–3 benefit from threads — set ``Launch, Threads`` under :fa:`cogs` **Resources**. Each thread becomes one MPI rank. To go beyond a single machine, raise ``Launch, Nodes``: ``Threads`` is then the total core count across those nodes, and the ranks are started as a SLURM job step with ``srun --mpi=pmi2``.


Step 4. Alignment of sub-tomograms to reference
-----------------------------------------------

#. Edit the block; set ``Refinement mode`` to ``mode 3 - alignment to reference``

#. Set rotational/translational search plus masks/filters

#. Click :fa:`play` **Run**

.. note::

    This is the heaviest step; spread it across a SLURM cluster when you can.

You can also enable options such as aligning classes to an external reference or centering via center of mass when those controls appear on the form.


Step 5. Iterative refinement
----------------------------

#. Edit the block, raise ``Iteration number``, and repeat steps 2–4

``Iteration number`` is not capped. Each run writes a protocol snapshot of the settings used
under ``3DAVG/protocol/`` (``iteration_NNN_mode_M.toml``) and the XML that ``MPI_Classification``
consumes (``iteration_NNN_mode_M.exe.xml``).

Example schedule:

- **Iteration 1**: modes 0–3 (steps 1–4)
- **Iteration 2+**: modes 1–3 (steps 2–4)

Running modes manually the first few iterations usually produces better maps than fully automating every switch.
