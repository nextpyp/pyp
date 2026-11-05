======
Relion
======

``nextPYP`` wraps Relion's ab-initio, classification, and 3D refinement tools as first-class blocks
for both **single-particle** and **tomography** projects.
Use them when you want Relion's InitialModel / Class3D / Refine3D-style stages (and, for SPA,
CtfRefine and Bayesian polishing) inside a ``nextPYP`` project.

:bdg-secondary:`Relion CTF refinement` and :bdg-secondary:`Relion Bayesian polishing` are still marked **preview** in the UI.
The other Relion blocks on this page are in the regular catalog.
Parameters follow Relion's usual naming where possible, and GPU resources are used when appropriate.

Exact block labels (copy these in other docs):

* :bdg-secondary:`Relion 3D initial reference`
* :bdg-secondary:`Relion 3D classification`
* :bdg-secondary:`Relion refinement`
* :bdg-secondary:`Relion CTF refinement` (SPA only)
* :bdg-secondary:`Relion Bayesian polishing` (SPA only)
* :bdg-secondary:`Relion helical reconstruction` (SPA only; after 2D classes)
* :bdg-secondary:`3D Class Selection` (after Relion 3D classification, SPA and tomography)


When to use
-----------

* You already have particles in ``nextPYP`` (picking, 2D class selection, or a native reconstruction that Relion is allowed to consume).
* You want Relion ab-initio, classification, and/or high-resolution refinement without leaving the web UI.
* For tomography, you plan to continue into :doc:`Warp/M M-core refinement</guide/warp_mcore>` after :bdg-secondary:`Relion refinement` outputs are ready.


Typical paths
-------------

.. md-tab-set::

  .. md-tab-item:: Tomography

    A common sequence (see also the integrated EMPIAR-10491 workflow shipped with ``nextPYP``) is:

    1. :bdg-secondary:`Tomography (from Raw Data)` → :bdg-secondary:`Pre-processing` → :bdg-secondary:`Particle picking`
    2. :bdg-secondary:`Calculate reconstruction` or :bdg-secondary:`3D refinement`
    3. :bdg-secondary:`Relion 3D initial reference`
    4. :bdg-secondary:`Relion refinement` (optionally :bdg-secondary:`Relion 3D classification` on the Relion particles path)
    5. Optionally :bdg-secondary:`M-core refinement` (:doc:`/guide/warp_mcore`)

  .. md-tab-item:: Single-particle

    A common sequence after picking is:

    1. :bdg-secondary:`2D Classification` → :bdg-secondary:`Class Selection`
    2. :bdg-secondary:`Relion 3D initial reference` and/or :bdg-secondary:`Relion helical reconstruction`
    3. :bdg-secondary:`Relion refinement` (and optionally :bdg-secondary:`Relion 3D classification`)
    4. :bdg-secondary:`Relion CTF refinement` → :bdg-secondary:`Relion Bayesian polishing`

    Native :bdg-secondary:`Particle refinement`, :bdg-secondary:`Particle filtering`, and :bdg-secondary:`Movie refinement`
    **cannot** feed Relion or :bdg-secondary:`2D Classification`. Stay on the Relion / Class2D path, or stay on the native refinement path.


Relion 3D initial reference
---------------------------

.. nextpyp:: Ab-initio / InitialModel-style Relion stage
  :collapsible: open

  #. Click ``Particles`` on a compatible upstream block and choose :bdg-primary:`Relion 3D initial reference`

  #. Set particle geometry (``Particle radius (A)``, ``Symmetry``, and related fields) to match your sample

  #. Review Relion general, orientation, and computation tabs (iteration count, ``K``, healpix/offset search, thread pool, and so on)

  #. Configure :fa:`cogs` **Resources** for your cluster (Relion Refine3D-style jobs often need an odd MPI process count for gold-standard half-sets)

  #. Click :fa:`play` **Run**

  #. Open the :bdg-secondary:`Relion 3D initial reference` block to inspect maps and logs

On :bdg-secondary:`Relion 3D initial reference` and :bdg-secondary:`Relion refinement`, the reconstruction view includes **3D Orientation Distribution**. Rod color runs from blue (fewer particles) to red (more). :bdg-primary:`Hide axes` / :bdg-primary:`Show axes` toggles the reference frame (X red, Y green, Z blue), and :bdg-primary:`Hide colorbar` / :bdg-primary:`Show colorbar` toggles the scale. You can download the ``.bild`` file for ChimeraX.

:bdg-secondary:`Relion 3D classification` plots **Resolution**, **Particles per class**, **Assignment confidence**, and **Angular accuracy** across iterations instead of that distribution.


Relion 3D classification
---------------------------

.. nextpyp:: Class3D-style Relion stage (SPA and tomography)
  :collapsible: open

  #. Click ``Particles`` on a compatible Relion or native reconstruction block and choose :bdg-primary:`Relion 3D classification`

  #. Set ``K`` and related Relion classification options

  #. Click :fa:`play` **Run**

  #. Review class maps and occupancies on **View**

Tomography :bdg-secondary:`Relion 3D classification` follows the same upstream rules as :bdg-secondary:`Relion refinement`
(native :bdg-secondary:`Calculate reconstruction` / :bdg-secondary:`3D refinement`, or another Relion particles block).
It cannot feed :bdg-secondary:`M-core refinement`.


Relion refinement
-----------------

.. nextpyp:: Refine3D-style Relion stage (including multi-class and helical options)
  :collapsible: open

  #. Click ``Particles`` on :bdg-secondary:`Relion 3D initial reference` (or another compatible Relion particles output) and choose :bdg-primary:`Relion refinement`

  #. Confirm radius, symmetry, class count (``K``), and helical settings if you are processing filaments

  #. Adjust Relion search and computation settings as needed for your resolution target

  #. Click :fa:`play` **Run**

  #. Open the :bdg-secondary:`Relion refinement` block to review half-maps, metadata, and logs

.. tip::

  Relion refinement outputs are the intended upstream for :bdg-secondary:`M-core refinement`.
  :bdg-secondary:`Relion 3D initial reference` and :bdg-secondary:`Relion 3D classification` cannot connect directly to M-core.


Relion CTF refinement and Bayesian polishing (SPA)
----------------------------------------------------

These SPA preview blocks run only after Relion Refine3D-style products:

* :bdg-secondary:`Relion CTF refinement` — Relion CtfRefine
* :bdg-secondary:`Relion Bayesian polishing` — Relion Bayesian polishing

You can chain them after :bdg-secondary:`Relion refinement`, and from one into the other (or back).
They do not accept native nextPYP refinement particles.


Relion helical reconstruction (SPA)
------------------------------------

:bdg-secondary:`Relion helical reconstruction` is available only after :bdg-secondary:`2D Classification` or :bdg-secondary:`Class Selection`.
Use it when you want Relion's helical InitialModel2D-style reconstruction from selected 2D classes.
The :doc:`helical tutorial</tutorials/spa_relion_helical>` walks the full path: amyloid picking, helical extraction, two 2D classifications, this initial model, Class3D, Refine3D, Bayesian polishing, and CTF refinement.


Class Selection
---------------

The block label is :bdg-secondary:`Class Selection` in both single-particle and tomography projects (the Graph distinguishes them by context).

**Single-particle.** After :bdg-secondary:`2D Classification`, add :bdg-secondary:`Class Selection` to include or exclude 2D classes interactively.
Tiles show class and particle counts; you can invert the selection, restore the automatic selection, and use **Select only this class** on a class tile.
Optional bi-hierarchical clustering plots appear when the upstream job produced them.
Selected classes can feed another :bdg-secondary:`2D Classification`, Relion 3D blocks, or :bdg-secondary:`Relion helical reconstruction`.
You cannot nest Class Selection after Class Selection.

**Tomography.** After the legacy combined :bdg-secondary:`Sub-tomogram averaging (legacy)` block, :bdg-secondary:`Class Selection` subsets classes (including **Select only this class**) before reconstruction.
The current four STA blocks do class include/exclude on :bdg-secondary:`STA classification` itself — you do not add a separate Class Selection step there. See :doc:`/guide/subtomogramaveraging`.


3D class selection and re-extraction
-------------------------------------

:bdg-secondary:`3D Class Selection` sits after :bdg-secondary:`Relion 3D classification`.
Pick an iteration, then include or exclude classes. The block keeps the full particle rows (poses, offsets, class number, subset, optics) from that iteration's ``run_it*_data.star`` and writes them to ``relion/Select3D/particles.star``.
Run the block before a downstream :bdg-secondary:`Relion refinement`, another :bdg-secondary:`Relion 3D classification`, or a re-extraction. Saving a new selection marks the block stale until it is run again.

:bdg-secondary:`Particle Extraction` (SPA) and :bdg-secondary:`Particle Stack Extraction` (tomography) can also follow :bdg-secondary:`Relion refinement`, :bdg-secondary:`Relion 3D classification`, :bdg-secondary:`3D Class Selection`, and, for SPA, :bdg-secondary:`Relion CTF refinement`.
Re-extraction recenters coordinates on the refined origin by default (``Recenter on refined offsets``). SPA can add an extra ``Recenter X (pixels)``, ``Recenter Y (pixels)``, and ``Recenter Z (pixels)`` shift. Poses are kept, so the next refinement can start from them.

On tomography :bdg-secondary:`Relion refinement` and :bdg-secondary:`Relion 3D classification`, ``Shift map Z (particle pixels)`` moves the reconstructed density along Z, and ``Keep solvent mask fixed?`` leaves the mask where it was. ``Prior width on tilt angle (degrees)`` and ``Prior width on psi angle (degrees)`` (on **Auto-sampling** for refinement, and on **Sampling** for classification) follow membrane normals from filaments, spheres, or manifolds. A negative value turns the prior off. ``Keep angular priors fixed?`` keeps the starting prior centers.
A SPA extraction can then feed :bdg-secondary:`2D Classification` or Relion 3D initial reference, classification, or refinement.


Connection rules
----------------

.. list-table::
  :header-rows: 1
  :widths: 40 40 20

  * - From
    - To
    - Allowed?
  * - Native :bdg-secondary:`Calculate reconstruction` / :bdg-secondary:`3D refinement`
    - Tomography :bdg-secondary:`Relion refinement` / :bdg-secondary:`Relion 3D classification`
    - Yes
  * - :bdg-secondary:`Relion 3D initial reference` / :bdg-secondary:`Relion refinement` / :bdg-secondary:`Relion 3D classification`
    - Tomography :bdg-secondary:`Relion refinement` / :bdg-secondary:`Relion 3D classification`
    - Yes
  * - :bdg-secondary:`Relion refinement`
    - :bdg-secondary:`M-core refinement` (tomo) or SPA :bdg-secondary:`Relion CTF refinement` / :bdg-secondary:`Relion Bayesian polishing`
    - Yes
  * - :bdg-secondary:`Relion 3D initial reference` or :bdg-secondary:`Relion 3D classification`
    - :bdg-secondary:`M-core refinement`
    - No
  * - Native SPA :bdg-secondary:`Particle refinement` / :bdg-secondary:`Particle filtering` / :bdg-secondary:`Movie refinement`
    - :bdg-secondary:`2D Classification`, :bdg-secondary:`Class Selection`, or Relion
    - No
  * - :bdg-secondary:`Sub-tomogram averaging (legacy)`
    - Relion
    - No
  * - :bdg-secondary:`Relion 3D classification`
    - :bdg-secondary:`3D Class Selection`
    - Yes
  * - :bdg-secondary:`3D Class Selection`
    - :bdg-secondary:`Relion refinement`, :bdg-secondary:`Relion 3D classification`, or re-extraction
    - Yes
  * - :bdg-secondary:`Relion refinement` / :bdg-secondary:`Relion 3D classification` / :bdg-secondary:`3D Class Selection` / SPA :bdg-secondary:`Relion CTF refinement`
    - :bdg-secondary:`Particle Extraction` or :bdg-secondary:`Particle Stack Extraction`
    - Yes
  * - :bdg-secondary:`2D Classification` / :bdg-secondary:`Class Selection` / Relion 3D blocks / :bdg-secondary:`Relion helical reconstruction` / :bdg-secondary:`M-core refinement`
    - :bdg-secondary:`Map operations`
    - Yes


Map operations
--------------

:bdg-secondary:`Map operations` runs one ``relion_image_handler`` call on a map, an ``.mrcs`` stack, or a STAR file.
It can follow :bdg-secondary:`2D Classification`, :bdg-secondary:`Class Selection`, :bdg-secondary:`Relion helical reconstruction`, Relion 3D initial reference, classification, or refinement, and tomography :bdg-secondary:`M-core refinement`.

On the **Map operations** tab, ``Input file`` defaults to ``auto``, which uses the latest map from the upstream block. ``Class number`` picks which class that name refers to.
Leave an operation at its identity default (for example ``Multiply by constant`` at 1) and it is not passed to Relion.
The operations include multiply, divide, add, and subtract, either by a constant or by another image, plus ``Threshold above`` / ``Threshold below``, ``Fourier filter``, ``B-factor``, ``Low-pass (A)``, ``High-pass (A)``, and ``Laplacian of Gaussian``. Other fields cover flips, shifts, symmetry, and ``Write float16``.

Reference maps and masks elsewhere on a Relion form open **Choose a map** or **Choose a mask**.
The dialog has **File system**, **Upload**, and **EMDB**.
On **EMDB**, search by ``Author`` and ``Description``, or type a code such as ``EMD-12345`` and click :bdg-primary:`Look up`.
Choose a destination folder and click :bdg-primary:`Download`. The form stores the ``.mrc`` path that download writes. A mask download uses a mask deposited with that entry.


Importing Relion projects
-------------------------

To bring an existing Relion 4/5 project into ``nextPYP``, use :bdg-secondary:`Single Particle (from Star)` or :bdg-secondary:`Tomography (from Star)` as described in :doc:`/guide/import_export`.


Tips
----

* Prefer walking the blocks one at a time the first time you try Relion inside ``nextPYP``, so logs and resource settings stay easy to interpret.
* Keep symmetry, particle diameter, and pixel size consistent across native pre-processing, Relion, and M-core stages.
* ``Resources`` takes ``Threads`` as the total core count and ``Nodes`` as SLURM ``--nodes``; MPI ranks are derived as ``floor((Threads / Nodes) / Computation J)``, forced odd and at least 3 for gold-standard refinement.
* On a single node Open MPI forks the ranks itself. Across several nodes each rank is started as a SLURM task by ``srun --mpi=pmi2``, which requires a container whose Open MPI was built with SLURM's PMI2 client; a job that asks for more than one node without it fails with a message saying so. SLURM reserves one task per node holding that node's whole core count, and the ranks are then created as a job step inside that reservation.
* For a full SPA-style walkthrough of the rest of the UI, see the :doc:`single-particle tutorial</tutorials/spa_empiar_10025>`; for tomography pre-processing, see :doc:`/tutorials/tomo_empiar_10164`.
