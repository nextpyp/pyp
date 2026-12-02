=====================
SciLifeLab workshop
=====================

One-day practical on the ``nextPYP`` tomography pipeline, part of the *CryoET & Subtomogram Averaging* workshop at SciLifeLab, Solna (2–4 December 2026).

.. toctree::
   :hidden:
   :maxdepth: 1

   Session 1<stockholm2026_s1>
   Session 2<stockholm2026_s2>
   Session 3<stockholm2026_s3>
   Session 4<stockholm2026_s4>
   After the workshop<stockholm2026_after>

.. tip::

  **Split your browser window:** ``nextPYP`` on one side, these instructions on the other.

How the day works
=================

* **Work at your own pace.** Each session starts with a short explanation. After that, follow the steps on these pages. If you finish early, try the *stretch goals*.

* **Working in pairs.** One of you creates the project and shares it, so you can each open it on your own screen.

  #. On the **Projects** page, open the project's :fa:`ellipsis-v` menu and choose **Sharing**.
  #. In **Project sharing**, choose your partner's account, click :bdg-primary:`Add`, then :bdg-primary:`Ok`.
  #. Your partner opens the **Projects** page, chooses **Shared Projects**, and opens the project. They follow it on their own screen; the person who created the project runs the jobs.

* **Each step explains itself.** Values you set are listed in a **parameter table** with the reason for the value and how to choose it for your own data. Values marked :bdg-danger:`critical` are the ones to pay attention to; :bdg-success:`forgiving` ones can usually stay at their default.

* **Adding blocks.** Click a block's output (for example ``Tomograms``) to open the menu of blocks and workflows that can use it. Type in the search box at the top to find one by name in every tab at once.

* **Checkpoints are for catching up.** If a job failed or you fell behind, click :bdg-primary:`Import Blocks` and choose **Archive** (the results are included), or import that stage's workflow and run it yourself. The same archive files can be imported into another nextPYP instance.

* **Asking for help:** raise your hand.

Datasets
========

Small subsets of the following EMPIAR entries are pre-loaded on the workshop instance:

#. T20S proteasome (`EMPIAR-10025 <https://www.ebi.ac.uk/empiar/EMPIAR-10025/>`_): single-particle on-the-fly demo
#. Immature Gag protein from HIV-1 virus-like particles (`EMPIAR-10164 <https://www.ebi.ac.uk/empiar/EMPIAR-10164/>`_): pre-processing, filtering, geometry-based picking, and high-resolution refinement
#. 80S ribosomes in plasma FIB lamellae of HeLa cells (`EMPIAR-11306 <https://www.ebi.ac.uk/empiar/EMPIAR-11306/>`_): size-based particle picking from a session
#. Spike protein from SARS-CoV-2 virions (`EMPIAR-10453 <https://www.ebi.ac.uk/empiar/EMPIAR-10453/>`_): denoising, segmentation, and MiLoPYP-2

Schedule
========

.. list-table::
  :header-rows: 1
  :widths: 20 80

  * - Time
    - Session
  * - 9:10–10:00
    - Introduction to tomography and overview of ``nextPYP`` (lecture)
  * - 10:00–10:30
    - :doc:`Session 1 </workshops/stockholm2026_s1>`: On-the-fly data processing (demo)
  * - 11:00–12:30
    - :doc:`Session 2 </workshops/stockholm2026_s2>`: Pre-processing and particle picking
  * - 13:30–15:30
    - :doc:`Session 3 </workshops/stockholm2026_s3>`: Molecular pattern mining and sub-tomogram averaging
  * - 16:00–17:30
    - :doc:`Session 4 </workshops/stockholm2026_s4>`: High-resolution refinement
  * - 17:30–17:50
    - Q&A and feedback. Then: :doc:`after the workshop </workshops/stockholm2026_after>`

.. grid:: 1 2 2 2
   :gutter: 3
   :class-container: nextpyp-cards

   .. grid-item-card:: Session 1
      :link: /workshops/stockholm2026_s1
      :link-type: doc

      On-the-fly processing of single-particle and tomography data (demo).

   .. grid-item-card:: Session 2
      :link: /workshops/stockholm2026_s2
      :link-type: doc

      Import, pre-processing, filtering, particle picking, denoising and segmentation.

   .. grid-item-card:: Session 3
      :link: /workshops/stockholm2026_s3
      :link-type: doc

      Membrane-aware pattern mining with MiLoPYP-2 and sub-tomogram averaging.

   .. grid-item-card:: Session 4
      :link: /workshops/stockholm2026_s4
      :link-type: doc

      Constrained single-particle tomography to a 3.7 Å map of HIV-1 Gag.

   .. grid-item-card:: After the workshop
      :link: /workshops/stockholm2026_after
      :link-type: doc

      Using ``nextPYP`` on your own data.
