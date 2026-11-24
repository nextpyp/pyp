=====================
SciLifeLab workshop
=====================

One-day practical on the ``nextPYP`` tomography pipeline, part of the *CryoET & Subtomogram Averaging* workshop at SciLifeLab, Solna (2–4 December 2026).

.. tip::

  **Split your browser window:** ``nextPYP`` on one side, these instructions on the other. Every value you need to type has a copy button.

How the day works
=================

* **Work at your own pace.** Each session starts with a short explanation on the projector. After that, follow the steps on these pages. If you finish early, try the *stretch goals*.

* **Pairs are optional.** Each participant has a personal account, so you can work together on one screen and still keep your own project afterwards.

* **Each step explains itself.** Values you set are listed in a **parameter table** with the reason for the value and how to choose it for your own data. Values marked :bdg-danger:`critical` are the ones to pay attention to; :bdg-success:`forgiving` ones can usually stay at their default.

* **You can always catch up.** Each session has a **checkpoint**. If a job failed or you fell behind, clone the pre-computed project for that checkpoint and keep going.

* **Asking for help:** raise your hand or put a sticky note on your laptop.

Logging in
==========

You will receive a one-time link to set your password. Please do this **before** the workshop starts.

.. TODO: instance URL, login instructions, and how long accounts stay active.

Datasets
========

Small subsets of the following EMPIAR entries are pre-loaded on the workshop instance:

#. Immature Gag protein from HIV-1 virus-like particles (`EMPIAR-10164 <https://www.ebi.ac.uk/empiar/EMPIAR-10164/>`_): pre-processing, geometry-based picking, and high-resolution refinement
#. Spike protein from SARS-CoV-2 virions (`EMPIAR-10453 <https://www.ebi.ac.uk/empiar/EMPIAR-10453/>`_): filtering, denoising, segmentation, and MiLoPYP-2
#. HeLa cell lamellae milled with an argon plasma FIB (`EMPIAR-11306 <https://www.ebi.ac.uk/empiar/EMPIAR-11306/>`_): size-based particle picking from a session
#. Apoferritin (`EMPIAR-10025 <https://www.ebi.ac.uk/empiar/EMPIAR-10025/>`_): single-particle on-the-fly demo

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
    - :doc:`Session 4 </workshops/stockholm2026_s4>`: High-resolution reconstruction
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

      Constrained single-particle tomography to a ~4 Å map of HIV-1 Gag.

   .. grid-item-card:: After the workshop
      :link: /workshops/stockholm2026_after
      :link-type: doc

      Using ``nextPYP`` on your own data.

.. toctree::
   :hidden:
   :maxdepth: 1

   Session 1<stockholm2026_s1>
   Session 2<stockholm2026_s2>
   Session 3<stockholm2026_s3>
   Session 4<stockholm2026_s4>
   After the workshop<stockholm2026_after>
