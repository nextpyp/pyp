==========
What's new
==========

v0.7.4
------

.. nextpyp:: Released TBA
   :collapsible: open

   :fa:`star` **New features**

   - Search the parameters of a block from its form. A word that looks like a parameter id matches that id.

   - File arguments that ``pyp`` fills from the parent block offer **Use the parent's output (auto)** in the picker. The value is stored as ``auto`` and shown as **Parent's output (auto)**.

   - Search and download maps and masks from the EMDB.

   - New ``template-search (WarpTools)`` detection method for 3D particle picking. It runs the WarpTools CTF-aware template matching on the ``nextPYP`` tilt-series alignments and CTF, and keeps the matched orientations.

   - New :bdg-secondary:`MissAlign (train)` and :bdg-secondary:`MissAlign (infer)` blocks to detect and correct tilt-series misalignment. Training shows loss curves that refresh while the job runs, and the inference block can follow the training block. A new **Alignment** tab shows per-tilt alignment and CTF data.

   - Cryo-ET denoising, segmentation, and particle picking using pre-trained easymode models, including the new :bdg-secondary:`Particle picking (easymode)` block, selection of the model version for each feature, and user-provided model files. The segmentation block is now called :bdg-secondary:`Segmentation (pre-trained models)`. Denoising and segmentation can run in parallel with particle detection.

   - Cancel a single job in a run, together with the jobs downstream of it, while the other jobs keep running.

   - Sessions add a gain check, frame grouping, a choice of cluster template, grouped tabs, and better parsing of mdoc files into microscope parameters (including the number of tilts per series).

   - New 3D viewer for maps. Refinement and reconstruction blocks also show class resolution, particle counts, and accuracy, plus a 3D orientation distribution with reference axes.

   - New :bdg-secondary:`3D Class Selection` blocks for single-particle and tomography projects. They keep particles from selected Relion 3D classes.

   - **Scatter** tab in pre-processing blocks for plotting micrographs and tilt-series and filtering them with a lasso.

   - Shift particle coordinates, references, and masks along Z in Relion. Refinement can also follow membrane normals using tilt and psi angular priors, including a psi angular width.

   - Recenter particles in X, Y, and Z during particle extraction.

   - Export, import, and clone projects, blocks, and selections, with progress shown until the transfer finishes.

   - Write Markdown notes on a block and export them as PDF.

   - New :bdg-secondary:`Map operations` and :bdg-secondary:`Stack operations` blocks. They run ``relion_image_handler`` on one map or on an ``.mrcs`` / STAR stack (multiply, threshold, filter, and related operations) for single-particle and tomography projects. Map operations can follow 2D classification, class selection, or helical refinement.

   - New :bdg-secondary:`Helix toolbox` block to impose helical symmetry on a map or search locally for helical rise and twist, with helix reprojections shown in the refinement view.

   - Session gallery of 2D classes, with class selection and image handling for FREALIGN and cisTEM class averages.

   - Per-series logs when jobs are bundled, with a selector for the micrograph or tilt-series.

   - New single-particle :bdg-secondary:`Particle Extraction` block (one job per micrograph). It writes Relion STAR files and can feed 2D classification. With the VDAM optimizer, :bdg-secondary:`2D Classification` can split the particles and run one classification job per subset.

   - New tomography :bdg-secondary:`Particle Stack Extraction` and :bdg-secondary:`Sub-volume Extraction` blocks (one job per tilt-series). Particle stacks feed Relion directly. Older workflows that connected picking straight to 2D classification gain a particle extraction block.

   - Resume a Relion block from a finished iteration with **Continue from here** (an optimiser STAR file in that block's ``relion`` folder). An empty value starts a new run.

   - Select filaments from the bi-hierarchical dendrogram in :bdg-secondary:`Class Selection` (**Select filaments by dendrogram**) and write subset STAR files for the chosen branches.

   - Assign initial particle orientations during tomography picking (Fulltilt, size-based, 3D neural-network, closed-surface, and MiLoPYP): parallel to the z-axis, random, radial on a virion, or from 3D segmentations. Segmentations can use the vector to the nearest surface point, and in-plane rotations can be randomized.

   - Split sub-tomogram averaging into four STA blocks (:bdg-secondary:`STA centering`, :bdg-secondary:`STA classification`, :bdg-secondary:`STA refinement`, :bdg-secondary:`STA alignment`). See :doc:`/guide/subtomogramaveraging`.

   - New :bdg-secondary:`Class Selection` block for choosing classes after sub-tomogram averaging classification (including after the legacy STA block), with **Select only this class**. The same display name is used after SPA :bdg-secondary:`2D Classification`.

   - Add option to control saving of intermediate frame averages to optimize storage usage (off by default).

   - Support recursive raw-data import using ``**`` in Location paths (e.g. ``/data/project/**/*.eer``). Duplicate file names are assigned unique suffixes using the same logic as multi-source imports.

   - Support multiple source data paths (and corresponding gain references) when importing raw data.

   - Tomography :bdg-primary:`Raw Data` import: **Grouping** tab for ``No movie frames``, filename annotation / tilt scheme, and optional mdoc-based movie metadata; **Microscope parameters** can apply values parsed from mdoc headers.

   - New Relion-based blocks for ab-initio reconstruction, 3D refinement, and 3D classification (SPA and STA), including multi-class (K>1) refinement and helical processing. Exposed parameters now match Relion's GUI, and GPU resources are used when appropriate. SPA also adds :bdg-secondary:`Relion CTF refinement` and :bdg-secondary:`Relion Bayesian polishing`.

   - New Warp/M refinement pipeline and MCore blocks for Relion/Warp/M workflows.

   - :bdg-secondary:`M-core refinement` for single-particle projects, after the SPA :bdg-secondary:`Relion refinement` block. ``nextPYP`` builds the Warp frame-series state that M needs from its own motion correction and CTF, so movies do not have to be pre-processed again in Warp. Frame-series refinement supports image warp, particle poses, magnification, doming, and the CTF options. See :doc:`/guide/warp_mcore`.

   - Split single-particle pre-processing into dedicated blocks for pure pre-processing, denoising, segmentation, and particle picking.

   - Single-particle micrograph denoising (training and evaluation) using Topaz.

   - Amyloid/filament particle picking using Relion's amyloid detection tools.

   - New tomography particle-picking block using Fulltilt, with same- and cross-instance inference and CPU/GPU support.

   - New CSP2 refinement pipeline with parameters to select and control CSP version and modes.

   - Save and edit custom workflows from selected blocks, organized by type. Toolbar :bdg-primary:`Import Workflow` lists standalone templates; output-port **Workflows** lists attachable templates. Manage user templates from **Your Account** → **My Workflows**.

   - Per-user **Alarms** on **Your Account**: Slack, Teams, Discord, and email notifications for project runs, session daemons, transfers, and filesystem low space. See :doc:`/guide/alarms`. Administrators set ``web.sendmail`` for email delivery, optional ``[[web.filesystem]]`` low-space thresholds, and ``web.publicUrl`` when alarm links should use a browser-facing origin instead of ``web.webhost``.

   - Integrated Block view combining parameters, results, and logs in one place (with similar updates to Projects and Sessions).

   - Side panels for running jobs and sessions, with status chips and improved job navigation.

   - Star projects and a zoom minimap to facilitate project navigation.

   - Admin tools to edit cluster templates and filter users by permissions and groups.

   - Run multi-node jobs over SLURM using MPI (OpenMPI is now built from source in the container to enable PMI2/PMIx support).

   - New Relion-based 2D classification blocks for single-particle data, including an interactive interface to select 2D classes with class and particle counts, selection inversion, and optional bi-hierarchical clustering plots.

   - Interactive tools in data import blocks to determine the correct gain reference parameters, including 1D average profiles, difference images, and additional diagnostic outputs produced by ``pypgain``.

   - Redesigned Logs panel with split views, search, merged Stream and Full output tabs, navigation between warnings and errors using minimaps, a verbosity selector, and live streaming of output and progress bars for every element of a job array.

   - Interactive selection of clusters in the MiLoPYP (eval) block, with clusters shown in their own tab.

   - New controls for manual tilt exclusion, including a navigation bar, options to ignore or select tilts before or after the current image, and options to apply selections across all tilt-series by index or tilt-angle.

   - Find-block search to locate and zoom the project graph onto a block by name or number, with animation when focusing on blocks.

   - Two-step tomogram loading, where the middle slice is displayed immediately while the rest of the tomogram is downloaded in the background.

   - New import blocks for particles from existing ``nextPYP`` projects, which read from particle-picking blocks (and legacy pre-processing blocks) and feed refinement directly. The existing :bdg-primary:`From nextPYP` blocks now import pre-processing results only, and output micrographs/tilt-series.

   - Support cluster templates specific to each job component.

   - Highlight blocks that are missing required parameters in red across the Graph, List, and Gallery project views.

   :fa:`download` **Installation and upgrades**

   - Ship ``pyp``'s code beside the container. ``pyp.sources`` names that code and is bound part by part, including for file previews. When ``config.toml`` names no folder, the launcher uses the ``pyp-code`` folder next to the container, and a folder that is not there is skipped. A change to that code does not rebuild the container. Each release builds the command-line launcher and puts the code in place the first time the new program runs.

   - ``nextpyp prune`` removes every old container when no job is running.

   - On startup, launch runs that were left waiting in the database, one project at a time, so a run saved just before a restart does not need another **Run**. Wait for a missing container only, and skip this resume while maintenance mode is on.

   - The installer was rebuilt around one ``nextpyp`` program. ``./install`` and ``./install-cli`` are now short scripts that check that program and run it; every file of a release is verified against the signed manifest before it is used, with no ``gpg`` needed on the host. Each release is kept whole under ``releases/`` and ``current`` points at the one in use, so an upgrade or rollback is one switch, and ``nextpyp recover`` finishes or undoes one that was interrupted. See :doc:`/start/install`, :doc:`/start/upgrade` and :doc:`/start/security`.

   - The setup questions check each answer as you give it and ask again when it cannot work. A command-line install reports every wrong setting in one run, before it changes anything. An install that stopped partway continues when ``./install`` is run again.

   - ``./uninstall`` removes the program and leaves your data, and a later ``./install`` in the same directory adopts it; ``--purge`` deletes the data after asking. ``nextpyp doctor`` only reports and never changes an install.

   - ``nextpyp upgrade`` downloads the new version while the website stays up, checks it, then swaps it in. A failed check restores the previous files. ``nextpyp rollback`` restores the previous version, and ``--with-db`` also restores the database snapshot. See :doc:`/start/upgrade`.

   - A job keeps the container it started with. ``nextpyp maintenance on`` pauses new jobs. ``nextpyp prune --when-idle`` removes the previous container after the jobs that still use it have finished.

   - ``nextpyp restart`` runs ``nextpyp check`` before it stops the website. ``nextpyp doctor``, ``nextpyp doctor --smoke``, ``nextpyp logs``, ``nextpyp support-bundle``, ``nextpyp backup-db``, ``nextpyp config diff``, and ``nextpyp fetch-status`` are on :doc:`/start/operate`.

   - A finished install records the version in ``installed.toml`` and the choices already made in ``install.env``. Running ``./install`` again tells you to use ``nextpyp upgrade``. ``./install --check`` prints the installer SHA-256. The release-key check, what runs as root, and the support bundle are on :doc:`/start/security`.

   - The command-line tools are also published on PyPI as ``nextpyp-cli``. After ``pip install nextpyp-cli``, ``pyp-setup`` downloads and checks the compute container of that version and writes ``config.toml``. See :doc:`/cli/installation`.

   - When the install owner is not the website's account, or the installer runs under ``sudo`` or a strict ``umask``, each change is now made as the account that owns it, so files such as ``config.toml`` stay readable by the website. ``nextpyp logs``, ``nextpyp doctor``, and the support bundle say when access was denied instead of reporting a missing file or a passed check. A failed SLURM key setup stops the install. The hourly prune timer is on by default for system installs (``PYP_PRUNE_TIMER=false`` turns it off).

   - The check that the website's account can reach its folders now asks the system as that account, instead of requiring ``chmod o+x`` on the shared folder and every parent. Lab folders closed to other accounts (mode ``770``), access-control lists, and file servers with their own rules pass when the account does get through, and the message names the directory that stops it and the ways to let it in.

   - ``nextpyp start`` refuses to start when another program has the website's port or MongoDB's port, and says which. It warns when a database file belongs to another account, the cause of MongoDB's ``Operation not permitted``. When systemd fails a start, the installer and ``nextpyp start`` show the service's last log lines. Apptainer's user-namespace failures are explained with the fix.

   - ``nextpyp upgrade`` has the new version read the existing ``config.toml`` before it stops the website, and stops there when it cannot. ``./install`` adds ``web.localDir``, ``web.sharedDir`` or ``web.sharedExecDir`` to an existing ``config.toml`` that lacks one, and creates the home directory of a service account it has just created.

   - ``./install-cli`` writes ``PYP_BINDS`` and ``PYP_SLURM_HOST`` into the first ``config.toml``, and the file says what each one is for when it is not set.

   :fa:`plus-square` **Improvements**

   - Show why **Run** is off in the Parameters footer and in the **Run** button's title. Required rows stay listed under **Non-default only**, and the required badge follows each condition. **Run** stays off when a tomography Relion refinement or 3D classification has no reference map, a tomography import finds no tilt-series, or Particle picking (train or eval) has no list or model.

   - Show a red banner on a failed block with the failing step, its last error line, and **View log**. Read those logs once per page load.

   - Show a lost server connection in a banner under the header, with **Reconnect**. When single sign-on has expired, show one message with **Reload** and stop reconnecting. Only the Shibboleth page counts as an expired sign-in.

   - Ask before stopping a running block, run, or session job, naming it and how long it has run, and before **Reset** restores every parameter. A second **Stop** on a run that is already stopping does not ask again.

   - Refuse another run of a block that is already waiting or running, leave it out of a run of several blocks, and show it as waiting as soon as **Run** returns.

   - Open a file picker in the data folder, the Relion project folder, the parent block's folder, or the folder last chosen for that field. **Choose Folder** takes the folder on screen and stays off while that folder loads. A link to a file in the folder shown can be chosen on the first click.

   - Place a new block in open space, select it, and centre it at a readable zoom. Place a copy of one block below the original.

   - **Import Blocks** lists only bundle archives, or only folders, and hides the staging folders an export leaves behind. An import that creates a project counts against ``web.maxProjectsPerUser``. Reading a block's records for an export or a copy uses the indexes, so a large database is not scanned once per block.

   - Keep later transfers and run starts going after one background task fails, and keep polling a transfer after a failed read.

   - List finished and failed runs in the Jobs panel by default, and take a run's state from all of its cluster jobs. A retried split or merge replaces the failed attempt. An ended array job is succeeded when every element succeeded. A job SLURM killed is failed, and a stopped SLURM job is canceled.

   - Show a live search-size line on Reference-based refinement and Relion 3D classification. On Particle filtering, show a tilt-series score plot when there is no reconstruction score plot, and show how many particles were kept.

   - Offer :bdg-secondary:`Class Selection` after STA classification, and leave the legacy sub-tomogram averaging block out of **Continue with**. :bdg-secondary:`STA refinement` and MRA do not feed Class Selection. Say on :bdg-primary:`From nextPYP` that the import leaves particles out. Show **From mdoc files** on the single-particle import, and switch **Movie metadata** to mdoc when an mdoc location is set. Reload a data import block when its run finishes.

   - Open resizable image panels at a medium size unless one was chosen, and wrap the block-page bar onto a second row on a narrow window. Match a pattern such as ``*.tar|*.tar.bz2`` against the whole file name.

   - Leave transfer-speed outliers out of the average, record no speed for a file that arrives already complete, and measure a streamed batch once.

   - Start a new block at the default Split threads and memory, without copying its parent's GPU request. The default is 3 threads, so frame alignment gets 12 GB. When frame alignment or Relion polishing runs out of memory, the message points at the Split memory field.

   - Run :bdg-primary:`From nextPYP` imports, tomography and single-particle, with that block's own Resources, and show Split and Merge on those blocks.

   - Give M the dose per frame, and warn that the value is approximate when frames are grouped or cropped. Write frame-series grid movement with the sign Warp expects, and put Warp's libraries first for MTools, MCore, EstimateWeights, and Noise2Map.

   - Read a tilt stack's angles from its mdoc when it has no ``.rawtlt``, and copy ``.rawtlt`` and ``.order`` with the stacks in a session. Find an mdoc named ``<series>.mrc.mdoc``. The single-particle import can take an mdoc location.

   - Re-align movies when a new EER grouping does not match the saved frame alignments. Name the movie the pre-processing daemon is waiting for, and log a movie that is still transferring at debug level.

   - Wait up to 15 minutes for a SLURM submission. Retry a call to the website only when the connection never completed, so a slow reply is not submitted again.

   - Run :bdg-secondary:`cryoDRGN` on the stacks from :bdg-secondary:`Particle Extraction`, including the poses of a native refinement. Run :bdg-secondary:`tomoDRGN` on the stacks from :bdg-secondary:`Particle Stack Extraction`: float32, one section per tilt, coordinates in pixels. A RELION 5 particles STAR is staged as an optimisation set.

   - Take the picking trainer from the block itself, and turn MiLoPYP cluster ids into 0-based labels for particle picking (train). Run Topaz from its own environment. Run single-particle :bdg-secondary:`Denoising (train)` as a training job with or without a GPU. Require the MemBrain-seg model wherever that segmentation runs, and require a particle radius for particle picking.

   - Let the first :bdg-secondary:`M-core refinement` block refine once its setup check passes, and keep **Estimate weights** off there. Link each movie beside its XML before single-particle M, and link Warp's dummy tilt-series into Relion refinement from any ancestor.

   - Pass **Refine Phi**, **Theta**, and **Psi** through to Refine3D under those names. Refine without a mask, and say so, when **auto** does not resolve to a shape mask. Give Relion 3D children the particles chosen in :bdg-secondary:`Class Selection`.

   - Require an empty model, STAR, or mask input to be filled, and bound the number of ab-initio iterations. Leave the Helix toolbox **Operation** optional: **Impose helical symmetry** is a real choice. Hide **Skip gold fiducials** on 3D refinement and 3D classification, and hide **Skip gold fiducials** and **Invert CTF handedness** on a Calculate reconstruction that imports a ``*.bz2``.

   - On the Relion GPU switch, say that the job asks Slurm for a GPU and the cluster template routes it to a GPU partition, so the template changes only to choose a GPU model.

   - Export a native refinement's parameter file to a Relion tomography STAR and crop the stacks from the raw tilt-series at the extraction binning. An imported or copied Relion block can feed the blocks after it.

   - Read an IMOD model in one pass, so a 200,000-point ``.spk`` finishes in seconds, and cap ``point2model`` at 1000 points per contour. The points stay in the same order.

   - Skip a surface-picking tilt-series with no position inside the equatorial band, replace its old ``.spk`` before picking again, and fail the block when no tilt-series has surface particles.

   - With **Global weights** on, keep the **External weights** file the user chose. The computed weights file stays out of that field and is cleared at the start of the CSP split, so a file inherited from a parent is not reused.

   - Train IsoNet2 in float32 for a single map when network or Wiener CTF meets a sub-volume size that is not a power of two. Give Noise2Map the half-map's pixel size, skip spectrum flattening when Nyquist is 10 Å or coarser, and stop the job when Noise2Map fails.

   - Keep mode-0 centers and centered class membership through sub-tomogram averaging restarts, and keep the full fitted poses when a search continues. Publish a tomography map when no resolution was estimated. Show the STA resource controls, and refuse an allocation that is too small.

   - After a failed first 2D classification, return to the ``class2d`` folder, retry once, and then wait for **Clear**, **Restart**, or **Stop**. A pass with no particles yet still reaches those checks, and an empty particle list is never classified. Tomography class averages use an amplitude contrast of 1.0, so they keep their signal. A failed Refine2D split, or class averages that collapse, is reported directly.

   - When a tomography session asks for virion detection, detect virions and skip size-based picking.

   - Post-process with the half-maps' own pixel size before CTF refinement and polishing.

   - Group entries in the block menu by processing stage.

   - MiLoPYP blocks accept **auto** for their training patches, coordinates, and model checkpoint, and read them from the upstream block. MiLoPYP (eval) can skip the slow 3D tomogram visualizations and reads cluster counts from its output files.

   - When saving a workflow that contains paths, choose whether to keep each path or ask for it when the workflow is imported.

   - Relion ab-initio uses a coarse-to-fine search to align the map to its symmetry axes. Map flips can be combined and are applied after processing.

   - Validate tomography refinement results, masks, and M inputs before continuing; recover an interrupted M setup from verified inputs; and publish tomography masks together with their masked maps.

   - Keep requested orientations, surface normals, and extraction CTF handedness through tomography picking, import, extraction, and Warp/M preparation. Map displays and M defaults inherit the extraction diameter.

   - Show outliers in the filter table, report the total number of files in data import blocks without a 5,000-file cap, and list queued jobs in the Jobs panel.

   - Limit log output streamed from cluster jobs so large logs do not overwhelm the browser, and smooth tomogram sprite and particle-marker rendering.

   - Relion Blush runs on older GPUs through a separate legacy CUDA environment.

   - Remove the ``slurm_warp_account`` and ``warp_queue`` parameters. Warp/M jobs use ``slurm_account`` and the standard GPU queue.

   - Make ``nextpyp upgrade``, ``nextpyp prune``, and container fetching more robust: lock concurrent container downloads, reuse staged and legacy containers whose checksums match, recover from verification interrupted by a crash, color-code ``nextpyp doctor`` output, and fix permission issues with root-squashed file systems.

   - Accelerate contamination-mask dilation in size-based tomography picking with a KD-tree (on by default), and optionally export picked coordinates in IMOD format (``sva/*.spk``).

   - Run IsoNet2 on CUDA 12.8 so it supports NVIDIA Blackwell GPUs, and keep a separate IsoNet2 environment for Volta GPUs. **auto** for the evaluation model uses the latest checkpoint from the upstream training block.

   - M-core refinement passes Relion point-group symmetry into species creation, builds a species mask only when **Auto mask** is on (off by default), and converts Relion 5 centered Ångstrom coordinates into the pixel positions MTools expects. Masks can come from Relion or M references or from a masking block; published masks appear in the 3D viewer. Masking also supports an M-style option, and the cosine-edge width is applied to the mask itself.

   - Tomography :bdg-secondary:`Particle Stack Extraction` with Warp export takes a required particle diameter and uses the Warp/M **Processes per GPU** resource setting when launching ``ts_export_particles``.

   - Support AMD GPUs with ROCm alongside NVIDIA CUDA, and refuse CUDA-only tools on AMD systems. Relion in the container builds with portable ``-mavx2`` / ``-mfma`` flags instead of deprecated Intel-only options.

   - Show container download and verification progress in the website before jobs can run, and add ``nextpyp latest`` to print the newest published version.

   - Add a **Display name** column to Admin → Users. Show the live cluster queue on **Your Account** → **Cluster Queue** and on the Admin **Slurm** tab.

   - Paginate Table views of micrographs and tilt-series, with page controls and a jump to a row.

   - Annotate signed tilt angles wrapped in brackets or parentheses (for example ``Position_1_002[-7.00]_EER.eer``) as ``[ANGLE]`` or ``(ANGLE)`` in filename patterns.

   - Relion 3D initial reference, Relion refinement, Relion 3D classification, Relion helical reconstruction, M-core refinement, and Fulltilt (eval) are standard blocks.

   - Show **Nodes** on Relion jobs that can use more than one node. 2D classification uses that setting with the EM optimizer.

   - Pass class labels from upstream class selection into MiLoPYP (train), and number MiLoPYP (eval) clusters from zero. After STA class selection, the chosen class averages are renumbered into a contiguous set for the next iteration.

   - Show bi-hierarchical clustering controls only when that option is enabled. Speed up 2D class selection and class-average loading, and format particle counts with thousands separators.

   - Publish Relion class summaries, galleries, and particle counts so opening a project does not rescan STAR files. Show particle-average previews on extraction blocks.

   - When a downstream job uses a filtered micrograph or tilt-series list, link only the images in that list. Re-run particle picking only when re-picking is requested.

   - Extract more than 10,000 sub-tomograms in one block.

   - Run amyloid picking when frame averages are unavailable, with optional GPU acceleration. Show the carbon-detection threshold only when carbon detection is on.

   - Fulltilt cross-instance inference uses the prompt tomogram's dimensions.

   - Ignore progress-bar lines when marking warnings in the Logs panel.

   - Remove a project card as soon as it is deleted, and finish file cleanup in the background. Load sessions faster.

   - Add wrapper scripts for Relion and Warp tools, using the same pattern as the other standalone commands.

   - Particle extraction can follow class selection. Downstream blocks inherit upstream settings, including the gain reference from a parent project, and skip parameters that are not meant to be copied.

   - Synchronize all tomogram sliders to the same slice values across different views.

   - Add a shortcut to copy a block's location to the clipboard.

   - Show shape mask in masking block in addition to the masked volume.

   - Redesign Projects, Sessions, and Gallery views for a more uniform look; rename Dashboard to Projects for consistency with Sessions.

   - Improve Table view in pre-processing blocks: selectable columns, resizable details panel, and better tab integration.

   - Show half-micrographs in single-particle pre-processing blocks, with download badges for micrographs, half-micrographs, and denoised micrographs.

   - Add download badge for aligned tilt-series in tomography pre-processing.

   - Expose additional options during 3DAVG, including aligning classes to an external reference and centering via center of mass.

   - Add more control over shape masking during M refinement.

   - Allow setting SLURM parameters in data import blocks.

   - Allow saving spike coordinates and sub-volumes as outputs of the MiLoPYP evaluation block.

   - Add Max Drift column to Table view in pre-processing blocks.

   - Add Stop/Stopping controls while blocks are running; disable parameter forms when blocks are queued or running.

   - Show progress when deleting files and data, with more robust cleanup for large folders over NFS.

   - Persist column sorting in list view of blocks and Jobs panel folding state.

   - Add ``.mrc`` to the list of supported raw formats when retrieving and preparing frames.

   - Treat symlinks as regular files when searching recursively in data import blocks.

   - Reorganize workflows by type, default to selecting all blocks, and show block counts; bypass the parameter form when a workflow has no parameters.

   - Enable creating all block types from the Block page; stop automatically opening blocks on creation.

   - Improve log panels: adjustable font size, highlight entire latest run, and mark jobs failed when Slurm logs indicate failure.

   - Add option to control whether the gain reference is applied when calculating frame averages.

   - Refactor and consolidate SLURM parameters for Relion and Warp/M jobs, group resource parameters into sections named after the corresponding daemons, and restore the General section in the Resources tab.

   - Filter the Jobs panel by the block selected in the project view, and remember filter selections between visits.

   - Allow re-ordering and pinning of view panels, and relocate file download controls for consistency.

   - Expose Fulltilt's checkpoint and configuration paths as parameters, and make the model parameter optional.

   - Improve mdoc parsing: infer the tilt-series name from the mdoc file name, fall back to a single mdoc file when needed, and also look for frame files in the ``raw/`` folder.

   - Escape special characters in movie and frame names.

   - Ensure numerical consistency of results between Intel and AMD CPU architectures.

   - Emit more consistent error messages and exit signals to facilitate their interpretation by the website, and always use the highest verbosity level when running from the website.

   - Improve responsiveness of projects with many blocks, reduce flickering in the Gallery view, and stop rebuilding the gallery, plots, and table on every event during live sessions.

   - Reduce server load for large projects: a single websocket per Projects page, incremental loading of micrograph and tilt-series catalogs, backpressure on log streaming, expiration of log history, asynchronous database access, and removal of the hard 5-second database timeout.

   - Show a summary of the selected classes in the thumbnail of the select 2D classes block instead of the full list.

   - Save particle counts during MiLoPYP (eval) so they can be displayed on the website.

   - Swap the order of the Parameters and View tabs in the Block view, add a Go to Projects button in sessions, and restore the link to change the password in the Your Account page.

   - Disable the Warp pre-processing block until its implementation is complete.

   - Update the single-particle tutorial workflow to reflect the recent change in the particle picking proximity parameter.

   - Expose Warp/M resource parameters in the calculate reconstruction and 3D refinement blocks, using conditional parameters that can span tabs in the configuration file.

   - Change the output type of the Fulltilt (eval) block to particles so it can connect directly to downstream 3D reconstruction and refinement blocks.

   - Constrain Relion refinement blocks to connect only to the native nextPYP calculate reconstruction and 3D refinement blocks.

   - Show a toast notification when copying files and data.

   - Generate sub-tomogram averaging job files on the fly instead of using fixed templates, so the number of iterations is no longer limited to 7.

   - Show only selected blocks in the Run panel to make navigation easier in large projects.

   - Add Start/Cancel controls to the session status bar.

   - Deleting files and data in sessions also removes existing logs.

   - Set M's per-device parameter from the value specified in the Resources tab.

   - Generate Relion/M refinement assets during the CSP split job for better performance.

   - Tighten connection rules for Relion and STA blocks, and improve backwards compatibility and parameter visibility. Masking and post-processing follow the same Relion and M-core connection rules.

   - Link Relion's final unfiltered half-maps into ``frealign/maps``. Clear an unfinished Relion selection directory before the next run.

   - Save large montages as lossless WebP images.

   - Load cluster jobs as they are needed, and keep job filters in sync. Distinguish error lines from warnings in the Logs panel.

   - STA blocks record the selected tilt-series filter and refresh class occupancies while classification is running. Retry the STA merge step when it fails, and stop after the retry limit.

   - Wait until the project layout is ready before drawing the graph. Refresh a finished transfer so its status stays current.

   - Update Warp/M to 2.0.0dev41 and publish M iterations as they finish. Writable M state stays in the block, while read-only input images are not copied, which cut one example launch from about 7.5 minutes to 2.5 minutes.

   - Write autopick metadata after native single-particle picking so Relion can use those coordinates.

   - Submit jobs through more than one SLURM login node. Add a logout button.

   - Show at most six image previews, in a 2×3 layout. Remove the **Apply missing wedge** option from IsoNet2 refinement.

   :fa:`bug` **Bug fixes**

   - Let Particle filtering run again. Link files the previous run rewrote back to the parent, restore the micrograph lists it shortened, rename linked list files, and delete the block's stale ``_r01`` archives. A rerun starts from the parent's ``extract_cls``. A command-line rerun keeps the maps folder, and a run without reconstruction or removal keeps the filtered parameter file.

   - Number the sections of an AreTomo ``.aln`` from 0, so AreTomo2 reconstructs half-tomograms. Apply the tomogram's 2D filter before erasing fiducials in the half-tomogram and cryoCARE reconstructions.

   - Stop, with a message, when a tilt stack's section order cannot be confirmed from its mdoc, and when sub-tomogram averaging has no sub-volume size. Refuse particle picking (eval) when its method does not match the trained model. Keep the force flag when a failed pick is submitted again.

   - When a session looks for movies, skip only files that are named like a gain reference. Extract particle stacks from a source that has no half labels, and keep local reconstruction overrides during sub-volume extraction.

   - During a Relion tomography export, find the refined parameter file from the data parent, unpack it in scratch, normalize the crops the way CSP does, and require the tilt-series average. Reject a volumes table that has no particles.

   - Refuse a tomography Relion refinement or 3D classification at launch when no reference map resolves. Fail helical reconstruction on a diverged map, and refuse a reference that contains NaN, infinite, or absurd values. Retry a helical initial model only after Relion crashes, and report the attempts, the seeds, and the search-size hint in one error.

   - Check a copied initial model's own maps. Ignore Refine3D records that belong to another folder, rebase initial-model records, and unpack renamed archives. Build a relative symlink from the real destination directory, so it resolves when that directory is itself a link. Pass shape-mask files to ``apply_mask`` under short names, and fail when masking fails.

   - Keep ``.frames`` in micrograph names when Relion polishing looks for its movies.

   - Leave particles with no class out of an explicit STA class export. Recover an STA reference preview that was interrupted, and keep merge outputs from being replaced through an inherited file alias. Report an STA failure on its own. Start tomography workers and Warp export from the current launch settings, and accept the precision of the saved angles when an STA alignment continues.

   - Close the race in MissAlign when half-tomograms are required, and stop with an error when **Save frame averages** is off.

   - Do not take Global weights' own file, from the data parent or another mount, as the user's **External weights** file. Write the ``newstack`` size with the format IMOD expects when erasing gold beads.

   - Show the error line in the failed-run banner when a block page is opened fresh. Keep a decimal in the form while it is being typed. Refresh a thumbnail from the address it has now.

   - Rename block ids inside the Relion STAR files of an imported or copied block, and rewrite ``/fastrs`` paths the same way, through a temporary file. Keep STA classification's ``_averages.bin`` in a light project bundle, so Class Selection after a light copy can launch.

   - Give the 3D class selection blocks their parameters, so the form can save. Open the legacy **From Session** import when no session is chosen yet.

   - Fix spelling in parameter labels, workflow block names, the session import text, and the Import Data dialog.

   - Fix the log level of ``pyp`` commands run from the command line without a verbosity setting; they log at INFO again.

   - Fix Relion particle extraction assigning a fixed pixel size and microscope parameters, and heal optics groups in AutoPick micrographs.

   - Fix Relion zero masking, continuation of classification, and publication of results; fix premature or repeated ab-initio publication warnings, ab-initio startup with path-valued parameters, and Class3D publication stalls when a resolution is unavailable.

   - Restore selected classes from :bdg-secondary:`Stack operations` blocks.

   - Fix tomography extraction source selection and lower bounds, EER super-resolution sampling during Warp export, and M setup validation when data and metadata are in separate folders.

   - Fix easymode surface-normal coordinates during extraction and recenter easymode picks after binning.

   - Respect the requested in-plane spin setting and preserve particle orientations during native initialization.

   - Remove the duplicated soft taper from tomography masks.

   - Fix particle counts in 2D classification when all occupancies are zero, and restore 2D class selection in sessions.

   - Avoid race conditions when creating missing symlinks, and read helix ab-initio output directly instead of from a file (more reliable on CephFS).

   - List the number of classes instead of particles in helix reconstruction metadata.

   - Fix the **Your Account** page blocking the website while it loads.

   - Reuse existing frame averages during sub-tomogram extraction instead of rebuilding them from frame shifts.

   - Fix GPU queue selection when job-specific or config queue values use alternate formats, and skip tab metadata when detecting parameter changes.

   - Fix M refinement not picking up some parameter changes, allow a fractional value for the first-iteration fraction, and correct the trajectory-samples and finer-angular-sampling options.

   - Preserve mask threshold precision, crop pixel size, and preview radius, and show masks on a fixed scale in the viewer.

   - Fix layout of STA classification classes and Relion helical reprojections, and speed up class selection in the single-particle pipeline.

   - Improve voxel-size handling when reading and cropping MRC maps.

   - Fix Relion maps, and cropped M maps, that were written with the wrong pixel size. The first Relion refinement or classification iteration no longer reports the wrong resolution on the website.

   - Apply parameter changes from the website during Relion refinement and classification.

   - Stop sub-volume extraction and particle-stack extraction from overwriting surface normals.

   - Inherit the extraction binning in the particle extraction block.

   - Match tilt-series names correctly in IsoNet2, and reject wildcard file names in metadata.

   - Fix tomotrain when the target heatmap is empty, and fail the job when a command in the pipeline fails.

   - Stop resource options from being overwritten, and keep the intended default values for the other parameters.

   - Do not load frames that belong to another tilt-series.

   - Treat a one-section MRC file as a 2D image so carbon detection works during amyloid picking.

   - Fix class selection and GPU allocation in Relion blocks, and fix particle counts on 2D classification blocks that follow class selection.

   - Keep partial Relion log lines, and show sub-volume extraction progress bars.

   - Fix Warp particle-projection extraction when the data path was not a path object.

   - Honor ``csp_no_stacks`` again.

   - Mark a tilt-series with no picks as ready during sub-volume extraction.

   - Hide resource parameters that do not apply to Fulltilt (eval).

   - Tomography :bdg-secondary:`Particle Stack Extraction` with ``Particle export method = Warp`` now maps CSP poses to Warp/Relion in closed form (positions, orientations, per-tilt defocus and handedness) and centres each crop on the same tilt-series frame as nextPYP (IMOD's Fourier-reduced images), which previously offset every particle image by a few pixels and blurred the resulting Relion maps. A consistency report comparing the export against the refined parameters is written to the block log.

   - Tomography :bdg-secondary:`Particle Stack Extraction` with ``Particle export method = nextPYP`` now extracts particles using the refined poses from the upstream refinement instead of the initial picking orientations, and writes per-particle Relion stacks during extraction so downstream Relion blocks no longer copy every particle stack at launch.

   - Accept tilt-series with no particles when importing STAR files.

   - Read an mdoc ``DateTime`` whether it comes before or after ``SubFramePath``.

   - Keep dots inside timestamps when matching micrograph names for Relion.

   - Apply the gain reference that belongs to the input movie.

   - Read MRC mode 12 volumes as 16-bit floats.

   - Use the correct frame count when reconstructing half tomograms.

   - Write the updated pixel size when resizing an initial model.

   - Advance the sub-tomogram averaging iteration on each classification. Later classifications were staying on iteration 2.

   - Keep class averages from split Relion models from overwriting one another on the website.

   - Build helical initial models when VDAM classification uses more than one particle split.

   - Write the expected CSP2 files during region refinement.

   - Replace an existing filtered-image symlink instead of writing through it.

   - Request the GPUs and cores configured for Relion 2D classification.

   - Mark the block failed when a Relion command exits with an error, and leave unfinished iterations out of the Class3D optimisation set.

   - Honor an explicit Relion reference-map path. **auto** still uses the latest map from the upstream Relion block, and auto-refine omits options that do not apply.

   - Round IMOD ``point2model`` sphere radii to a positive integer.

   - Import single-frame non-MRC movies in the single-particle pipeline.

   - Read initial-orientation settings from the parent block during particle extraction.

   - Keep Fulltilt's raw image size when reading metadata.

   - Publish metadata files atomically, report the underlying error when a metadata file is corrupt, and rebuild metadata when a reload finds more than one text file.

   - Use the extraction binning as the Warp export pixel size, and fix the pixel size of Relion helical initial models.

   - Use the binned tilt-series already in the Frealign folder as the CSP2 input, and unpack compressed Frealign parameter archives before entering scratch.

   - Use ``PYP_SCRATCH`` as the Relion scratch directory.

   - Fix bug when specifying GPU resources for running template matching using `pytom-match-pick <https://sbc-utrecht.github.io/pytom-match-pick/>`_.

   - Fix bug when rendering scale bars using binned data.

   - Added back missing summovie executables.

   - Fix issue with sub-tomogram averaging and other blocks not being shared between users.

   - Fix issue with masking block not producing the expected output.

   - Fix application of minimum distance between particles in single-particle picking for auto and all methods.

   - Fix incorrect application of gain reference when producing half-micrographs.

   - Fix error when exporting sessions with micrographs that have no picked particles.

   - Fix micrograph/particle index mismatch when merging binary parameter files.

   - Fix ordering of micrographs when generating Relion metadata and stacks.

   - Fix EER frame handling in the single-particle pipeline (do not delete frames before averaging; ensure frames-to-average is a factor of total frames).

   - Fix retrieval of frame averages so existing averages are reused regardless of the movie-save-averages setting.

   - Fix issues publishing reconstructions and applying shape masks during M refinement.

   - Fix scaling in the measure tool and canvas minimap when using binned data.

   - Fix Log tabs not displaying correctly on many blocks.

   - Prevent duplicate cluster jobs and improve block execution-state tracking.

   - Fix race condition when displaying names of new blocks in the Jobs panel.

   - Fix typo in the name of the pre-processing block that prevented tilt-series alignments from being re-calculated.

   - Apply the tilt-angle offset regardless of its sign, and flag tilt-angles that are too high for tiltxcorr to apply cosine-stretching.

   - Fix tomogram reconstruction when using non-integer binning factors.

   - Fix error during exposure weighting in MotionCor3 when the dose per frame is lower than 0.01.

   - Fix parameter visibility settings in data import blocks, the Resources form, and several other blocks.

   - Fix symlinks to ``.mrc`` files in Relion blocks.

   - Fix order of execution when running multiple blocks.

   - Fix block placement when creating blocks from the Block page and for blocks with two outputs, and fix the position of the selection ring for blocks.

   - Fix pasted paths not being saved during data import when the Location field was not modified.

   - Fix error caused by the particle detection radius parameter not being defined in some blocks.

   - Fix Block page tabs not updating when a block starts running.

   - Fix layout of the Logs panel and the tilt-series ID search box, and prevent the job-array selector from jumping around when navigating between elements of a job array.

   - Fix slow resizing of the Jobs panel and incorrect order of layers in the project view.

   - Fix parsing of error lines from pyp logs and detect additional error conditions when displaying logs of failed jobs.

   - Fix NaN error when loading images, incorrect tab name, and wrong particle counters in the MiLoPYP (eval) block, and fix the height of the particle picking log panel.

   - Fix session identity when authenticating through the reverse proxy.

   - Fix duplicated toast messages.

   - Fix issues found during a code audit, including authentication of the admin performance page, a leak when listing running sessions, cancellation of sessions and exports, and handling of missed job-completion events.

   - Fix typos in parameter descriptions.

   - Fix race condition when displaying the block number in toast messages.

   - Fix error during manual particle picking.

   - Remove ignored tilts from the aligned tilt-series before running Fulltilt, and write the corresponding volume-list artifacts after picking (including a non-empty ``*_original_volumes.txt`` file).

   - Fix incorrect binning of the contamination mask that prevented correct rendering of segmentation artifacts.

   - Prevent the session status bar from wrapping onto a second line.

v0.7.3
------

.. nextpyp:: Released 3/30/2026
   :collapsible: open
   
   :fa:`star` **New features**
   
   - :doc:`prismPYP</guide/prismpyp>`: power-spectrum and image domain learning for self-supervised micrograph evaluation, as described in `He and Bartesaghi, 2026 <https://doi.org/10.1016/j.str.2026.02.014>`_.

   - New block for running traditional :doc:`sub-volume averaging</guide/subtomogramaveraging>`. This block can be used for ab-initio alignment through classification, as described in `Bartesaghi et al., 2008 <https://doi.org/10.1016/j.jsb.2008.02.008>`_.

   - New logger allows users to select one of three levels of verbosity for greater control over program output.
   
   - New wrappers for `Noise2Map <https://warpem.github.io/warp/reference/noise2map/noise2map/?h=noise2map>`_ to denoise tomograms and half-maps (during refinement).

   - Use normal vectors to tomogram segmentations to assign initial particle orientations when picking membrane proteins.

   - Local resolution calculation during post-processing using `ResMap <https://resmap.sourceforge.net/>`_.

   - Tomogram denoising using `IsoNet2 <https://github.com/IsoNet-cryoET/IsoNet2>`_.

   - New graphical layouts for projects featuring Graph, List and Gallery views to facilitate navigation.

   :fa:`plus-square` **Improvements**

   - Add multi-GPU and Blackwell support for Topaz denoise.

   - Show half-tomograms when generating them for deep learning-based denoisng.

   - Add support for reading mrc files in 12-bit format during single-particle processing.

   - Improve pre-processing efficiency by skipping gold fiducial detection when they won't be erased during reconstruction.

   - Improve efficiency during particle filtering by avoiding multiple decompressions of the same parameter file.

   - Improve efficiency during tomography refinement by avoiding unnecessary linking of subtomogram files.

   - Visualization of 3D correlation volume and diagnostic plots when running template matching using `pytom-match-pick <https://sbc-utrecht.github.io/pytom-match-pick/>`_.

   - Add progress bar when merging particle stacks to improve reponsiveness of UI.

   - Upgrade PYP codebase to Python 3.12 and CUDA 12.8, and jsonrpcclient to version 4.0.

   - Remove various unnecessary messages from logger output.

   - Display available GPU information in the logger window at the start of each job.

   - Improve efficiency and responsiveness when reconstructing very large tomograms.

   - Better error reporting when runing tomoCARE training on tomograms with narrow size in Z.

   - Add ability to turn off 16-bit mrc file saving during single-particle pre-processing.

   - Rebuild binaries for AreTomo2, AreTomo3, and MotionCor2 to improve compatibility with latest NVIDIA Blackwell cards.

   - Better support for wildcard characters when specifying input file patterns in data import blocks.

   - Add support to import tilt-series with ``*.mrcs`` extensions.

   - Updated AreTomo3 version to 2.2.2.

   - Consistently use "dose per exposure" parameter for all frame weighting calculations.

   - Filter/restrict output of membrain-seg and tardis to a slab of specified thickness.

   - Update MotionCor3 to run on newer NVIDIA Blackwell cards.

   - Expose filtering parameters to control tomogram deconvolution when running membrain-seg.

   - Expose option to control top-hat filtering during 3D template matching using `pytom-match-pick <https://sbc-utrecht.github.io/pytom-match-pick/>`_.

   - Add visualization of heat maps during deep learning-based particle picking in tomography pipeline.

   - Add visualization of contamination masks during size-based particle picking in tomography pipeline.

   - Allow non-integer binning factors during tomogram reconstruction.

   - Add option to negate the Exclude column in Table view of the pre-processing block.

   - Enable hiding of the Jobs panel to improve workspace utilization.

   - Show number of particles for each micrograph/tilt-series in Gallery view.

   :fa:`bug` **Bug fixes**

   - Correctly handle missing and/or removed tilts when generating half-tomograms.

   - Fix bug when parsing ``*.mdoc`` files for tilt-series produced by PACEtomo.

   - Fix bug with mismatching dimensions when applying gain reference to average of EER frames.

   - Fix bug when parsing input parameters during particle filtering.

   - Fix bug when parsing 3D refinement metadata and applying the results to particles extracted using different box sizes.

   - Fix bug that caused symmetry to be applied incorrectly when option to symmetrize maps was disabled.

   - Fix bug when producing .bild files for some types of symmetries.

   - Remove inconsistencies when clearing up temporary scratch folders after jobs finish running.

   - Fix bug caused by string buffer overruns during 3D refinement.

   - Fix bug when importing single particle projects from an existing block.

   - Fix x-axis labels when plotting frame scores during single particle movie frame refinement.

   - Fix bugs during creation of half-tomograms for denoising when importing metadata from ``*.mdoc`` files.

   - Correctly parse SLURM's gres option when using multiple GPUs for cryoCARE training.

   - Fix bug that prevented saving tomograms and tilt-series in 16-bit format during sessions.

   - Handle files with special characters in their names more gracefully.

   - Fix bug when manually removing tilts followed by automatic tilt exclusion by AreTomo2/3.

   - Fix bug when plotting motion trajectories after reference-based movie-frame refinement.

   - Fix bug during parsing of tomogram thickness when running AreTomo2/3.

   - Various other bug fixes and improvements.

v0.7.2
------

.. nextpyp:: Released 8/7/2025
   :collapsible: open
   
   :fa:`star` **New features**
   
   - Add `TARDIS <https://github.com/SMLC-NYSBC/TARDIS>`_ routines to segment membranes, microtubules and actin in 3D.
   
   - Implement heterogeneity analysis using `cryoDRGN <https://cryodrgn.cs.princeton.edu/>`_ in single-particle pipeline.
   
   - Allow webserver to submit jobs by calling SLURM directly (without having to ssh into the login node). Useful when running nextPYP in a compute node without shh access to the SLURM login node.

   - Add new option to export tilt-series alignments in IMOD format (``*.xf`` and ``*.tlt`` files).

   :fa:`plus-square` **Improvements**

   - Start using mean of tilt-series data when filling in missing values to reduce edge artifacts during tilt-series alignment.

   - Allow specification of external masks when running template search using `pytom-match-pick <https://sbc-utrecht.github.io/pytom-match-pick/>`_.

   - Speed up reading of ``*.eer`` files during data import blocks.

   - More gracefully handle edge cases where CTF metadata is NaN or Inf in tomography pipeline.

   - Expose parameters to control evaluation phase of IsoNet models.

   - Add new option to allow running 3D neural network picker and MiLopyp on CPU resources.
   
   - Start using local torch models to avoid connecting to pytorch.org from the compute nodes.

   - Reduce batch size when running constrained refinement to improve responsiveness of logs.
   
   - Various updates to the documentation, including improved installation instructions.

   - Move option to save particle stacks to *advanced* to discourage users from using it, since nextPYP does not need particle stacks.

   :fa:`bug` **Bug fixes**
   
   - Fix bugs that occurred when parsing AreTomo3's output during automatic detection of tilt offset and dark images.

   - Fix bug that ignored binning factor specified during AreTomo tilt-series alignment.

   - Fix issue during importing of tilt-series with ``*.st`` extensions.

   - Fix bug that occurred during classification when some micrographs/tilt-series had no particles in them.

   - Fix bug that occurred during merging of ``*.star`` files when using bundle sizes greater than 1.
   
   - Stop using worker pool to run cryoDRGN downsample command since the program is already multi-threaded.
   
   - Fix bug in single partile pipeline when specifying an iteration-specific cutoff value for reconstruction (e.g., 0.8:0).

   - Generate ``*_volumes.txt`` file regardless of the method used for particle picking.
   
   - Fix bug when requesting GPU resources during NN-based particle picking. 
   
   - Fix issue when running MiLoPYP using only 3D patches (``3D only`` option).

   - Fix issue with tomodrgn's filter-star command caused by using the wrong input star file.

v0.7.1
------

.. nextpyp:: Released 6/15/2025
   :collapsible: open
   
   :fa:`plus-square` **Improvements**

   - Installer now shows progress bars when downloading files. If you have an older version of wget that doesn't support this option, progress bars will not be shown.

   - Update documentation, improve installation instructions, fix broken links, and start opening external links in new tabs.

   - Improve efficiency when copying files from network storage to local scratch by removing unnecessary transfers.

   - Use the ``-slurm_verbose`` option in the CLI to control whether sbatch commands are displayed in standard output.
   
   - Incorporate `AreTomo3 <https://github.com/czimaginginstitute/AreTomo3>`_ routines for tilt-series alignment and tomogram reconstruction.
   
   - Always use mean image value to fill values when transforming stacks to prevent high contrast artifacts in tomograms.
   
   - Expose options for IMOD's findbeads3d command to give users more control over the detection of beads when erasing gold.
   
   - Let users specify minumum occupancy value when filtering particles in tomography pipeline, allowing for more flexible particle selection.
   
   - Start saving intermediate ML models during training of MiLoPYP refinement module to give users more flexibility when selecting a model for evaluation.
   
   - Override value of tilt-axis angle extracted from .mdoc files and show a warning instead telling users to change this setting in the Data Import block.

   - Add ability to control minimum occupancy values during particle filtering in tomo pipeline.
   
   - Add ability to control the number of iterations during tilt-series coarse alingment and change default number of correlation iterations to 1 to improve alignment accuracy.
   
   - Improve accuracy and consistency of virion picking in tomography pipeline by transitioning to the use of A units.

   :fa:`bug` **Bug fixes**
   
   - Fix bug that ocurred when propagating configuration settings from parent to downstream blocks.

   - Force ``Calculate reconstruction`` block to always execute a single iteration.
   
   - Fix tomography import blocks to correctly retrieve existing parameter values and particle coordinates.

   - Fix bug that ocurred when submitting merge jobs in the CLI that caused walltime parameter to be ignored.

   - Fix bug in MiLoPYP workflow that caused the wrong compressed file to be downloaded to the local machine.

   - Fix bug that prevented fiducial markers from being properly removed from some tilts when erasing gold.
   
   - Fix error that ocurred when trying to re-calculate tomograms using a GPU-accelerated reconstruction method.
   
   - Fix bug that caused an error when no particles were found using template matching during 3D particle picking.
   
   - Fix issue in the single-particle pipeline with application of gain reference files in the .gain format.

   - Fix error that ocurred when trying to save files ending in period (.) on cloud-based blob storage systems.
   
   - Fix bug in template search for open surfaces that ocurred when tomograms did not have the same dimensions in x and y.
   
   - Fix issue when resuming iterations that caused the wrong iteration to be resumed in some refinement blocks.

v0.7.0
------

.. nextpyp:: Released 5/5/2025
   :collapsible: open
   
   :fa:`star` **New features**
   
   - New blocks for running :doc:`MiLoPYP</guide/milopyp>` as described in `Huang et al., 2024 <https://www.nature.com/articles/s41592-024-02403-6>`_, including visualization of class labels and UMAP embeddings, with detected particles passed to downstream 3D refinement blocks.

   - New block architecture, with dedicated training and evaluation blocks, streamlines neural network (NN) workflows, offering greater flexibility and real-time visualization of loss functions and results from NN-based operations.

   - A new suite of tomography particle picking blocks provides an intuitive, standalone workflow with support for size-based, template matching, geometry-based, manual, and imported particle picking.
  
   - A simplified block architecture streamlines 3D refinement and classification, improving usability, while the legacy version remains available for older projects.

   - 3D particle picking via GPU-accelerated template search is supported through integration with `pytom-match-pick <https://sbc-utrecht.github.io/pytom-match-pick/>`_, with automatic transfer of particle orientations to downstream refinement blocks.

   - Size-based particle picking, as described in `Jin et al., 2024 <https://doi.org/10.1016/j.yjsbx.2024.100104>`_, enables fast particle detection in 3D using only the particle radius, with automatic masking of artifacts and contamination.

   - 3D tomogram segmentation with `MemBrain-Seg <https://github.com/teamtomo/membrain-seg>`_ (evaluation only) enables rapid segmentation of tomograms using a pre-trained model.

   - Tomogram denoising with `cryoCARE <https://github.com/juglab/cryoCARE_pip>`_ supports training and evaluation, with automatic half-tomogram generation and visualization of loss functions and denoised results.

   - Tomogram denosing with `IsoNet <https://github.com/IsoNet-cryoET/IsoNet>`_ supports training and evaluation, with real-time monitoring of results and feeding of denoised tomograms into downstream blocks such as particle picking or segmentation.

   - New blocks for continuous heterogeneity analysis using `tomoDRGN <https://github.com/bpowell122/tomodrgn>`_, streaming training metrics and outputs in real-time, and visualization of UMAP, PCA embeddings, cluster centroids, and 3D volumes (beta).

   - New ab-initio refinement strategy enables de novo structure determination through iterative alignment of random particle subsets, with optional shape masking and multi-class refinement for heterogeneous datasets (beta).

   - Beam-tilt refinement and correction as implemented in cisTEM is now available in nextPYP, allowing users to improve the resolution of reconstructions.

   - Standalone mode is now also supported in the :doc:`command line interface (CLI)</cli/installation>`, allowing users to run it on a desktop or local computer without a cluster or web server.

   - nextPYP users can now be mapped to Operating System (OS) users, allowing job processes to run under individual OS accounts, ensuring compliance with resource policies and filesystem-controlled file access.

   - A new system of :doc:`SLURM cluster templates</reference/templates>` offers greater flexibility in job submission, allowing customization to fit various cluster environments and scheduler configurations.

   - Import tilt-series alignments from external programs in IMOD format using \*.xf and \*.tlt files, useful for processing challenging datasets that are hard to align automatically.

   - Export clean 3D particle coordinates in IMOD format (sva/\*.spk files) from any refinement or classification block for use in other programs.

   - New option lets users export particle stacks for compatibility with external programs, despite nextPYP workflows not saving them to optimize storage.

   - Refinement metadata is now stored in cisTEM's binary format, enabling up to 2x faster refinement and classification, with smaller, quicker-to-read files. The previous format is still available for legacy projects.

   - Automatic density-based masking is now available during 3D refinement, applying an adaptive shape mask to the reference map at each refinement iteration to improve reconstruction quality.

   - An option to save `*.mrc` files in 16-bit precision has been added, offering up to 50% storage savings (enabled by default), reducing storage needs for large datasets.
 
   - The "Only" option in the Jobs menu lets you quickly select and run individual blocks with a single click, simplifying workflows in projects with many blocks.

   - In addition to Relion 4, nextPYP now supports importing Relion 5 tomography projects, allowing users to take advantage of new features while continuing to use other packages.

   - New documentation offers expanded tutorials, user guides, and setup instructions, including detailed installation steps for clusters and workstations, and comprehensive coverage of new features and cryo-ET workflows.

   :fa:`plus-square` **Improvements**

   - Improved efficiency and robustness for handling large single-particle and tomography datasets, with optimizations in data handling, processing speed, and memory management.

   - IMOD tilt-series alignment and reconstruction now provide enhanced control with additional parameters, offering users more flexibility to customize settings for their specific datasets.

   - The ``Show advanced options`` checkbox now applies globally, ensuring consistency across all dialog forms and remembering the setting for improved convenience.

   - Reshaping image options have been moved from the **Reconstruction** tab to the **Tilt-series alignment** tab, streamlining the workflow and making the settings more intuitive.

   - Users can specify how many times nextPYP should retry failed SLURM jobs, ensuring successful completion of runs even during temporary issues.

   - Improved handling of micrographs/tilt-series that have few or no particles after filtering.

   - Report the residual error of IMOD's fiducial model during tilt-series alignment, providing a measure of alignment quality to help users assess accuracy.

   - Improved handling of tilt-series from rectangular detectors, with automatic rotation to ensure correct orientation and efficient processing throughout the workflow.

   :fa:`bug` **Bug fixes**
   
   - Fixed a bug in the navigation bar of refinement blocks that occurred when multiple classes were used.

   - Fixed a bug related to applying IMOD anisotropic diffusion denoising during the refinement process.

   - Fixed a bug that prevented launch task parameters from being applied when starting sessions.

   - Fixed a bug that caused incorrect binning to be applied during manual virion picking.

   - Fixed a bug that prevented tomogram dimensions and binning from updating correctly.

   - Fixed a bug that prevented tomograms from being recalculated in AreTomo when reconstruction parameters were modified.

   - Various bug fixes and performance improvements.

v0.6.5
------
.. nextpyp:: Released 4/6/2024
   :collapsible: open

   :fa:`plus-square` **Improvements**

   - Update format of logger messages to more clearly show the nextPYP version and resources assigned to each job.

   - Use same tilt-axis angle convention for aligning tilt-series using IMOD and AreTomo2.

   :fa:`bug` **Bug fixes**

   - Prevent error during tilt-series alignment with AreTomo2 when number of patches = 1.

   - Fix bug in command line interface that ocurred when launching constrained refinement.

   - Fix bug that was causing the server startup routines to be called during the CLI processing of the configuration file.

   - Fix bug that ocurred when retrieving metadata from mdoc files.

   - Fix bug when trying to retrieve tilt-series metadata from failed runs.

   - Fix conflicts with library paths when running external executables.

v0.6.4
------
.. nextpyp:: Released 3/24/2024
   :collapsible: open

   :fa:`plus-square` **Improvements**

   - Implement mechanism to isolate logs from failed jobs in the Logs tab.

   - Add support for project names with special characters.

   - Remove many commonly used parameters from the advanced category.

   - Add progress bars during export of metadata to .star format.

   - Allow export of particle coordinates from streaming sessions.

   - Check that .order files have the same number of entries as images in the tilt-series.

   :fa:`bug` **Bug fixes**

   - Fix bugs when reading metadata from \*.mdoc files.

   - Prevent dragging of multiple connections from block outputs in project view.

   - Fix bug when managing GPU resources in standalone mode.

   - Fix bug when using grouping of frames during movie processing.

   - Fix bug in single-particle pipeline during hot pixel removal.

   - Fix bug in Table view that caused content to overlap when resizing columns.

   - Always export metadata in .star format to current project directory (user specified location is no longer supported).

v0.6.3
------
.. nextpyp:: Released 3/01/2024
   :collapsible: open

   :fa:`plus-square` **Improvements**

   - Allow import of clean particles obtained after 3D classification into pre-processing block.

   - Stop saving unnecessary metadata files during constrained refinement.

   - Implement particle list picker that was missing from some import blocks.

   - Implement parameter groups in UI to better handle conditional parameters.

   - Add links to download tomograms and metadata for ArtiaX plugin.

   - Provide more granular information when determining handedness of tilt-series.

   - Allow users to control the timeout for deleting the scratch folder of zombie jobs.

   - Add new parameter to control size of patches during patch-tracking to prevent tiltxcorr errors.

   - Upgrade program versions to MotionCor3 1.1.1 and AreTomo2 1.1.2.

   - Allow use of environment variables when specifying the local scratch directory.

   :fa:`bug` **Bug fixes**

   - Hide the export tab from particle filtering blocks for tomography projects.

   - Fix bug that ocurred when skipping frame alignment during movie processing.

   - Fix bug in function used to export sessions to .star format.

   - Fix bug in tomography sessions that ocurred when using size-based particle picking.

   - Fix bug when exporting metadata in star format that saved the files to the incorrect folder.

   - Fix bug when setting number of patches when running AreTomo2.

   - Fix inconsistencies in the determination of parameter changes between consecutive runs.

   - Stop trying to launch external programs for sub-tomogram averaging after particle extraction.

   - Fix issue with missing metadata entries during tilt-series re-processing.

   - Correctly discard particles that are too close to gold fiducials.

   - Fix issue with management of virion selection thresholds that affected geometric particle picking.

   - Fix bug when creating montages that ocurred when particle radius was equal to half the box size.

   - Fix bug when re-running pre-processing after virion selection.

   - Fix bug with links used to download maps for older iterations.

v0.6.2
-------
.. nextpyp:: Released 2/01/2024
   :collapsible: open

   :fa:`plus-square` **Improvements**

   - Expose additional parameters for frame alignment when using MotionCor3.

   - Remove unnecessary tabs from tomography refinement blocks.

   - Display slurm job launch information in the logs window.

   - Allow users to specify resources for the launch task on the Sessions side.

   :fa:`bug` **Bug fixes**

   - Fix bugs in parameter definitions when running movie frame alignment.

   - Fix bugs in the management of slurm's GRES options when submitting jobs to the scheduler.

   - Fix bug with movie drifts being deleted from the database when tilt-series were re-processed.

v0.6.1
------
.. nextpyp:: Released 1/30/2024
   :collapsible: open

   :fa:`star` **New features**

   - Produce metadata for 3D visualization using `ArtiaX <https://github.com/FrangakisLab/ArtiaX>`_ for all refinement blocks. See the :doc:`user guide</guide/chimerax_artiax>` for details.

   - Enable dose weighting and magnification correction options during frame alignment and averaging.

   - Allow specification of SLURM account for all job types to improve portability.

   :fa:`plus-square` **Improvements**

   - Expose full set of options when using MotionCor3 for frame alignment.

   - Allow specification of GPU resources using Gres option to allow selection of specific types of graphics cards, e.g., gpu:A100:1.

   - Add support for multiple date formats when reading metadata from .mdoc files.

   - Add support for .gain reference files and automatically resize corresponding .eer movies in data import blocks.

   :fa:`bug` **Bug fixes**

   - Fix issue when handling \*.tif files that have a \*.tiff extension.

   - Fix issue with multiprocessing library when using NFS mounts as local scratch.

   - Fix bug in single-particle sessions when using unbinned images for 2D classification.

   - Fix bug when picking particles using neural network-based approach on non-square tomograms.

   - Fix bug that prevented GPU jobs from running because the jobs were sent to the CPU queue.

v0.6.0
------
.. nextpyp:: Released 1/21/2024
   :collapsible: open

   :fa:`star` **New features**

   - Allow use of `MotionCor3 <https://github.com/czimaginginstitute/MotionCor3>`_ for movie frame alignment (GPU required).

   - Allow use of `AreTomo2 <https://github.com/czimaginginstitute/AreTomo2>`_ for tilt-series alignment and reconstruction (GPU required).

   - Allow use of `Topaz <https://github.com/tbepler/topaz>`_ for 2D particle picking and 3D denoising (GPU recommended).

   - Produce .bild files after each refinement iteration for 3D visualization in Chimera/ChimeraX.

   - Automatic determination of CTF handedness during pre-processing of tilt-series.

   :fa:`plus-square` **Improvements**

   - Allow mix-and-match of IMOD and AreTomo2 for tilt-series alignment and tomogram reconstruction.

   - Automatically submit jobs to a GPU partition when running tasks that require GPU acceleration.

   - Display version number and amount of allocated memory at the beginning of every job.

   - Change default memory allocation for launch task to 4GB and add Resources tab to all data import blocks.

   - Simplify Resources tab by hiding unnecessary parameters depending on the block type.

   - Implement GPU resource management policies for slurm and standalone modes.

   - Show per-particle score distribution for all tomography refinement blocks and improve plot layout.

   - Allow use of slurm's GRES (generic resource scheduling) when submitting jobs to a cluster.

   :fa:`bug` **Bug fixes**

   - Fix OOM error when running constrained refinement using a single thread.

   - Fix error in particle filtering blocks when no particles are left in a given micrograph/tilt-series.

   - Fix issue in tomography sessions when .mdoc files are not used to import metadata.

   - Fix bug when exporting sub-tomograms for use in external programs.

   - Update systemd script to improve robustness during program restart.

   - Fix issues with cancellation of jobs in standalone mode.

   - Fix discrepancy with gain reference rotation/flips between data import and pre-processing blocks.

v0.5.3
------
.. nextpyp:: Released 11/25/2023
   :collapsible: open

   :fa:`star` **New features**

   - Implement interactive measuring tool for micrographs and tomograms.

   - Allow multiple sessions when user login mode is enabled.

   :fa:`plus-square` **Improvements**

   - Sort classes in increasing order in Class View panel.

   :fa:`bug` **Bug fixes**

   - Fix issues when limiting total number of tasks in slurm scheduler.

v0.5.2
------
.. nextpyp:: Released 11/18/2023
   :collapsible: open

   :fa:`star` **New features**

   - Add support for PACEtomo tilt-series in streaming Sessions.

   :fa:`plus-square` **Improvements**

   - Parallelize reconstruction step during 3D classification for faster speeds.

   - Add new options to flip maps in post-processing block.

   - Simplify installation instructions and setup process.

   :fa:`bug` **Bug fixes**

   - Fix issue with location of executables for neural network-based particle picking.

   - Fix issue with re-calculation of binned tomograms when reconstruction parameters change.

   - Fix issue with re-calculation of particle coordinates when no particles were found.

   - Correctly display particle size in tomography pre-processing block statistics.

v0.5.1
------
.. nextpyp:: Released 11/04/2023
   :collapsible: open

   :fa:`star` **New features**

   - Import frame tilt-series data using mdoc files produced by PACEtomo.

   :fa:`plus-square` **Improvements**

   - Allow typing iteration number in navigation bar for refinement blocks.

   - Show refinement/bundle IDs in ``Per-particle Score`` and ``Exposure Weights`` tabs for refinement blocks.

   :fa:`bug` **Bug fixes**

   - Fix issue with display of tomograms with arbitrary thickness.

   - Fix broken CLI commands and update CLI tutorials.

v0.5.0
------
.. nextpyp:: Released 10/26/2023
   :collapsible: open

   - This was the first release of nextPYP.