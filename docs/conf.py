# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import os
import sys

import toml


# add parent directory to $PATH
MAIN_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir, "src"))
print("main project path is", MAIN_DIR)
sys.path.insert(0, MAIN_DIR)


# -- Project information -----------------------------------------------------

project = "nextPYP"
copyright = "2026, Bartesaghi Lab"
# author = "Alberto Bartesaghi"

# The version is the single source of truth shared with micromon, so read it
# rather than duplicating it here.
VERSION_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir, "nextpyp.toml"))
version = toml.load(VERSION_PATH)["version"]
release = version

html_favicon = '_static/favicon.png'

# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.coverage",
    "sphinx.ext.napoleon",
    "sphinx.ext.linkcode",
    "sphinx_design",
    "sphinx_copybutton",
    "sphinx_immaterial",
    "myst_parser",
    "sphinx_new_tab_link",
    "sphinx_reredirects",
]

# The 2026 restructure moved a number of pages. Keep the old URLs working, since they are
# linked from publications, bookmarks and the previously published versioned builds.
# Targets are resolved relative to the location of the generated redirect file.
redirects = {
    # the old "Home" tab duplicated the site root
    "home": "index.html",
    "introduction": "index.html",
    # install/ became start/, with troubleshooting moving to help/
    "install/install-web": "../start/install.html",
    "install/attach-slurm": "../start/attach-slurm.html",
    "install/enable-remote-access": "../start/enable-remote-access.html",
    "install/enable-login": "../start/linked-users.html",
    "install/install-manual": "../start/install.html",
    "start/install-manual": "install.html",
    "start/install-web": "install.html",
    "start/install-wizard": "install.html",
    "start/verify": "install.html",
    "start/enable-login": "linked-users.html",
    "install/troubleshooting": "../help/troubleshooting.html",
    # support pages gathered under help/
    "known-issues": "help/known-issues.html",
    # project pages gathered under about/
    "about": "about/index.html",
    "changelog": "about/changelog.html",
    "license": "about/license.html",
    "references": "about/index.html#references",
    "about/references": "../about/index.html#references",
    "dump/contributing": "../about/contributing.html",
    # workshop/ became workshops/
    "workshop/uw": "../workshops/uw.html",
    "workshop/dhvi_day1": "../workshops/dhvi_day1.html",
    "workshop/dhvi_day2": "../workshops/dhvi_day2.html",
    "workshop/dhvi_day3": "../workshops/dhvi_day3.html",
    "workshop/dhvi_day4": "../workshops/dhvi_day4.html",
    "workshop/nysbc_day1": "../workshops/nysbc_day1.html",
    "workshop/nysbc_day2": "../workshops/nysbc_day2.html",
    "workshop/pre_processing": "../workshops/pre_processing.html",
    # workshops hub moved into the Tutorials page
    "workshops/index": "../tutorials/index.html#workshops",
    # surface-constrained MiLoPYP reads as picking guidance rather than a dataset
    # walk-through, so it moved from tutorials/ into the guide's picking section
    "tutorials/surface_milo": "../guide/surface_milo.html",
}

# MyST parser config options
myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "fieldlist",
    "smartquotes",
    "replacements",
    "strikethrough",
    "substitution",
    "tasklist",
    "attrs_inline",
    "attrs_block",
]

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# The master toctree document.
master_doc = "index"

# If true, the current module name will be prepended to all description
# unit titles (such as .. function::).
add_module_names = False

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    # reference/conventions.rst describes RELION's coordinate and Euler angle
    # conventions rather than nextPYP's, so it is kept out of the build until it is
    # rewritten. Excluding it, rather than deleting it, preserves the source text;
    # the page has never been published, so no URL or redirect depends on it.
    "reference/conventions.rst",
    # workshops/index was the hub; cards now live on tutorials/index. Keep the
    # file for history, but exclude it so the redirect owns that URL.
    "workshops/index.rst",
]


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = "sphinx_immaterial"
# html_theme = "sphinx_book_theme"
# html_theme = "sphinx_rtd_theme"
# html_theme_options = {'page_width': 'auto'}

#html_theme_options = {
#    "repository_url": "https://github.com/nextpyp",
#    "use_repository_button": True,
#    "use_issues_button": False,
#    "repository_branch": "master",
#    "use_fullscreen_button": True,
#    "navbar_end": ["theme-switcher", "navbar-icon-links"],
#    # NOTE: `content_width` is not supported by `sphinx_book_theme`, gives console warning
#    # "content_width": "1200px"
#}

html_theme_options = { 
                      # Keep every section in the current tab expanded, including
                      # the ones that do not contain the page being read. When
                      # this is true, those sections are reduced to a heading
                      # and their pages disappear from the sidebar.
                      "globaltoc_collapse": False,
                      # Disable the theme's Google Fonts integration: it downloads web
                      # fonts at build time into a user cache, which would make the
                      # docs build depend on network access to fonts.googleapis.com.
                      # The font stacks are set instead in _static/brand.css.
                      "font": False,
                      # The exact brand colors are set per color scheme in
                      # _static/brand.css; these named palettes only pick the
                      # light/dark base and wire up the toggle.
                      "palette": [
                            {
                                "media": "(prefers-color-scheme: light)",
                                "scheme": "default",
                                "primary": "blue",
                                "accent": "blue",
                                "toggle": {
                                    "icon": "octicons/sun-24",
                                    "name": "Switch to dark mode",
                                },
                            },
                            {
                                "media": "(prefers-color-scheme: dark)",
                                "scheme": "slate",
                                "primary": "blue",
                                "accent": "blue",
                                "toggle": {
                                    "icon": "octicons/moon-24",
                                    "name": "Switch to light mode",
                                },
                            },
                        ],
                      # "navigation.expand" stays off. navigation.tabs already hides
                      # the other top-level tabs, and navigation.sections shows each
                      # section's pages once globaltoc_collapse leaves them in the
                      # tree. navigation.expand would also open every nested page
                      # outline.
                      # Section landing pages need no feature flag: unlike
                      # mkdocs-material's "navigation.indexes", sphinx-immaterial treats
                      # non-leaf documents as the normal case.
                      "features": [
                            #"navigation.path",
                            "announce.dismiss",
                            "navigation.tabs",
                            "navigation.tabs.sticky",
                            "navigation.sections",
                            # "navigation.instant",
                            # "header.autohide",
                            "navigation.top",
                            # "navigation.tracking",
                            "search.highlight",
                            "search.share",
                            "search.suggest",
                            #"toc.integrate",
                            "toc.follow",
                            "toc.sticky",
                            "content.tabs.link",
                            "content.code.annotate",
                        ],
                      "repo_url": "https://github.com/nextpyp/pyp", 
                      "site_url": "https://nextpyp.app", 
                      "icon": {
                            "logo": "_static/nextPYP_logo_white.svg",
                            "url": "https://nextpyp.app", 
                        },
                      "repo_name": "nextPYP",
                      "version_dropdown": True,
                        "version_info": [
                            {"version": "../latest/docs", "title": "latest", "aliases": ["0.7.4"]},
                            {"version": "../0.7.4/docs", "title": "0.7.4", "aliases": ["latest"]},
                            {"version": "../0.7.3/docs", "title": "0.7.3", "aliases": []},
                            {"version": "../0.7.2/docs", "title": "0.7.2", "aliases": []},
                            {"version": "../0.7.1/docs", "title": "0.7.1", "aliases": []},
                            {"version": "../0.7.0/docs", "title": "0.7.0", "aliases": []},
                            {"version": "../0.6.5/docs", "title": "0.6.5", "aliases": []},
                            {"version": "../0.6.4/docs", "title": "0.6.4", "aliases": []},
                            {"version": "../0.6.3/docs", "title": "0.6.3", "aliases": []},
                            {"version": "../0.6.2/docs", "title": "0.6.2", "aliases": []},
                            {"version": "../0.6.1/docs", "title": "0.6.1", "aliases": []},
                            {"version": "../0.6.0/docs", "title": "0.6.0", "aliases": []},
                            {"version": "../0.5.3/docs", "title": "0.5.3", "aliases": []},
                            {"version": "../0.5.2/docs", "title": "0.5.2", "aliases": []},
                            {"version": "../0.5.1/docs", "title": "0.5.1", "aliases": []},
                            {"version": "../0.5.0/docs", "title": "0.5.0", "aliases": []},
                        ],
                      "social": [
                            {
                                "icon": "fontawesome/brands/github",
                                "link": "https://github.com/nextpyp",
                                "name": "Source on github.com",
                            },
                        ],
                      }

# The Material header is always filled with the primary color, which is dark in both
# color schemes, so the white logo variant is the correct one for light and dark alike.
html_logo = "_static/nextPYP_logo_white.svg"

# Used as the suffix of every browser tab title and in search results.
html_title = "nextPYP"

# Keep the footer quiet: Sphinx/theme attribution is redundant next to the custom
# version / cite / lab line in _templates/layout.html.
html_show_sphinx = False

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ["_static"]

html_css_files = [
    "https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.6.0/css/all.min.css",
    "brand.css",
    "landing.css",
]

# define custom admonition
sphinx_immaterial_custom_admonitions = [
    {
        "name": "nextpyp",
        # the blue used in the nextPYP logo, matching --nextpyp-blue in brand.css
        "color": (5, 124, 255),
        "icon": "fontawesome/regular/note-sticky",
    },
]

# Resolve function for linkcode extension.
# Thanks to https://github.com/materialsproject/pymatgen/blob/master/docs_rst/conf.py#L324
# Which is based on https://github.com/Lasagne/Lasagne/blob/master/docs/conf.py
def linkcode_resolve(domain, info):
    def find_source():
        # try to find the file and line number, based on code from numpy:
        # https://github.com/numpy/numpy/blob/master/doc/source/conf.py#L286
        obj = sys.modules[info["module"]]
        for part in info["fullname"].split("."):
            obj = getattr(obj, part)
        from inspect import getsourcefile, getsourcelines, unwrap
        import os

        obj = unwrap(obj) # unwrap obj nested in decorators
        fn = getsourcefile(obj)
        fn = os.path.relpath(fn, start=MAIN_DIR)
        source, lineno = getsourcelines(obj)
        return fn, lineno, lineno + len(source) - 1

    if domain != "py" or not info["module"]:
        return None

    try:
        filename = "src/%s#L%d-%d" % find_source()
    except:
        filename = info["module"].replace(".", "/") + ".py"

    return "https://gitlab.cs.duke.edu/bartesaghilab/pyp/-/blob/master/%s" % filename
