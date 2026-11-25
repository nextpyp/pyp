"""Gives the package its version, which pyproject.toml declares as dynamic.

The nextPYP version is written in one place, nextpyp.toml beside this file. pyp reads it there
when it runs, the website and the nextpyp command when they are built, the documentation when
it is built, and this file when the package is. Everything else about the package is in
pyproject.toml.
"""
import pathlib
import re

from setuptools import setup

source = pathlib.Path(__file__).resolve().parent / "nextpyp.toml"
found = re.search(r'^version[ \t]*=[ \t]*"([^"]+)"', source.read_text(), re.MULTILINE)
if found is None:
    raise SystemExit("%s has no line of the form: version = \"1.2.3\"" % source)

setup(version=found.group(1))
