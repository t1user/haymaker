# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sphinx_helpers import (
    PublicTypeFormatter,
    link_viewcode_to_signatures,
)  # noqa: E402

project = "Haymaker"
copyright = "2025, t1user"
author = "t1user"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",  # Extracts docstrings
    "sphinx.ext.napoleon",  # Supports Google/NumPy-style docstrings
    "sphinx.ext.viewcode",  # Adds links to source code
    "sphinx_autodoc_typehints",  # Generates typehints
    "sphinx.ext.extlinks",
    "sphinx.ext.intersphinx",  # Refer to other projects docs
    "sphinxarg.ext",  # Support for argparse
    "sphinx.ext.autosectionlabel",  # Refer to sections using their title
]

templates_path = ["_templates"]
exclude_patterns: list[str] = []
autosectionlabel_prefix_document = True
always_use_bars_union = True
typehints_formatter = PublicTypeFormatter()
autodoc_type_aliases = {
    "pd.DataFrame": "pandas.DataFrame",
    "pd.Series": "pandas.Series",
}


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "furo"
# html_static_path = ["_static"]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "pandas": ("https://pandas.pydata.org/pandas-docs/stable/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "eventkit": ("https://eventkit.readthedocs.io/en/latest", None),
    "ib_insync": ("https://ib-insync.readthedocs.io/", None),
}

github_url = "https://github.com/t1user/haymaker"


def setup(app) -> None:
    app.connect("html-page-context", link_viewcode_to_signatures)
