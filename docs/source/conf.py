from metaperceptron import __version__

project = "metaperceptron"
copyright = "2023, Thieu"
author = "Thieu"
version = release = __version__

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]
exclude_patterns = ["pages/tutorial/*"]
napoleon_use_ivar = True
html_theme = "sphinx_rtd_theme"
highlight_language = "python"
