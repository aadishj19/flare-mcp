"""Sphinx configuration for the flare-mcp documentation site."""

project = "flare-mcp"
author = "Aadish Joshi"
copyright = "2026, Aadish Joshi"

extensions = ["myst_parser"]
source_suffix = {".md": "markdown"}
exclude_patterns = ["_build"]

# Gives every heading down to level 3 an anchor, so a later page can link to a tool's section.
myst_heading_anchors = 3

html_theme = "sphinx_rtd_theme"
html_title = "flare-mcp"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
