"""Nuke integration for NOVA Layer exports.

Add this directory to NUKE_PATH. ``menu.py`` registers the NOVA Layer menu and
``nova_nuke.py`` builds node graphs using only the Python standard library, so
it runs inside Nuke's own interpreter (Python 3.7+) without NOVA dependencies.
"""
