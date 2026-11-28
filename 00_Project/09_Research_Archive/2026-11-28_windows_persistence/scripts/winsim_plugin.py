"""Approximate the Windows code paths of NOVA persistence on Linux (no fcntl, no dir handles)."""
import pytest
import nova_layer.adapters.persistence.durability as d
import nova_layer.adapters.persistence.directory_lease as dl
import nova_layer.adapters.persistence.project_package_lease as pl
d.fcntl = None; dl.fcntl = None; pl.fcntl = None
dl._HANDLE_RELATIVE_REMOVAL_SUPPORTED = False
