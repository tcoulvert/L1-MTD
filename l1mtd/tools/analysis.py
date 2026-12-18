import re
from collections.abc import Callable
from typing import Optional, Union

import awkward as ak
import numpy as np
import numba as nb
import uproot
import vector

from . import utils

vector.register_awkward()
######################################################

FILL_VALUE = -999.
######################################################

def sumPtIso(l1mu_matched_l1trk: ak.Array, deltat_cut: float=-1., deltaz_cut: float=-1, **kwargs):
    mask = utils.objmask(l1mu_matched_l1trk)
    if deltat_cut > 0: mask = mask & (l1mu_matched_l1trk['deltat'] < deltat_cut)
    if deltaz_cut > 0: mask = mask & (l1mu_matched_l1trk['deltaz'] < deltat_cut)
    l1mu_matched_l1trk = l1mu_matched_l1trk[mask]
    if len(np.unique(utils.flatnp(l1mu_matched_l1trk['mu'].idx))) == 0:
        return ak.values_astype(l1mu_matched_l1trk['mu'].idx, "float64")
    sumptiso = utils.innerSlim(
        lambda muidx: ak.sum(l1mu_matched_l1trk['trk'].pt[l1mu_matched_l1trk['mu'].idx == muidx], axis=-1),
        np.unique(utils.flatnp(l1mu_matched_l1trk['mu'].idx))
    )
    hasmuidx = utils.innerSlim(
        lambda muidx: ak.any(l1mu_matched_l1trk['mu'].idx == muidx, axis=-1),
        np.unique(utils.flatnp(l1mu_matched_l1trk['mu'].idx))
    )
    return sumptiso[hasmuidx]

def sumPtRelIso(l1mu_matched_l1trk: ak.Array, **kwargs):
    sumptiso = sumPtIso(l1mu_matched_l1trk, **kwargs)
    pt = utils.innerSlim(
        lambda muidx: ak.mean(l1mu_matched_l1trk['mu'].pt[l1mu_matched_l1trk['mu'].idx == muidx], axis=-1),
        np.unique(utils.flatnp(l1mu_matched_l1trk['mu'].idx))
    )
    hasmuidx = utils.innerSlim(
        lambda muidx: ak.any(l1mu_matched_l1trk['mu'].idx == muidx, axis=-1),
        np.unique(utils.flatnp(l1mu_matched_l1trk['mu'].idx))
    )
    return sumptiso / pt[hasmuidx]