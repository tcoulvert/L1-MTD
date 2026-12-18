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

def sumPtIso(l1mu_matched_l1trk: ak.Array, deltat_cut: float=-1., deltaz_cut: float=-1):
    mask = utils.objmask(l1mu_matched_l1trk)
    if deltat_cut > 0: mask = mask & (l1mu_matched_l1trk['deltat'] < deltat_cut)
    if deltaz_cut > 0: mask = mask & (l1mu_matched_l1trk['deltaz'] < deltat_cut)
    l1mu_matched_l1trk = l1mu_matched_l1trk[mask]
    sumptiso = ak.from_regular(ak.concatenate([
        ak.sum(l1mu_matched_l1trk['trk'].pt[l1mu_matched_l1trk['mu'].idx == muidx], axis=-1)[:, np.newaxis]
        for muidx in np.unique(utils.flatnp(l1mu_matched_l1trk['mu'].idx))
    ], axis=1))
    hasmuidx = ak.from_regular(ak.concatenate([
        ak.any(l1mu_matched_l1trk['mu'].idx == muidx, axis=-1)[:, np.newaxis]
        for muidx in np.unique(utils.flatnp(l1mu_matched_l1trk['mu'].idx))
    ], axis=1))
    return sumptiso[hasmuidx]