import re
from typing import Optional

import awkward as ak
import numpy as np
import vector

from . import utils

vector.register_awkward()
######################################################

def cutflow(func):
    def wrapper(events: ak.Array, cutflows: Optional[dict[str, dict]]=None, **kwargs):
        arr, cut_sequence, objectId = func(events, **kwargs)

        mask = utils.objmask(arr)  # Assumes arr has fields
        if cutflows is not None: utils.add_cut(cutflows, objectId, mask, 'before selections')
        for cut_mask, label in cut_sequence:
            mask = mask & cut_mask
            if cutflows is not None: mask = utils.add_cut(cutflows, objectId, mask, label)
        return ak.with_field(arr[mask], ak.local_index(arr[mask]), 'idx')
    return wrapper

############################
## SINGLE OBJECTS ##
@cutflow
def getGoodL1mu(events: ak.Array, **kwargs):
    l1mu = utils.zipFields(events, re.compile('\AL1GTgmtTkMuon_'), with_name='Momentum3D')
    cut_sequence = [
        (l1mu.pt > 10, 'after requiring L1 pt above threshold'),
        (np.abs(l1mu.eta) < 2.4, 'after requiring L1 eta within acceptance'),
    ]
    return l1mu, cut_sequence, 'L1mu'

@cutflow
def getGoodL1trk(events: ak.Array, **kwargs):
    l1trk = utils.zipFields(events, re.compile('\ALevel1TTTrack_'), with_name='Momentum3D')
    cut_sequence = []
    return l1trk, cut_sequence, 'L1trk'

@cutflow
def getGoodL1vtx(events: ak.Array, **kwargs):
    l1vtx = utils.zipFields(events, re.compile('\AL1PV_'))
    l1vtx['z'] = l1vtx['z0']
    cut_sequence = [
        (l1vtx.z0 > -32, 'after requiring L1 z above default value'),
    ]
    return l1vtx, cut_sequence, 'L1vtx'

@cutflow
def getGoodHLTtrk(events: ak.Array, **kwargs):
    hlttrk = utils.zipFields(events, re.compile('\AhltGeneralTrack_'), with_name='Momentum4D')
    hlttrk['t'] = hlttrk['t0safe'] * 1_000  # convert from ns to ps
    hlttrk['sigmat'] = hlttrk['sigmat0safe'] * 1_000  # convert from ns to ps
    cut_sequence = [
        (hlttrk['sigmat0safe'] > 0, 'after requiring positive sigmat0'),
        (hlttrk['mtdQualMVA'] > 0.5, 'after requiring MTD MVA above threshold'),
    ]
    return hlttrk, cut_sequence, 'HLTtrk'

@cutflow
def getGoodHLTvtx(events: ak.Array, onlyPV: bool=False, **kwargs):
    hltvtx = utils.zipFields(events, re.compile('\AhltPrimaryVertex4D_'), with_name='Momentum4D')
    hltvtx['t'] = hltvtx['t'] * 1_000  # convert from ns to ps
    hltvtx['sigmat'] = hltvtx['tError'] * 1_000  # convert from ns to ps
    cut_sequence = [
        (hltvtx['isGood'] > 0, 'after requiring HLT vertex \'isGood\''),
    ]
    if onlyPV:
        cut_sequence.append(
            (hltvtx['sumpt2'] == ak.max(hltvtx['sumpt2'], axis=1), 'after requiring HLT vertex must be PV'),
        )
    return hltvtx, cut_sequence, 'HLTvtx'

@cutflow
def getGenmu(events: ak.Array, status: list[int]=[], NOTstatus: list[int]=[], **kwargs):
    genpart = utils.zipFields(events, re.compile('\AGenPart_'), with_name='Momentum4D')
    genmu_mask = (np.abs(genpart['pdgId']) == 13)
    for flag in status: genmu_mask = genmu_mask & ((genpart['statusFlags'] & flag) == flag)
    for NOTflag in NOTstatus: genmu_mask = genmu_mask & ~((genpart['statusFlags'] & NOTflag) == NOTflag)
    genmu = genpart[genmu_mask]
    cut_sequence = []
    return genmu, cut_sequence, 'Genmu'

############################
## MATCHED OBJECTS ##
@cutflow
def getL1muMatchedHLTtrk(events: ak.Array, l1mu: Optional[ak.Array]=None, hlttrk: Optional[ak.Array]=None, anti: bool=False, **kwargs):
    if l1mu is None: l1mu = getGoodL1mu(events, **kwargs)
    if hlttrk is None: hlttrk = getGoodHLTtrk(events, **kwargs)
    l1mu_matched_hlttrk = utils.matchArrays(
        l1mu, hlttrk, utils.nbminDR, 
        worstD=lambda DRs: ((DRs < 0.1) == (True if not anti else False)), 
        array2fields={'t': 't', 'sigmat': 'sigmat', 'idx': 'hltidx'}, **kwargs
    )
    cut_sequence = []
    return l1mu_matched_hlttrk, cut_sequence, 'L1mu matched-to HLTtrk'

@cutflow
def getL1trkMatchedHLTtrk(events: ak.Array, l1trk: Optional[ak.Array]=None, hlttrk: Optional[ak.Array]=None, anti: bool=False, **kwargs):
    if l1trk is None: l1trk = getGoodL1trk(events, **kwargs)
    if hlttrk is None: hlttrk = getGoodHLTtrk(events, **kwargs)
    l1trk_matched_hlttrk = utils.matchArrays(
        l1trk, hlttrk, utils.nbminDR,
        worstD=lambda DRs: ((DRs < 0.1) == (True if not anti else False)), 
        array2fields={'t': 't', 'sigmat': 'sigmat', 'idx': 'hltidx'}, **kwargs
    )
    cut_sequence = []
    return l1trk_matched_hlttrk, cut_sequence, 'L1trk matched-to HLTtrk'

@cutflow
def getL1vtxMatchedHLTvtx(events: ak.Array, l1vtx: Optional[ak.Array]=None, hltvtx: Optional[ak.Array]=None, anti: bool=False, **kwargs):
    if l1vtx is None: l1vtx = getGoodL1vtx(events, **kwargs)
    if hltvtx is None: hltvtx = getGoodHLTvtx(events, **kwargs)
    l1vtx_matched_hltvtx = utils.matchArrays(
        l1vtx, hltvtx, utils.nbminDz, 
        worstD=lambda Dzs: ((Dzs < 0.2) == (True if not anti else False)), 
        array2fields={'t': 't', 'x': 'x', 'y': 'y', 'sigmat': 'sigmat', 'idx': 'hltidx'}, with_name='Momentum4D', **kwargs
    )
    cut_sequence = []
    return l1vtx_matched_hltvtx, cut_sequence, 'L1vtx matched-to HLTvtx'

@cutflow
def getL1muMatchedGenmu(events: ak.Array, l1mu: Optional[ak.Array]=None, genmu: Optional[ak.Array]=None, anti: bool=False, **kwargs):
    if l1mu is None: l1mu = getGoodL1mu(events, **kwargs)
    if genmu is None: genmu = getGenmu(events, **kwargs)
    l1mu_matched_genmu = utils.matchArrays(
        l1mu, genmu, utils.nbminDR, 
        worstD=lambda DRs: ((DRs < 0.1) == (True if not anti else False)), **kwargs
    )
    cut_sequence = []
    return l1mu_matched_genmu, cut_sequence, f'L1mu matched-to Genmu'

############################
## CARTESIAN OBJECTS ##
@cutflow
def getL1muMatchedL1vtx(events: ak.Array, l1mu: Optional[ak.Array]=None, l1vtx: Optional[ak.Array]=None, anti: bool=False, **kwargs):
    if l1mu is None: l1mu = getL1muMatchedHLTtrk(events, **kwargs)
    if l1vtx is None: l1vtx = getL1vtxMatchedHLTvtx(events, **kwargs)
    l1mu_matched_l1vtx = ak.cartesian({'mu': l1mu, 'vtx': l1vtx})
    l1mu_matched_l1vtx['deltat'] = utils.safeOp(
        np.abs(l1mu_matched_l1vtx['mu'].t - l1mu_matched_l1vtx['vtx'].t),
        l1mu_matched_l1vtx['mu'], l1mu_matched_l1vtx['vtx'].t
    )
    l1mu_matched_l1vtx['signift'] = utils.safeOp(
        l1mu_matched_l1vtx['deltat'] / utils.quadsum(l1mu_matched_l1vtx['mu']['sigmat'], l1mu_matched_l1vtx['vtx']['sigmat']),
        l1mu_matched_l1vtx['mu'], l1mu_matched_l1vtx['vtx'].t
    )
    cut_sequence = []
    return l1mu_matched_l1vtx, cut_sequence, f'L1mu matched-to L1vtx'

@cutflow
def getL1muMatchedL1trk(events: ak.Array, l1mu: Optional[ak.Array]=None, l1trk: Optional[ak.Array]=None, anti: bool=False, **kwargs):
    if l1mu is None: l1mu = getL1muMatchedHLTtrk(events, **kwargs)
    if l1trk is None: l1trk = getL1trkMatchedHLTtrk(events, badIdxs=l1mu['hltidx'], **kwargs)
    l1mu_matched_l1trk = ak.cartesian({'mu': l1mu, 'trk': l1trk})
    l1mu_matched_l1trk['deltaR'] = l1mu_matched_l1trk['mu'].deltaR(l1mu_matched_l1trk['trk'])
    l1mu_matched_l1trk['deltat'] = utils.safeOp(
        np.abs(l1mu_matched_l1trk['mu'].t - l1mu_matched_l1trk['trk'].t),
        l1mu_matched_l1trk['mu'], l1mu_matched_l1trk['trk'].t
    )
    l1mu_matched_l1trk['signift'] = utils.safeOp(
        l1mu_matched_l1trk['deltat'] / utils.quadsum(l1mu_matched_l1trk['mu']['sigmat'], l1mu_matched_l1trk['trk']['sigmat']),
        l1mu_matched_l1trk['mu'], l1mu_matched_l1trk['trk'].t
    )
    l1mu_matched_l1trk['deltaz'] = utils.safeOp(
        np.abs(l1mu_matched_l1trk['mu'].z0 - l1mu_matched_l1trk['trk'].z0),
        l1mu_matched_l1trk['mu'], l1mu_matched_l1trk['trk'].t
    )
    cut_sequence = [
        (l1mu_matched_l1trk['deltaR'] < 0.3, 'after requiring L1 tracks within L1 muon Isolation cone')
    ]
    return l1mu_matched_l1trk, cut_sequence, f'L1mu matched-to L1trk'