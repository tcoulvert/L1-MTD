import re
from typing import Optional

import awkward as ak
import numpy as np
import vector
from matplotlib import rcParams

import utils

vector.register_awkward()
######################################################

FILL_VALUE = -999.
CUTFLOWS = {}
REQUIRED_FIELDS = ['event', 'L1GTgmtTkMuon_*', 'Level1TTTrack_*', 'hltGeneralTrack_*', 'GenPart_*', 'L1PV_*', 'hltPrimaryVertex4D_*']
######################################################

def cutflow(func):
    def wrapper(events: ak.Array, cutflows: Optional[dict[str, dict]]=None, **kwargs):
        arr, cut_sequence, objectId = func(events, **kwargs)

        mask = ak.ones_like(arr[arr.fields[0]], dtype=bool)  # Assumes arr has fields
        if cutflows is not None: utils.add_cut(cutflows, objectId, mask, 'before selections')
        for cut_mask, label in cut_sequence:
            mask = mask & cut_mask
            if cutflows is not None: mask = utils.add_cut(CUTFLOWS, objectId, mask, label)
        return ak.with_field(arr[mask], ak.local_index(arr[mask]), 'idx')
    return wrapper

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
    l1vtx = utils.zipFields(events, re.compile('\AL1PV_'), with_name='Momentum3D')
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
def getGenmu(events: ak.Array, type_: str='prompt', **kwargs):
    type_ = re.sub('', '[^a-z]', type_.lower())
    assert type_ in {'prompt', 'nonprompt', 'nonpv'}, f"Only allowed options for gen muons (currently) are: prompt, non-prompt, non-pv (case and non-alphabetical character insensitive). You provided {type_}."
    genpart = utils.zipFields(events, re.compile('\AGenPart_'), with_name='Momentum4D')
    genmu_mask = (np.abs(genpart['pdgId']) == 13)
    if type_ == 'prompt':
        for flag in [1, 128, 4096]: genmu_mask = genmu_mask & ((genpart['statusFlags'] & flag) == flag)
    elif type_ == 'nonprompt':
        genmu_mask = genmu_mask & ~((genpart['statusFlags'] & 1) == 1)
        for flag in [128, 4096]: genmu_mask = genmu_mask & ((genpart['statusFlags'] & flag) == flag)
    elif type_ == 'nonpv':
        genmu_mask = genmu_mask & ~((genpart['statusFlags'] & 128) == 128)
    genmu = genpart[genmu_mask]
    cut_sequence = []
    return genmu, cut_sequence, 'Genmu'

@cutflow
def getL1muMatchedHLTtrk(events: ak.Array, l1mu: Optional[ak.Array]=None, hlttrk: Optional[ak.Array]=None, **kwargs):
    if l1mu is None: l1mu = getGoodL1mu(events, **kwargs)
    if hlttrk is None: hlttrk = getGoodHLTtrk(events, **kwargs)
    l1mu_matched_hlttrk = utils.matchArrays(
        l1mu, hlttrk, utils.nbminDR, 
        worstD=lambda DRs: (DRs < 0.1), 
        array2fields={'t': 't', 'sigmat': 'sigmat', 'idx': 'hltidx'}
    )
    cut_sequence = []
    return l1mu_matched_hlttrk, cut_sequence, 'L1mu matched-to HLTtrk'

@cutflow
def getL1trkMatchedHLTtrk(events: ak.Array, l1trk: Optional[ak.Array]=None, hlttrk: Optional[ak.Array]=None, **kwargs):
    if l1trk is None: l1trk = getGoodL1trk(events, **kwargs)
    if hlttrk is None: hlttrk = getGoodHLTtrk(events, **kwargs)
    l1trk_matched_hlttrk = utils.matchArrays(
        l1trk, hlttrk, utils.nbminDR,
        worstD=lambda DRs: (DRs < 0.1), 
        array2fields={'t': 't', 'sigmat': 'sigmat', 'idx': 'hltidx'}, **kwargs
    )
    cut_sequence = []
    return l1trk_matched_hlttrk, cut_sequence, 'L1trk matched-to HLTtrk'

@cutflow
def getL1vtxMatchedHLTvtx(events: ak.Array, l1vtx: Optional[ak.Array]=None, hltvtx: Optional[ak.Array]=None, **kwargs):
    if l1vtx is None: l1vtx = getGoodL1vtx(events, **kwargs)
    if hltvtx is None: hltvtx = getGoodHLTvtx(events, **kwargs)
    l1vtx_matched_hltvtx = utils.matchArrays(
        l1vtx, hltvtx, utils.nbminDz, 
        worstD=lambda Dzs: (Dzs < 0.2), 
        array2fields={'t': 't', 'x': 'x', 'y': 'y', 'sigmat': 'sigmat', 'idx': 'hltidx'}, **kwargs
    )
    cut_sequence = []
    return l1vtx_matched_hltvtx, cut_sequence, 'L1vtx matched-to HLTvtx'

@cutflow
def getL1muMatchedGenmu(events: ak.Array, l1mu: Optional[ak.Array]=None, genmu: Optional[ak.Array]=None, **kwargs):
    if l1mu is None: l1mu = getGoodL1mu(events, **kwargs)
    if genmu is None: genmu = getGenmu(events, **kwargs)
    l1mu_matched_genmu = utils.matchArrays(
        l1mu, genmu, utils.nbminDR, 
        worstD=lambda DRs: (DRs < 0.1),
    )
    cut_sequence = []
    return l1mu_matched_genmu, cut_sequence, f'L1mu matched-to Genmu ({"prompt" if "type_" not in kwargs else kwargs["type_"]})'
    