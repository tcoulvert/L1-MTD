import argparse
import json
import os
import re
from typing import Optional

import awkward as ak
import numpy as np
import numba as nb
import matplotlib.pyplot as plt
import mplhep as hep
import uproot
import vector
from matplotlib import rcParams

import utils

hep.style.use(hep.style.ROOT)
vector.register_awkward()
parser = argparse.ArgumentParser()
parser.add_argument(
    'root_files', metavar='root-files', 
    help='\',\' delimited list of ROOT files (including glob syntax) to use'
)
parser.add_argument(
    'plot_dir', metavar='plot-dir', 
    help='Path to output directory for plots (if it doesn\'t exist it will be created)'
)
parser.add_argument(
    '--load-method', default='needed-at-once', type=str,
    help='Method describing how to load root files. Default loads all necessary columns of all files at once'
)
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
    

# def main(files: list[str], plot_dir: str, load_method: str):
#     events = utils.load_uproot(files, load_method, filter_name=REQUIRED_FIELDS)
#     event_mask = utils.add_cut(CUTFLOWS, 'Event', np.ones(ak.num(events['event'], axis=0), dtype=bool), 'N. events before selections')

#     ############################
#     ## OBJECTS ##
#     # L1 Global Tracker Muons
#     l1mu = utils.zipFields(events, re.compile('\AL1GTgmtTkMuon_'), with_name='Momentum3D')
    
#     # L1 Tracks
#     l1tk = utils.zipFields(events, re.compile('\ALevel1TTTrack_'), with_name='Momentum3D')
    
#     # HLT Tracks
#     hlttk = utils.zipFields(events, re.compile('\AhltGeneralTrack_'), with_name='Momentum4D')
#     hlttk['t'] = hlttk['t0safe'] * 1_000  # convert from ns to ps
#     hlttk['sigmat'] = hlttk['sigmat0safe'] * 1_000  # convert from ns to ps
    
#     # All (interesting) generator particles
#     genpart = utils.zipFields(events, re.compile('\AGenPart_'), with_name='Momentum4D')
    
#     # Generator Muons
#     # Prompt
#     genmu_mask = (np.abs(genpart['pdgId']) == 13)
#     promptmu_mask = genmu_mask
#     for flag in [1, 128, 4096]: promptmu_mask = promptmu_mask & ((genpart['statusFlags'] & flag) == flag)
#     gen_promptmu = genpart[promptmu_mask]
#     # Non-prompt
#     nonpromptmu_mask = genmu_mask & ~((genpart['statusFlags'] & 1) == 1)
#     for flag in [128, 4096]: nonpromptmu_mask = nonpromptmu_mask & ((genpart['statusFlags'] & flag) == flag)
#     gen_nonpromptmu = genpart[nonpromptmu_mask]
#     # Non-PV
#     nonpvmu_mask = genmu_mask & ~((genpart['statusFlags'] & 128) == 128)
#     gen_nonpvmu = genpart[nonpvmu_mask]
    
#     # L1 Primary Vertices (PVs)
#     l1vtx = utils.zipFields(events, re.compile('\AL1PV_'))
#     l1vtx['z'] = l1vtx['z0']
    
#     # HLT Vertices
#     hltvtx = utils.zipFields(events, re.compile('\AhltPrimaryVertex4D_'), with_name='Momentum4D')
#     hltvtx['t'] = hltvtx['t'] * 1_000  # convert from ns to ps
#     hltvtx['sigmat'] = hltvtx['tError'] * 1_000  # convert from ns to ps

#     ############################
#     ## OBJECT SELECTIONS ##
#     # L1 muon
#     l1mu_mask = np.ones_like(l1mu.pt, dtype=bool)
#     l1mu_mask = utils.add_cut(CUTFLOWS, "L1mu", l1mu_mask, l1mu_mask, 'N. L1 muons before any selections')
#     l1mu_cut_sequence = [
#         (l1mu.pt > 10, 'N. L1 muons after requiring L1 pt above threshold'),
#         (np.abs(l1mu.eta) < 2.4, 'N. L1 muons after requiring L1 eta within acceptance'),
#     ]
#     for cut_mask, label in l1mu_cut_sequence:
#         l1mu_mask = utils.add_cut(CUTFLOWS, "L1mu", l1mu_mask, cut_mask, label)
#     good_l1mu = l1mu[l1mu_mask]
#     # HLT track
#     hlttk_mask = np.ones_like(hlttk['sigmat0safe'], dtype=bool)
#     hlttk_mask = utils.add_cut(CUTFLOWS, "HLTtrk", hlttk_mask, hlttk_mask, 'N. HLT tracks before any selections')
#     hlttk_cut_sequence = [
#         (hlttk['sigmat0safe'] > 0, 'N. HLT tracks after requiring positive sigmat0'),
#         (hlttk['mtdQualMVA'] > 0.5, 'N. HLT tracks after requiring MTD MVA above threshold'),
#     ]
#     for cut_mask, label in hlttk_cut_sequence:
#         hlttk_mask = utils.add_cut(CUTFLOWS, "HLTtrk", hlttk_mask, cut_mask, label)
#     good_hlttk = ak.with_field(hlttk[hlttk_mask], ak.local_index(hlttk[hlttk_mask], axis=1), 'idx')
#     # L1 vertex
#     l1vtx_mask = np.ones_like(l1vtx.z0, dtype=bool)
#     l1vtx_mask = utils.add_cut(CUTFLOWS, "L1vtx", l1vtx_mask, l1vtx_mask, 'N. L1 vertices before any selections')
#     l1vtx_cut_sequence = [
#         (l1vtx.z0 > -32, 'N. L1 vertices after requiring L1 z above default value'),
#     ]
#     for cut_mask, label in l1vtx_cut_sequence:
#         l1vtx_mask = utils.add_cut(CUTFLOWS, "L1vtx", l1vtx_mask, cut_mask, label)
#     good_l1vtx = l1vtx[l1vtx_mask]
#     # HLT vertex
#     hltvtx_mask = np.ones_like(hltvtx.isGood, dtype=bool)
#     hltvtx_mask = utils.add_cut(CUTFLOWS, "HLTvtx", hltvtx_mask, hltvtx_mask, 'N. HLT vertices before any selections')
#     hltvtx_cut_sequence = [
#         (hltvtx.isGood > 0, 'N. HLT vertices after requiring HLT vertex \'isGood\''),
#     ]
#     for cut_mask, label in hltvtx_cut_sequence:
#         hltvtx_mask = utils.add_cut(CUTFLOWS, "HLTvtx", hltvtx_mask, cut_mask, label)
#     good_hltvtx = ak.with_field(hltvtx[hltvtx_mask], ak.local_index(hltvtx[hltvtx_mask], axis=1), 'idx')
#     hardest_hltvtx = ak.singletons(ak.firsts(good_hltvtx[ak.argsort(good_hltvtx['sumpt2'], axis=1)], axis=-1), axis=-1)

#     ############################
#     ## L1 Muon - HLT Track  ##
#     # Find matched L1 muons and HLT tracks (require at least 1 per-event)
#     l1mu_hlttk_matched_muons = utils.matchArrays(
#         good_l1mu, good_hlttk, utils.nbminDR, 
#         worstD=lambda DRs: (DRs < 0.1), 
#         array2fields={'t': 't', 'sigmat': 'sigmat', 'idx': 'hltidx'}
#     )
#     utils.add_cut(
#         CUTFLOWS, "L1mu", np.ones_like(l1mu_hlttk_matched_muons.pt, dtype=bool), 
#         'N. L1 muons after requiring L1 muon matched to a good HLT track', bypass_singular=True
#     )

#     ############################
#     ## L1 Track - HLT Track  ##
#     # Find matched L1 tracks and HLT tracks
#     l1tk_hlttk_matched_tracks = utils.matchArrays(
#         l1tk, good_hlttk, utils.nbminDR, 
#         badIdxs=l1mu_hlttk_matched_muons['hltidx'],
#         worstD=lambda DRs: (DRs < 0.1), 
#         array2fields={'t': 't', 'sigmat': 'sigmat', 'idx': 'hltidx'}
#     )
#     utils.add_cut(CUTFLOWS, "L1trk", np.ones_like(l1tk.pt, dtype=bool), 'N. L1 tracks before any selections')
#     utils.add_cut(
#         CUTFLOWS, "L1trk", np.ones_like(l1tk_hlttk_matched_tracks.pt, dtype=bool), 
#         'N. L1 tracks after requiring L1 track matched to a good HLT track other than the one matched to the L1 muon', bypass_singular=True
#     )

#     ############################
#     ## L1 vertex - HLT vertex  ##
#     # Find matched L1 vertices and HLT vertices (require at least 1 per-event)
#     l1vtx_hltvtx_matched_vtx = utils.matchArrays(
#         good_l1vtx, hardest_hltvtx, utils.nbminDz, 
#         worstD=lambda Dzs: (Dzs < 0.2), 
#         array2fields={'t': 't', 'x': 'x', 'y': 'y', 'sigmat': 'sigmat', 'idx': 'hltidx'}
#     )
#     utils.add_cut(
#         CUTFLOWS, "L1vtx", np.ones_like(l1vtx_hltvtx_matched_vtx.t, dtype=bool), 
#         'N. L1 vertices after requiring L1 vertex matched to any good HLT vertex', bypass_singular=True
#     )


#     ############################
#     ## EVENT SELECTIONS ##
#     cut_sequence = [
#         (ak.num(good_l1vtx, axis=1) > 0, 'N. events after requiring at least 1 good L1 vertex'),
#         (ak.num(hardest_hltvtx, axis=1) > 0, 'N. events after requiring at least 1 good HLT vertex'),
#         (ak.num(good_hlttk, axis=1) > 0, 'N. events after requiring at least 1 good HLT track'),
#         (ak.num(good_l1mu, axis=1) > 0, 'N. events after requiring at least 1 good L1-mu'),
#         (ak.num(gen_promptmu, axis=1) > 0, 'N. events after requiring at least 1 prompt Gen-mu'),
#         (ak.num(l1mu_hlttk_matched_muons, axis=1) > 0, 'N. events after requiring at least 1 L1 muon matched to a good HLT track'),
#         (ak.num(l1vtx_hltvtx_matched_vtx, axis=1) > 0, 'N. events after requiring at least 1 good L1 vertex matched to any good HLT vertex'),
#     ]
#     for cut_mask, label in cut_sequence:
#         event_mask = utils.add_cut(CUTFLOWS, 'Event', event_mask & cut_mask, label)

#     ############################
#     ## Real and Fake Muons  ##
#     # Find real (gen-matched) and fake muons
#     good_muons = ak.with_name(l1mu_hlttk_matched_muons[event_mask], 'Momentum4D')
#     utils.add_cut(
#         CUTFLOWS, "L1mu", np.ones_like(l1mu_hlttk_matched_muons.pt, dtype=bool), 
#         'N. L1 muons after requiring event-level selections', bypass_group=True
#     )
#     good_vertices = ak.with_name(l1vtx_hltvtx_matched_vtx[event_mask], 'Momentum4D')
#     utils.add_cut(
#         CUTFLOWS, "L1vtx", np.ones_like(l1vtx_hltvtx_matched_vtx['t'], dtype=bool), 
#         'N. L1 vertices after requiring event-level selections', bypass_group=True
#     )

#     # prompt muons
#     promptMuons = utils.matchArrays(
#         good_muons, gen_promptmu[event_mask], utils.nbminDR, 
#         worstD=lambda DRs: (DRs < 0.1),
#     )
#     utils.add_cut(
#         CUTFLOWS, "L1mu", np.ones_like(promptMuons, dtype=bool),
#         'N. L1 muons after requiring L1 muon matched to PV gen-muon', bypass_group=True
#     )
#     promptMuon_vtxs = ak.cartesian({'mu': promptMuons, 'vtx': good_vertices})
#     promptMuon_vtxs['deltat'] = promptMuon_vtxs['mu'].t - promptMuon_vtxs['vtx'].t

#     # nonprompt muons
#     nonpromptMuons = utils.matchArrays(
#         good_muons, gen_nonpromptmu[event_mask], utils.nbminDR, 
#         worstD=lambda DRs: (DRs < 0.1),
#     )
#     utils.add_cut(
#         CUTFLOWS, "L1mu", np.ones_like(nonpromptMuons, dtype=bool),
#         'N. L1 muons after requiring L1 muon matched to non-prompt gen-muon', bypass_group=True
#     )
#     nonpromptMuons_vtxs = ak.cartesian({'mu': nonpromptMuons, 'vtx': good_vertices})
#     nonpromptMuons_vtxs['deltat'] = nonpromptMuons_vtxs['mu'].t - nonpromptMuons_vtxs['vtx'].t

#     # nonPV muons
#     nonpvMuons = utils.matchArrays(
#         good_muons, gen_nonpvmu[event_mask], utils.nbminDR, 
#         worstD=lambda DRs: (DRs < 0.1),
#     )
#     utils.add_cut(
#         CUTFLOWS, "L1mu", np.ones_like(nonpvMuons, dtype=bool),
#         'N. L1 muons after requiring L1 muon matched to non-PV gen-muon', bypass_group=True
#     )
#     nonpvMuons_vtxs = ak.cartesian({'mu': nonpvMuons, 'vtx': good_vertices})
#     nonpvMuons_vtxs['deltat'] = nonpvMuons_vtxs['mu'].t - nonpvMuons_vtxs['vtx'].t

#     # Fake muons
#     fakeMuons = ak.concatenate((
#         utils.matchArrays(
#             good_muons, genmu[event_mask], utils.nbminDR, 
#             worstD=lambda DRs: (DRs >= 0.1),
#         ) for genmu in [gen_promptmu, gen_nonpromptmu, gen_nonpvmu]
#     ), axis=-1)
#     fakeMuons_vtxs = ak.cartesian({'mu': fakeMuons, 'vtx': good_vertices})
#     fakeMuons_vtxs['deltat'] = fakeMuons_vtxs['mu'].t - fakeMuons_vtxs['vtx'].t

#     # Real, PV muons with Isolation tracks
#     good_tracks = l1tk_hlttk_matched_tracks[event_mask]
#     utils.add_cut(CUTFLOWS, 
#         "L1trk", np.ones_like(l1tk_hlttk_matched_tracks['t'], dtype=bool), event_mask, 
#         'N. L1 tracks after requiring event-level selections', bypass_singular=True
#     )
#     real_Isomuons = ak.cartesian({'mu': good_muons[real_muon_mask], 'trk': good_tracks})
#     real_Isomuons['deltaR'] = real_Isomuons['mu'].deltaR(real_Isomuons['trk'])
#     real_Isomuons['deltat'] = real_Isomuons['mu'].t - real_Isomuons['trk'].t
#     real_Isomuons['deltaz'] = real_Isomuons['mu'].z0 - real_Isomuons['trk'].z0
#     real_Isomuons = real_Isomuons[(real_Isomuons['deltaR'] < 0.3)]
#     # Real, not PV muons with Isolation tracks
#     real_notPVIsomuons = ak.cartesian({'mu': good_muons[real_notPVmuon_mask], 'trk': good_tracks})
#     real_notPVIsomuons['deltat'] = real_notPVIsomuons['mu'].t - real_notPVIsomuons['trk'].t
#     real_notPVIsomuons['deltaR'] = real_notPVIsomuons['mu'].deltaR(real_notPVIsomuons['trk'])
#     real_notPVIsomuons['deltaz'] = real_notPVIsomuons['mu'].z0 - real_notPVIsomuons['trk'].z0
#     real_notPVIsomuons = real_notPVIsomuons[(real_notPVIsomuons['deltaR'] < 0.3)]
    
#     ############################
#     ## PLOTS ##
#     flatnp = lambda akarr: ak.to_numpy(ak.flatten(akarr))
#     for density in [True, False]:
#         plt.figure()
#         plt.hist(np.abs(flatnp(muon_vtxs['deltat'])), density=density, bins=50, range=(0., 1500.), label='Gen-matched & PV '+r'$\mu$', histtype='step')
#         plt.hist(np.abs(flatnp(notPVmuons_vtxs['deltat'])), density=density, bins=50, range=(0., 1500.), label='Gen-matched & Not PV '+r'$\mu$', histtype='step')
#         plt.hist(np.abs(flatnp(fake_muons['deltat'])), density=density, bins=50, range=(0., 1500.), label='Not Gen-matched '+r'$\mu$', histtype='step')
#         plt.legend()
#         plt.title(('Density ' if density else '')+r'$\Delta t^{\mu}_{vtx}$ for Real and Fake Muons')
#         plt.xlabel(r'$\Delta t^{\mu}_{vtx}$')
#         plt.ylabel('N. events')
#         plt.tight_layout()
#         plt.savefig(os.path.join(plot_dir, f"deltat_real_fake{'_density' if density else ''}.png"))

#     # pt vs. eta L1 muon - HLT track matching
#     fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(rcParams["figure.figsize"][0]*2, rcParams["figure.figsize"][1]))
#     hdenom, xbins, ybins, image_denom = ax1.hist2d(flatnp(good_l1mu.pt), flatnp(good_l1mu.eta), range=((0., 100.),(-2.4, 2.4)), bins=50)
#     ax1.set_title(f"{ak.sum(ak.num(good_l1mu, axis=1), axis=0)} "+'L1 '+r'$\mu$')
#     ax1.set_xlabel(r'$\mu_{p_T}$')
#     ax1.set_ylabel(r'$\mu_{\eta}$')
#     fig.colorbar(image_denom, ax=ax1)
#     hnum, _, _, image_num = ax2.hist2d(flatnp(l1mu_hlttk_matched_muons.pt), flatnp(l1mu_hlttk_matched_muons.eta), range=((0., 100.),(-2.4, 2.4)), bins=50)
#     ax2.set_title(f"{ak.sum(ak.num(l1mu_hlttk_matched_muons, axis=1), axis=0)} "+'L1 '+r'$\mu$'+' matched to HLT track')
#     ax2.set_xlabel(r'$\mu_{p_T}$')
#     ax2.set_ylabel(r'$\mu_{\eta}$')
#     fig.colorbar(image_num, ax=ax2)
#     fig.suptitle(r'$p_T vs. \eta$ of L1 $\mu$ with and without HLT track matching')
#     plt.tight_layout()
#     plt.savefig(os.path.join(plot_dir, f"l1mu_pt_vs_eta_with_without_match.png"))

#     # pt vs. eta L1 muon - HLT track matching efficiency
#     plt.figure(figsize=(rcParams["figure.figsize"][0]*1.2, rcParams["figure.figsize"][1]))
#     image = plt.imshow((hnum / hdenom).T, extent=[xbins[0], xbins[-1], ybins[0], ybins[-1]], aspect='auto', origin='lower')
#     plt.title(r'$p_T vs. \eta$ of L1 $\mu$ to HLT track matching efficiency')
#     plt.xlabel(r'$\mu_{p_T}$')
#     plt.ylabel(r'$\mu_{\eta}$')
#     plt.colorbar(image)
#     plt.tight_layout()
#     plt.savefig(os.path.join(plot_dir, f"matchedl1mu_pt_vs_eta_efficiency.png"))

#     # pt vs. delta t
#     plt.figure()
#     _, _, _, image = plt.hist2d(flatnp(muon_vtxs['mu'].pt), np.abs(flatnp(muon_vtxs['deltat'])), range=((0., 20.),(0., 1500.)), bins=50, label='Real (gen-matched) '+r'$\mu$')
#     plt.title('Density '+r'$\mu_{p_T} vs. \Delta t^{\mu}_{vtx}$ for Real Muons')
#     plt.xlabel(r'$\mu_{p_T}$')
#     plt.ylabel(r'$\Delta t^{\mu}_{vtx}$')
#     plt.colorbar(image)
#     plt.tight_layout()
#     plt.savefig(os.path.join(plot_dir, f"pt_vs_deltat_real_density.png"))

#     # eta vs. delta t
#     plt.figure()
#     _, _, _, image = plt.hist2d(flatnp(muon_vtxs['mu'].eta), np.abs(flatnp(muon_vtxs['deltat'])), range=((-5., 5.),(0., 1500.)), bins=50, label='Real (gen-matched) '+r'$\mu$')
#     plt.title('Density '+r'$\mu_{\eta} vs. \Delta t^{\mu}_{vtx}$ for Real Muons')
#     plt.xlabel(r'$\mu_{\eta}$')
#     plt.ylabel(r'$\Delta t^{\mu}_{vtx}$')
#     plt.colorbar(image)
#     plt.tight_layout()
#     plt.savefig(os.path.join(plot_dir, f"eta_vs_deltat_real_density.png"))

#     # t_tk vs. delta t
#     plt.figure()
#     _, _, _, image = plt.hist2d(flatnp(muon_vtxs['mu'].t), np.abs(flatnp(muon_vtxs['deltat'])), range=((-1500., 1500.),(0., 1500.)), bins=50, label='Real (gen-matched) '+r'$\mu$')
#     plt.title('Density '+r'$\mu_t vs. \Delta t^{\mu}_{vtx}$ for Real Muons')
#     plt.xlabel(r'$\mu_t$')
#     plt.ylabel(r'$\Delta t^{\mu}_{vtx}$')
#     plt.colorbar(image)
#     plt.tight_layout()
#     plt.savefig(os.path.join(plot_dir, f"ttk_vs_deltat_real_density.png"))

#     # sigmat_tk vs. delta t
#     plt.figure()
#     _, _, _, image = plt.hist2d(flatnp(muon_vtxs['mu']['sigmat']), np.abs(flatnp(muon_vtxs['deltat'])), range=((0., 50.),(0., 1500.)), bins=50, label='Real (gen-matched) '+r'$\mu$')
#     plt.title('Density '+r'$\mu_{\sigma_t} vs. \Delta t^{\mu}_{vtx}$ for Real Muons')
#     plt.xlabel(r'$\mu_{\sigma_t}$')
#     plt.ylabel(r'$\Delta t^{\mu}_{vtx}$')
#     plt.colorbar(image)
#     plt.tight_layout()
#     plt.savefig(os.path.join(plot_dir, f"sigmattk_vs_deltat_real_density.png"))

#     # t_vtx vs. delta t
#     plt.figure()
#     _, _, _, image = plt.hist2d(flatnp(muon_vtxs['vtx'].t), np.abs(flatnp(muon_vtxs['deltat'])), range=((-1500., 1500.),(0., 1500.)), bins=50, label='Real (gen-matched) '+r'$\mu$')
#     plt.title('Density '+r'$vtx_t vs. \Delta t^{\mu}_{vtx}$ for Real Muons')
#     plt.xlabel(r'$vtx_t$')
#     plt.ylabel(r'$\Delta t^{\mu}_{vtx}$')
#     plt.colorbar(image)
#     plt.tight_layout()
#     plt.savefig(os.path.join(plot_dir, f"tvtx_vs_deltat_real_density.png"))

#     # sigmat_vtx vs. delta t
#     plt.figure()
#     _, _, _, image = plt.hist2d(flatnp(muon_vtxs['vtx']['sigmat']), np.abs(flatnp(muon_vtxs['deltat'])), range=((0., 50.),(0., 1500.)), bins=50, label='Real (gen-matched) '+r'$\mu$')
#     plt.title('Density '+r'$vtx_{\sigma_t} vs. \Delta t^{\mu}_{vtx}$ for Real Muons')
#     plt.xlabel(r'$vtx_{\sigma_t}$')
#     plt.ylabel(r'$\Delta t^{\mu}_{vtx}$')
#     plt.colorbar(image)
#     plt.tight_layout()
#     plt.savefig(os.path.join(plot_dir, f"sigmatvtx_vs_deltat_real_density.png"))

#     # x vs. delta t
#     plt.figure()
#     _, _, _, image = plt.hist2d(flatnp(muon_vtxs['vtx'].x), np.abs(flatnp(muon_vtxs['deltat'])), range=((-0.005, 0.005),(0., 1500.)), bins=50, label='Real (gen-matched) '+r'$\mu$')
#     plt.title('Density '+r'$vtx_x vs. \Delta t^{\mu}_{vtx}$ for Real Muons')
#     plt.xlabel(r'$vtx_x$')
#     plt.ylabel(r'$\Delta t^{\mu}_{vtx}$')
#     plt.colorbar(image)
#     plt.tight_layout()
#     plt.savefig(os.path.join(plot_dir, f"x_vs_deltat_real_density.png"))

#     # y vs. delta t
#     plt.figure()
#     _, _, _, image = plt.hist2d(flatnp(muon_vtxs['vtx'].y), np.abs(flatnp(muon_vtxs['deltat'])), range=((-0.005, 0.005),(0., 1500.)), bins=50, label='Real (gen-matched) '+r'$\mu$')
#     plt.title('Density '+r'$vtx_y vs. \Delta t^{\mu}_{vtx}$ for Real Muons')
#     plt.xlabel(r'$vtx_y$')
#     plt.ylabel(r'$\Delta t^{\mu}_{vtx}$')
#     plt.colorbar(image)
#     plt.tight_layout()
#     plt.savefig(os.path.join(plot_dir, f"y_vs_deltat_real_density.png"))

#     # Iso deltat
#     plt.figure()
#     plt.hist(np.abs(flatnp(real_Isomuons['deltat'])), bins=50, range=(0., 1500.), label='Gen-matched & PV '+r'$\mu$', histtype='step')
#     plt.hist(np.abs(flatnp(real_notPVIsomuons['deltat'])), bins=50, range=(0., 1500.), label='Gen-matched & Not PV '+r'$\mu$', histtype='step')
#     plt.legend()
#     plt.title(r'$\Delta t^{\mu}_{IsoTrk}$ for Real and non-PV Muons')
#     plt.xlabel(r'$\Delta t^{\mu}_{IsoTrk}$')
#     plt.ylabel('N. events')
#     plt.tight_layout()
#     plt.savefig(os.path.join(plot_dir, f"deltat_real_notPVreal_IsoTrk.png"))

#     # Iso deltaz
#     plt.figure()
#     plt.hist(flatnp(real_Isomuons['deltaz']), bins=50, range=(-2.5, 2.5), label='Gen-matched & PV '+r'$\mu$', histtype='step')
#     plt.hist(flatnp(real_notPVIsomuons['deltaz']), bins=50, range=(-2.5, 2.5), label='Gen-matched & Not PV '+r'$\mu$', histtype='step')
#     plt.legend()
#     plt.title(r'$\Delta z^{\mu}_{IsoTrk}$ for Real and non-PV Muons')
#     plt.xlabel(r'$\Delta z^{\mu}_{IsoTrk}$')
#     plt.ylabel('N. events')
#     plt.tight_layout()
#     plt.savefig(os.path.join(plot_dir, f"deltaz_real_notPVreal_IsoTrk.png"))

#     # Iso deltat vs. deltaz
#     plt.figure()
#     _, _, _, image = plt.hist2d(flatnp(real_Isomuons['deltaz']), np.abs(flatnp(real_Isomuons['deltat'])), range=((-2.5, 2.5),(0., 1500.)), bins=50, label='Gen-matched & PV '+r'$\mu$')
#     plt.title(r'$\Delta z^{\mu}_{IsoTrk} vs. \Delta t^{\mu}_{IsoTrk}$ for Real & PV Muons')
#     plt.xlabel(r'$\Delta z^{\mu}_{IsoTrk}$')
#     plt.ylabel(r'$\Delta t^{\mu}_{IsoTrk}$')
#     plt.colorbar(image)
#     plt.tight_layout()
#     plt.savefig(os.path.join(plot_dir, f"deltaz_vs_deltat_real_IsoTrk.png"))
#     plt.figure()
#     _, _, _, image = plt.hist2d(flatnp(real_notPVIsomuons['deltaz']), np.abs(flatnp(real_notPVIsomuons['deltat'])), range=((-2.5, 2.5),(0., 1500.)), bins=50, label='Gen-matched & Not PV '+r'$\mu$')
#     plt.title(r'$\Delta z^{\mu}_{IsoTrk} vs. \Delta t^{\mu}_{IsoTrk}$ for Real & Not PV Muons')
#     plt.xlabel(r'$\Delta z^{\mu}_{IsoTrk}$')
#     plt.ylabel(r'$\Delta t^{\mu}_{IsoTrk}$')
#     plt.colorbar(image)
#     plt.tight_layout()
#     plt.savefig(os.path.join(plot_dir, f"deltaz_vs_deltat_notPVreal_IsoTrk.png"))

# if __name__ == "__main__":
#     args = parser.parse_args()

#     # ROOT files to use
#     root_files = args.root_files.split(',')
#     root_files = [(os.path.join(root_file, '*.root') if not root_file.endswith('.root') else root_file) for root_file in root_files]

#     # Output directory for plots
#     if args.plot_dir.find('/') < 0: plot_dir = os.path.join(os.getcwd(), args.plot_dir)
#     else: plot_dir = os.path.normpath(args.plot_dir)
#     os.makedirs(plot_dir, exist_ok=True)

#     # Run code
#     main(root_files, plot_dir, args.load_method)

#     utils.print_cutflow(CUTFLOWS, 'Event', event_level=True)
#     utils.print_cutflow(CUTFLOWS, "L1mu")
#     utils.print_cutflow(CUTFLOWS, "L1trk")
#     utils.print_cutflow(CUTFLOWS, "HLTtrk")
#     utils.print_cutflow(CUTFLOWS, "L1vtx")
#     utils.print_cutflow(CUTFLOWS, "HLTvtx")
