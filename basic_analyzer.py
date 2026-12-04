import argparse
import json
import os
import re

import awkward as ak
import numpy as np
import numba as nb
import matplotlib.pyplot as plt
import mplhep as hep
import uproot
import vector
from matplotlib import rcParams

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
    'config', metavar='config', 
    help='Path to JSON file for configuration of analysis'
)
parser.add_argument(
    '--load-method', default='needed-at-once', type=str,
    help='Method describing how to load root files. Default loads all necessary columns of all files at once'
)
######################################################

FILL_VALUE = -999
NEVTS = 0
CUTIDX = 0
EVENT_CUTFLOW = []
OBJECT_CUTFLOW = {}
REQUIRED_FIELDS = ['event', 'L1GTgmtTkMuon_*', 'Level1TTTrack_*', 'hltGeneralTrack_*', 'GenPart_*', 'L1PV_*', 'hltPrimaryVertex4D_*']
CONFIG = ''
######################################################

def field_regex(regfunc, sequence):
    return [item for item in sequence if regfunc(item)]

def load_uproot(files: list[str], method: str):
    if method == 'all-at-once':
        return uproot.concatenate({file: 'Events' for file in files})
    elif method == 'needed-at-once':
        return uproot.concatenate({file: 'Events' for file in files}, filter_name=REQUIRED_FIELDS)
    else: raise NotImplementedError(f"Requested method for file-loading ({method}) isn't implemented")


def add_event_cut(prev_mask, new_mask, label, bypass_singular: bool=False):
    global CUTIDX, EVENT_CUTFLOW
    and_mask = np.logical_and(prev_mask, new_mask)
    if CUTIDX <= 1:
        EVENT_CUTFLOW.append(f'{CUTIDX}) {label}: {np.sum(and_mask)}, {100*np.sum(and_mask)/NEVTS:.2f}%')
    else:
        EVENT_CUTFLOW.append(f'{CUTIDX}) {label.replace("requiring", "requiring previous and")}: {np.sum(and_mask)}, {100*np.sum(and_mask)/NEVTS:.2f}%')
        if not bypass_singular:
            EVENT_CUTFLOW.append(f'    --> {label}: {np.sum(new_mask)}, {100*np.sum(new_mask)/NEVTS:.2f}%')
    CUTIDX += 1
    return and_mask

def add_object_cut(objectID, prev_mask, new_mask, label, bypass_singular: bool=False):
    global OBJECT_CUTFLOW
    and_mask = np.logical_and(prev_mask, new_mask)
    if objectID not in OBJECT_CUTFLOW:
        OBJECT_CUTFLOW[objectID] = {"cutidx": 0, "cutflow": [], "n_init": np.sum(and_mask, axis=None)}
    if CUTIDX <= 1:
        OBJECT_CUTFLOW[objectID]["cutflow"].append(f'{OBJECT_CUTFLOW[objectID]["cutidx"]}) {label}: {np.sum(and_mask, axis=None)}, {100*np.sum(and_mask, axis=None)/OBJECT_CUTFLOW[objectID]["n_init"]:.2f}%')
    else:
        OBJECT_CUTFLOW[objectID]["cutflow"].append(f'{OBJECT_CUTFLOW[objectID]["cutidx"]}) {label}: {np.sum(and_mask, axis=None)}, {100*np.sum(and_mask, axis=None)/OBJECT_CUTFLOW[objectID]["n_init"]:.2f}%')
        if not bypass_singular:
            OBJECT_CUTFLOW[objectID]["cutflow"].append(f'    --> {label}: {np.sum(new_mask, axis=None)}, {100*np.sum(new_mask, axis=None)/OBJECT_CUTFLOW[objectID]["n_init"]:.2f}%')
    OBJECT_CUTFLOW[objectID]["cutidx"] += 1
    return and_mask

def print_cutflow(obj: list[str], title: str=''):
    if title != '':
        print('\n'+'+'*60);print(title);print('-'*60)
    for statement in obj: print(statement)
def print_event_cutflow():
    print_cutflow(EVENT_CUTFLOW, 'Event Cutflow')
def print_object_cutflow(objectID):
    print_cutflow(OBJECT_CUTFLOW[objectID]['cutflow'], f"{objectID} Object Cutflow")

@nb.njit
def nb_reshape(data_array: ak.Array, shape_array: ak.Array, out_array: ak.ArrayBuilder):
    for data_event, shape_event in zip(data_array, shape_array):
        out_array.begin_list()
        for _ in shape_event:
            out_array.append(data_event)
        out_array.end_list()
    return out_array

@nb.njit
def nbDR(vec1: ak.Array, vec2: ak.Array):
    return ((vec1.eta - vec2.eta)**2 + (vec1.phi - vec2.phi)**2)**0.5
@nb.njit
def nbDz(vec1: ak.Array, vec2: ak.Array):
    return ((vec1.z - vec2.z)**2)**0.5
@nb.njit
def nb_minDIdx(array1: ak.Array, array2: ak.Array, D, badIdxs: ak.Array, out: ak.ArrayBuilder):
    for array1_event, array2_event, badIdxs_event in zip(array1, array2, badIdxs):
        out.begin_list()
        for vec1 in array1_event:
            out.begin_list()
            minD, minIdx = FILL_VALUE, -1
            for i, vec2 in enumerate(array2_event):
                # Check if i is a badIdx
                badIdx = False
                for idx in badIdxs_event: 
                    if idx == i: badIdx = True; break
                if badIdx: continue

                # Check if D is new minimum
                D12 = D(vec1, vec2)
                if D12 < minD or minD == FILL_VALUE:
                    minD = D12; minIdx = i
            out.append(D12); out.append(minIdx)
            out.end_list()
        out.end_list()
    return out
def minDIdx(array1: ak.Array, array2: ak.Array, D, badIdxs: ak.Array=None):
    if badIdxs is None:
        badIdxs = ak.singletons(-1*np.ones(ak.num(array2, axis=0)))
    matches = nb_minDIdx(array1, array2, D, badIdxs, ak.ArrayBuilder()).snapshot()
    return matches[..., 0], ak.values_astype(matches[..., 1], "int64")

@nb.njit
def nb_getVar(array: ak.Array, idx_array: ak.Array, out: ak.ArrayBuilder):
    for array_event, idx_event in zip(array, idx_array):
        out.begin_list()
        for idx in idx_event:
            if idx != -1: out.append(array_event[idx])
        out.end_list()
    return out
def getVar(var_array: ak.Array, idx_array: ak.Array, mask: ak.Array=None):
    var = nb_getVar(var_array, idx_array, ak.ArrayBuilder()).snapshot()
    if mask is None: mask = ak.ones_like(var, dtype=bool)
    return var[mask]
    

def main(files: list[str], plot_dir: str, load_method: str):
    events = load_uproot(files, load_method)
    global NEVTS; NEVTS = ak.num(events['event'], axis=0)
    event_mask = np.ones(NEVTS, dtype=bool)
    event_mask = add_event_cut(event_mask, event_mask, 'N. events before selections')

    ############################
    ## OBJECTS ##
    # L1 Global Tracker Muons
    l1mu = ak.zip({
        field.replace('L1GTgmtTkMuon_', ''): events[field]
        for field in field_regex(lambda field: re.match('L1GTgmtTkMuon_', field) is not None, events.fields)
    }, with_name='Momentum3D')
    l1tk = ak.zip({
        field.replace('Level1TTTrack_', ''): events[field]
        for field in field_regex(lambda field: re.match('Level1TTTrack_', field) is not None, events.fields)
    }, with_name='Momentum3D')
    # HLT Tracks
    hlttk = ak.zip({
        field.replace('hltGeneralTrack_', ''): events[field]
        for field in field_regex(lambda field: re.match('hltGeneralTrack_', field) is not None, events.fields)
    }, with_name='Momentum4D')
    hlttk['t'] = hlttk['t0safe'] * 1_000  # convert from ns to ps
    hlttk['sigmat'] = hlttk['sigmat0safe'] * 1_000  # convert from ns to ps
    # All (interesting) generator particles
    genpart = ak.zip({
        field.replace('GenPart_', ''): events[field]
        for field in field_regex(lambda field: re.match('GenPart_', field) is not None, events.fields)
    }, with_name='Momentum4D')
    # Generator Muons from W/Gamma/Z
    genpart_mask = ak.ones_like(genpart['pt'], dtype=bool)
    genpart_mother_pdgId_mask = ak.ones_like(genpart['pt'], dtype=bool)
    for genpart_mother_pdgId in CONFIG['genpart_mother_pdgIds']:
        genpart_mother_pdgId_mask = genpart_mother_pdgId_mask | (np.abs(genpart[genpart['genPartIdxMother']]['pdgId']) == genpart_mother_pdgId)
    genpart_mask = genpart_mask & genpart_mother_pdgId_mask
    for genpart_statusFlag in CONFIG['genpart_statusFlags']:
        genpart_mask = genpart_mask & ((genpart['statusFlags'] & genpart_statusFlag) == genpart_statusFlag)
    genmu = genpart[(np.abs(genpart['pdgId']) == 13) & genpart_mask]
    # Generator Muons NOT from W/Gamma/Z
    genpart_notPV_mask = ak.ones_like(genpart['pt'], dtype=bool)
    for genpart_notPV_statusFlag in CONFIG['genpart_notPV_statusFlags']:
        genpart_notPV_mask = genpart_notPV_mask & ((genpart['statusFlags'] & genpart_notPV_statusFlag) == genpart_notPV_statusFlag)
    for genpart_notPV_NOTstatusFlag in CONFIG['genpart_notPV_NOTstatusFlags']:
        genpart_notPV_mask = genpart_notPV_mask & ~((genpart['statusFlags'] & genpart_notPV_NOTstatusFlag) == genpart_notPV_NOTstatusFlag)
    genmu_notpv = genpart[(np.abs(genpart['pdgId']) == 13) & genpart_notPV_mask]
    # L1 Primary Vertices (PVs)
    l1vtx = ak.zip({
        field.replace('L1PV_', ''): events[field]
        for field in field_regex(lambda field: re.match('L1PV_', field) is not None, events.fields)
    })
    l1vtx['z'] = l1vtx['z0']
    # HLT Vertices
    hltvtx = ak.zip({
        field.replace('hltPrimaryVertex4D_', ''): events[field]
        for field in field_regex(lambda field: re.match('hltPrimaryVertex4D_', field) is not None, events.fields)
    }, with_name='Momentum4D')
    hltvtx['t'] = hltvtx['t'] * 1_000  # convert from ns to ps
    hltvtx['sigmat'] = hltvtx['tError'] * 1_000  # convert from ns to ps

    ############################
    ## OBJECT SELECTIONS ##
    # L1 muon
    l1mu_mask = np.ones_like(l1mu.pt, dtype=bool)
    l1mu_mask = add_object_cut("L1mu", l1mu_mask, l1mu_mask, 'N. L1 muons before any selections')
    l1mu_cut_sequence = [
        (l1mu.pt > 0, 'N. L1 muons after requiring L1 pt above threshold'),
        (np.abs(l1mu.eta) < 10, 'N. L1 muons after requiring L1 pt above threshold'),
    ]
    for cut_mask, label in l1mu_cut_sequence:
        l1mu_mask = add_object_cut("L1mu", l1mu_mask, cut_mask, label)
    good_l1mu = l1mu[l1mu_mask]
    # HLT track
    hlttk_mask = np.ones_like(hlttk['sigmat0safe'], dtype=bool)
    hlttk_mask = add_object_cut("HLTtrk", hlttk_mask, hlttk_mask, 'N. HLT tracks before any selections')
    hlttk_cut_sequence = [
        (hlttk['sigmat0safe'] > 0, 'N. HLT tracks after requiring positive sigmat0'),
        (hlttk['mtdQualMVA'] > 0.5, 'N. HLT tracks after requiring MTD MVA above threshold'),
    ]
    for cut_mask, label in hlttk_cut_sequence:
        hlttk_mask = add_object_cut("HLTtrk", hlttk_mask, cut_mask, label)
    good_hlttk = ak.with_field(hlttk[hlttk_mask], ak.local_index(hlttk[hlttk_mask], axis=1), 'idx')
    # L1 vertex
    l1vtx_mask = np.ones_like(l1vtx.z0, dtype=bool)
    l1vtx_mask = add_object_cut("L1vtx", l1vtx_mask, l1vtx_mask, 'N. L1 vertices before any selections')
    l1vtx_cut_sequence = [
        (l1vtx.z0 > -32, 'N. L1 vertices after requiring L1 z above default value'),
    ]
    for cut_mask, label in l1vtx_cut_sequence:
        l1vtx_mask = add_object_cut("L1vtx", l1vtx_mask, cut_mask, label)
    good_l1vtx = l1vtx[l1vtx_mask]
    # HLT vertex
    hltvtx_mask = np.ones_like(hltvtx.isGood, dtype=bool)
    hltvtx_mask = add_object_cut("HLTvtx", hltvtx_mask, hltvtx_mask, 'N. HLT vertices before any selections')
    hltvtx_cut_sequence = [
        (hltvtx.isGood > 0, 'N. HLT vertices after requiring HLT vertex \'isGood\''),
    ]
    for cut_mask, label in hltvtx_cut_sequence:
        hltvtx_mask = add_object_cut("HLTvtx", hltvtx_mask, cut_mask, label)
    good_hltvtx = ak.with_field(hltvtx[hltvtx_mask], ak.local_index(hltvtx[hltvtx_mask], axis=1), 'idx')

    ############################
    ## EVENT SELECTIONS ##
    cut_sequence = [
        # (ak.num(good_l1vtx, axis=1) > 0, 'N. events after requiring at least 1 good L1 vertex'),
        # (ak.num(good_hltvtx, axis=1) > 0, 'N. events after requiring at least 1 good HLT vertex'),
        (ak.num(good_hlttk, axis=1) > 0, 'N. events after requiring at least 1 good HLT track'),
        (ak.num(good_l1mu, axis=1) > 0, 'N. events after requiring at least 1 good L1-mu'),
        (ak.num(genmu, axis=1) > 0, 'N. events after requiring at least 1 Gen-mu from gamma/Z/W'),
    ]
    for cut_mask, label in cut_sequence:
        event_mask = add_event_cut(event_mask, cut_mask, label)

    ############################
    ## L1 Muon - HLT Track  ##
    # Find matched L1 muons and HLT tracks (require at least 1 per-event)
    l1mu_hlttk_DRs, l1mu_hlttk_idxs = minDIdx(good_l1mu, good_hlttk, nbDR)
    import hist
    h = hist.Hist(hist.axis.Regular(50, 0., 5., name="dr")).fill(ak.to_numpy(ak.flatten(l1mu_hlttk_DRs)))
    print(h)
    l1mu_hlttk_good_matches = (l1mu_hlttk_DRs < 0.1) & (l1mu_hlttk_idxs != -1)
    l1mu_hlttk_matched_muons = good_l1mu[l1mu_hlttk_good_matches]
    l1mu_hlttk_matched_muons = ak.with_field(l1mu_hlttk_matched_muons, getVar(good_hlttk['t'], l1mu_hlttk_idxs, mask=l1mu_hlttk_good_matches), 't')
    l1mu_hlttk_matched_muons = ak.with_field(l1mu_hlttk_matched_muons, getVar(good_hlttk['sigmat'], l1mu_hlttk_idxs, mask=l1mu_hlttk_good_matches), 'sigmat')
    l1mu_hlttk_matched_muons = ak.with_field(l1mu_hlttk_matched_muons, getVar(good_hlttk['idx'], l1mu_hlttk_idxs, mask=l1mu_hlttk_good_matches), 'hltidx')
    add_object_cut(
        "L1mu", np.ones_like(l1mu_hlttk_good_matches, dtype=bool), l1mu_hlttk_good_matches, 
        'N. L1 muons after requiring L1 muon matched to a good HLT track', bypass_singular=True
    )
    event_mask = add_event_cut(
        event_mask, ak.num(l1mu_hlttk_matched_muons, axis=1) > 0, 
        'N. events after requiring at least 1 L1 muon matched to a good HLT track'
    )

    ############################
    ## L1 Track - HLT Track  ##
    # Find matched L1 tracks and HLT tracks
    l1tk_hlttk_DRs, l1tk_hlttk_idxs = minDIdx(l1tk, good_hlttk, nbDR, badIdxs=l1mu_hlttk_matched_muons['hltidx'])
    l1tk_hlttk_good_matches = (l1tk_hlttk_DRs < 0.1) & (l1tk_hlttk_idxs != -1)
    l1tk_hlttk_matched_tracks = l1tk[l1tk_hlttk_good_matches]
    l1tk_hlttk_matched_tracks = ak.with_field(l1tk_hlttk_matched_tracks, getVar(good_hlttk['t'], l1tk_hlttk_idxs, mask=l1tk_hlttk_good_matches), 't')
    l1tk_hlttk_matched_tracks = ak.with_field(l1tk_hlttk_matched_tracks, getVar(good_hlttk['sigmat'], l1tk_hlttk_idxs, mask=l1tk_hlttk_good_matches), 'sigmat')
    l1tk_hlttk_matched_tracks = ak.with_field(l1tk_hlttk_matched_tracks, getVar(good_hlttk['idx'], l1tk_hlttk_idxs, mask=l1tk_hlttk_good_matches), 'hltidx')
    add_object_cut("L1trk", np.ones_like(l1tk.pt, dtype=bool), np.ones_like(l1tk.pt, dtype=bool), 'N. L1 tracks before any selections')
    add_object_cut(
        "L1trk", np.ones_like(l1tk_hlttk_good_matches, dtype=bool), l1tk_hlttk_good_matches, 
        'N. L1 tracks after requiring L1 track matched to a good HLT track other than the one matched to the L1 muon', bypass_singular=True
    )

    # ############################
    # ## L1 vertex - HLT vertex  ##
    # # Find matched L1 vertices and HLT vertices (require at least 1 per-event)
    # l1vtx_hltvtx_Dzs, l1vtx_hltvtx_idxs = minDIdx(good_l1vtx, good_hltvtx, nbDz)
    # l1vtx_hltvtx_good_matches = (l1vtx_hltvtx_Dzs < 0.2) & (l1vtx_hltvtx_idxs != -1)
    # l1vtx_hltvtx_matched_vtx = good_l1vtx[l1vtx_hltvtx_good_matches]
    # l1vtx_hltvtx_matched_vtx = ak.with_field(l1vtx_hltvtx_matched_vtx, getVar(good_hltvtx['t'], l1vtx_hltvtx_idxs, mask=l1vtx_hltvtx_good_matches), 't')
    # l1vtx_hltvtx_matched_vtx = ak.with_field(l1vtx_hltvtx_matched_vtx, getVar(good_hltvtx['x'], l1vtx_hltvtx_idxs, mask=l1vtx_hltvtx_good_matches), 'x')
    # l1vtx_hltvtx_matched_vtx = ak.with_field(l1vtx_hltvtx_matched_vtx, getVar(good_hltvtx['y'], l1vtx_hltvtx_idxs, mask=l1vtx_hltvtx_good_matches), 'y')
    # l1vtx_hltvtx_matched_vtx = ak.with_field(l1vtx_hltvtx_matched_vtx, getVar(good_hltvtx['sigmat'], l1vtx_hltvtx_idxs, mask=l1vtx_hltvtx_good_matches), 'sigmat')
    # l1vtx_hltvtx_matched_vtx = ak.with_field(l1vtx_hltvtx_matched_vtx, getVar(good_hltvtx['idx'], l1vtx_hltvtx_idxs, mask=l1vtx_hltvtx_good_matches), 'hltidx')
    # add_object_cut(
    #     "L1vtx", np.ones_like(l1vtx_hltvtx_good_matches, dtype=bool), l1vtx_hltvtx_good_matches, 
    #     'N. L1 vertices after requiring L1 vertex matched to any good HLT vertex', bypass_singular=True
    # )
    # event_mask = add_event_cut(
    #     event_mask, ak.num(l1vtx_hltvtx_matched_vtx, axis=1) > 0, 
    #     'N. events after requiring at least 1 good L1 vertex matched to any good HLT vertex'
    # )    
    # # Require matched HLT vertex to be the hardest
    # l1vtx_hltvtx_hardest_matched = (l1vtx_hltvtx_matched_vtx['hltidx'] == 0)
    # add_object_cut(
    #     "L1vtx", np.ones_like(l1vtx_hltvtx_matched_vtx['t'], dtype=bool), l1vtx_hltvtx_hardest_matched, 
    #     'N. L1 vertices after requiring L1 vertex matched to the primary HLT vertex', bypass_singular=True
    # )
    # l1vtx_hltvtx_hardest_matched_vtx = l1vtx_hltvtx_matched_vtx[l1vtx_hltvtx_hardest_matched]
    # event_mask = add_event_cut(
    #     event_mask, ak.num(l1vtx_hltvtx_hardest_matched_vtx, axis=1) > 0, 
    #     'N. events after requiring at least 1 good L1 vertex matched to the primary HLT vertex'
    # )

    ############################
    ## Real and Fake Muons  ##
    # Find real (gen-matched) and fake muons
    good_muons = ak.with_name(l1mu_hlttk_matched_muons[event_mask], 'Momentum4D')
    add_object_cut(
        "L1mu", np.ones_like(l1mu_hlttk_matched_muons.pt, dtype=bool), event_mask, 
        'N. L1 muons after requiring event-level selections', bypass_singular=True
    )
    # good_vertices = l1vtx_hltvtx_hardest_matched_vtx[event_mask]
    # add_object_cut(
    #     "L1vtx", np.ones_like(l1vtx_hltvtx_hardest_matched_vtx['t'], dtype=bool), event_mask, 
    #     'N. L1 vertices after requiring event-level selections', bypass_singular=True
    # )
    # # Real, PV muons
    print_event_cutflow()
    print_object_cutflow("L1mu")
    print("L1 Muon - PV muon")
    real_muon_DRs, real_muon_idxs = minDIdx(good_muons, genmu[event_mask], nbDR)
    real_muon_mask = (real_muon_DRs < 0.1) & (real_muon_idxs != -1)
    # real_muons = ak.cartesian({'mu': good_muons[real_muon_mask], 'vtx': good_vertices})
    # real_muons['deltat'] = real_muons['mu'].t - real_muons['vtx'].t
    # # Real, not PV muons
    print("L1 Muon - Not PV muon")
    real_notPVmuon_DRs, real_notPVmuon_idxs = minDIdx(good_muons, genmu_notpv[event_mask], nbDR)
    real_notPVmuon_mask = (real_notPVmuon_DRs < 0.1) & (real_notPVmuon_idxs != -1)
    # real_notPVmuons = ak.cartesian({'mu': good_muons[real_notPVmuon_mask], 'vtx': good_vertices})
    # real_notPVmuons['deltat'] = real_notPVmuons['mu'].t - real_notPVmuons['vtx'].t
    # # Fake muons
    # fake_muons = ak.cartesian({'mu': good_muons[~(real_muon_mask | real_notPVmuon_mask)], 'vtx': good_vertices})
    # fake_muons['deltat'] = fake_muons['mu'].t - fake_muons['vtx'].t

    # Real, PV muons with Isolation tracks
    good_tracks = l1tk_hlttk_matched_tracks[event_mask]
    add_object_cut(
        "L1trk", np.ones_like(l1tk_hlttk_matched_tracks['t'], dtype=bool), event_mask, 
        'N. L1 tracks after requiring event-level selections', bypass_singular=True
    )
    real_Isomuons = ak.cartesian({'mu': good_muons[real_muon_mask], 'trk': good_tracks})
    real_Isomuons['deltaR'] = real_Isomuons['mu'].deltaR(real_Isomuons['trk'])
    real_Isomuons['deltat'] = real_Isomuons['mu'].t - real_Isomuons['trk'].t
    real_Isomuons['deltaz'] = real_Isomuons['mu'].z0 - real_Isomuons['trk'].z0
    real_Isomuons = real_Isomuons[(real_Isomuons['deltaR'] < 0.3)]
    # Real, not PV muons with Isolation tracks
    real_notPVIsomuons = ak.cartesian({'mu': good_muons[real_notPVmuon_mask], 'trk': good_tracks})
    real_notPVIsomuons['deltat'] = real_notPVIsomuons['mu'].t - real_notPVIsomuons['trk'].t
    real_notPVIsomuons['deltaR'] = real_notPVIsomuons['mu'].deltaR(real_notPVIsomuons['trk'])
    real_notPVIsomuons['deltaz'] = real_notPVIsomuons['mu'].z0 - real_notPVIsomuons['trk'].z0
    real_notPVIsomuons = real_notPVIsomuons[(real_notPVIsomuons['deltaR'] < 0.3)]
    
    ############################
    ## PLOTS ##
    flatnp = lambda akarr: ak.to_numpy(ak.flatten(akarr))
    # for density in [True, False]:
    #     plt.figure()
    #     plt.hist(np.abs(flatnp(real_muons['deltat'])), density=density, bins=50, range=(0., 1500.), label='Gen-matched & PV '+r'$\mu$', histtype='step')
    #     plt.hist(np.abs(flatnp(real_notPVmuons['deltat'])), density=density, bins=50, range=(0., 1500.), label='Gen-matched & Not PV '+r'$\mu$', histtype='step')
    #     plt.hist(np.abs(flatnp(fake_muons['deltat'])), density=density, bins=50, range=(0., 1500.), label='Not Gen-matched '+r'$\mu$', histtype='step')
    #     plt.legend()
    #     plt.title(('Density ' if density else '')+r'$\Delta t^{\mu}_{vtx}$ for Real and Fake Muons')
    #     plt.xlabel(r'$\Delta t^{\mu}_{vtx}$')
    #     plt.ylabel('N. events')
    #     plt.tight_layout()
    #     plt.savefig(os.path.join(plot_dir, f"deltat_real_fake{'_density' if density else ''}.png"))

    # # pt vs. eta L1 muon - HLT track matching
    # fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(rcParams["figure.figsize"][0]*2, rcParams["figure.figsize"][1]))
    # hdenom, xbins, ybins, image_denom = ax1.hist2d(flatnp(good_l1mu.pt), flatnp(good_l1mu.eta), range=((0., 100.),(-2.4, 2.4)), bins=50)
    # ax1.set_title(f"{ak.sum(ak.num(good_l1mu, axis=1), axis=0)} "+'L1 '+r'$\mu$')
    # ax1.set_xlabel(r'$\mu_{p_T}$')
    # ax1.set_ylabel(r'$\mu_{\eta}$')
    # fig.colorbar(image_denom, ax=ax1)
    # hnum, _, _, image_num = ax2.hist2d(flatnp(l1mu_hlttk_matched_muons.pt), flatnp(l1mu_hlttk_matched_muons.eta), range=((0., 100.),(-2.4, 2.4)), bins=50)
    # ax2.set_title(f"{ak.sum(ak.num(l1mu_hlttk_matched_muons, axis=1), axis=0)} "+'L1 '+r'$\mu$'+' matched to HLT track')
    # ax2.set_xlabel(r'$\mu_{p_T}$')
    # ax2.set_ylabel(r'$\mu_{\eta}$')
    # fig.colorbar(image_num, ax=ax2)
    # fig.suptitle(r'$p_T vs. \eta$ of L1 $\mu$ with and without HLT track matching')
    # plt.tight_layout()
    # plt.savefig(os.path.join(plot_dir, f"l1mu_pt_vs_eta_with_without_match.png"))

    # # pt vs. eta L1 muon - HLT track matching efficiency
    # plt.figure(figsize=(rcParams["figure.figsize"][0]*1.2, rcParams["figure.figsize"][1]))
    # image = plt.imshow((hnum / hdenom).T, extent=[xbins[0], xbins[-1], ybins[0], ybins[-1]], aspect='auto', origin='lower')
    # plt.title(r'$p_T vs. \eta$ of L1 $\mu$ to HLT track matching efficiency')
    # plt.xlabel(r'$\mu_{p_T}$')
    # plt.ylabel(r'$\mu_{\eta}$')
    # plt.colorbar(image)
    # plt.tight_layout()
    # plt.savefig(os.path.join(plot_dir, f"matchedl1mu_pt_vs_eta_efficiency.png"))

    # # pt vs. delta t
    # plt.figure()
    # _, _, _, image = plt.hist2d(flatnp(real_muons['mu'].pt), np.abs(flatnp(real_muons['deltat'])), range=((0., 20.),(0., 1500.)), bins=50, label='Real (gen-matched) '+r'$\mu$')
    # plt.title('Density '+r'$\mu_{p_T} vs. \Delta t^{\mu}_{vtx}$ for Real Muons')
    # plt.xlabel(r'$\mu_{p_T}$')
    # plt.ylabel(r'$\Delta t^{\mu}_{vtx}$')
    # plt.colorbar(image)
    # plt.tight_layout()
    # plt.savefig(os.path.join(plot_dir, f"pt_vs_deltat_real_density.png"))

    # # eta vs. delta t
    # plt.figure()
    # _, _, _, image = plt.hist2d(flatnp(real_muons['mu'].eta), np.abs(flatnp(real_muons['deltat'])), range=((-5., 5.),(0., 1500.)), bins=50, label='Real (gen-matched) '+r'$\mu$')
    # plt.title('Density '+r'$\mu_{\eta} vs. \Delta t^{\mu}_{vtx}$ for Real Muons')
    # plt.xlabel(r'$\mu_{\eta}$')
    # plt.ylabel(r'$\Delta t^{\mu}_{vtx}$')
    # plt.colorbar(image)
    # plt.tight_layout()
    # plt.savefig(os.path.join(plot_dir, f"eta_vs_deltat_real_density.png"))

    # # t_tk vs. delta t
    # plt.figure()
    # _, _, _, image = plt.hist2d(flatnp(real_muons['mu'].t), np.abs(flatnp(real_muons['deltat'])), range=((-1500., 1500.),(0., 1500.)), bins=50, label='Real (gen-matched) '+r'$\mu$')
    # plt.title('Density '+r'$\mu_t vs. \Delta t^{\mu}_{vtx}$ for Real Muons')
    # plt.xlabel(r'$\mu_t$')
    # plt.ylabel(r'$\Delta t^{\mu}_{vtx}$')
    # plt.colorbar(image)
    # plt.tight_layout()
    # plt.savefig(os.path.join(plot_dir, f"ttk_vs_deltat_real_density.png"))

    # # sigmat_tk vs. delta t
    # plt.figure()
    # _, _, _, image = plt.hist2d(flatnp(real_muons['mu']['sigmat']), np.abs(flatnp(real_muons['deltat'])), range=((0., 50.),(0., 1500.)), bins=50, label='Real (gen-matched) '+r'$\mu$')
    # plt.title('Density '+r'$\mu_{\sigma_t} vs. \Delta t^{\mu}_{vtx}$ for Real Muons')
    # plt.xlabel(r'$\mu_{\sigma_t}$')
    # plt.ylabel(r'$\Delta t^{\mu}_{vtx}$')
    # plt.colorbar(image)
    # plt.tight_layout()
    # plt.savefig(os.path.join(plot_dir, f"sigmattk_vs_deltat_real_density.png"))

    # # t_vtx vs. delta t
    # plt.figure()
    # _, _, _, image = plt.hist2d(flatnp(real_muons['vtx'].t), np.abs(flatnp(real_muons['deltat'])), range=((-1500., 1500.),(0., 1500.)), bins=50, label='Real (gen-matched) '+r'$\mu$')
    # plt.title('Density '+r'$vtx_t vs. \Delta t^{\mu}_{vtx}$ for Real Muons')
    # plt.xlabel(r'$vtx_t$')
    # plt.ylabel(r'$\Delta t^{\mu}_{vtx}$')
    # plt.colorbar(image)
    # plt.tight_layout()
    # plt.savefig(os.path.join(plot_dir, f"tvtx_vs_deltat_real_density.png"))

    # # sigmat_vtx vs. delta t
    # plt.figure()
    # _, _, _, image = plt.hist2d(flatnp(real_muons['vtx']['sigmat']), np.abs(flatnp(real_muons['deltat'])), range=((0., 50.),(0., 1500.)), bins=50, label='Real (gen-matched) '+r'$\mu$')
    # plt.title('Density '+r'$vtx_{\sigma_t} vs. \Delta t^{\mu}_{vtx}$ for Real Muons')
    # plt.xlabel(r'$vtx_{\sigma_t}$')
    # plt.ylabel(r'$\Delta t^{\mu}_{vtx}$')
    # plt.colorbar(image)
    # plt.tight_layout()
    # plt.savefig(os.path.join(plot_dir, f"sigmatvtx_vs_deltat_real_density.png"))

    # # x vs. delta t
    # plt.figure()
    # _, _, _, image = plt.hist2d(flatnp(real_muons['vtx'].x), np.abs(flatnp(real_muons['deltat'])), range=((-0.005, 0.005),(0., 1500.)), bins=50, label='Real (gen-matched) '+r'$\mu$')
    # plt.title('Density '+r'$vtx_x vs. \Delta t^{\mu}_{vtx}$ for Real Muons')
    # plt.xlabel(r'$vtx_x$')
    # plt.ylabel(r'$\Delta t^{\mu}_{vtx}$')
    # plt.colorbar(image)
    # plt.tight_layout()
    # plt.savefig(os.path.join(plot_dir, f"x_vs_deltat_real_density.png"))

    # # y vs. delta t
    # plt.figure()
    # _, _, _, image = plt.hist2d(flatnp(real_muons['vtx'].y), np.abs(flatnp(real_muons['deltat'])), range=((-0.005, 0.005),(0., 1500.)), bins=50, label='Real (gen-matched) '+r'$\mu$')
    # plt.title('Density '+r'$vtx_y vs. \Delta t^{\mu}_{vtx}$ for Real Muons')
    # plt.xlabel(r'$vtx_y$')
    # plt.ylabel(r'$\Delta t^{\mu}_{vtx}$')
    # plt.colorbar(image)
    # plt.tight_layout()
    # plt.savefig(os.path.join(plot_dir, f"y_vs_deltat_real_density.png"))

    # Iso deltat
    plt.figure()
    plt.hist(np.abs(flatnp(real_Isomuons['deltat'])), bins=50, range=(0., 1500.), label='Gen-matched & PV '+r'$\mu$', histtype='step')
    plt.hist(np.abs(flatnp(real_notPVIsomuons['deltat'])), bins=50, range=(0., 1500.), label='Gen-matched & Not PV '+r'$\mu$', histtype='step')
    plt.legend()
    plt.title(r'$\Delta t^{\mu}_{IsoTrk}$ for Real and non-PV Muons')
    plt.xlabel(r'$\Delta t^{\mu}_{IsoTrk}$')
    plt.ylabel('N. events')
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"deltat_real_notPVreal_IsoTrk.png"))

    # Iso deltaz
    plt.figure()
    plt.hist(flatnp(real_Isomuons['deltaz']), bins=50, range=(-0.5, 0.5), label='Gen-matched & PV '+r'$\mu$', histtype='step')
    plt.hist(flatnp(real_notPVIsomuons['deltaz']), bins=50, range=(-0.5, 0.5), label='Gen-matched & Not PV '+r'$\mu$', histtype='step')
    plt.legend()
    plt.title(r'$\Delta z^{\mu}_{IsoTrk}$ for Real and non-PV Muons')
    plt.xlabel(r'$\Delta z^{\mu}_{IsoTrk}$')
    plt.ylabel('N. events')
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"deltaz_real_notPVreal_IsoTrk.png"))

    # Iso deltat vs. deltaz
    plt.figure()
    _, _, _, image = plt.hist2d(flatnp(real_Isomuons['deltaz']), np.abs(flatnp(real_Isomuons['deltat'])), range=((-0.5, 0.5),(0., 1500.)), bins=50, label='Gen-matched & PV '+r'$\mu$')
    plt.title(r'$\Delta z^{\mu}_{IsoTrk} vs. \Delta t^{\mu}_{IsoTrk}$ for Real & PV Muons')
    plt.xlabel(r'$\Delta z^{\mu}_{IsoTrk}$')
    plt.ylabel(r'$\Delta t^{\mu}_{IsoTrk}$')
    plt.colorbar(image)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"deltaz_vs_deltat_real_IsoTrk.png"))
    plt.figure()
    _, _, _, image = plt.hist2d(flatnp(real_notPVIsomuons['deltaz']), np.abs(flatnp(real_notPVIsomuons['deltat'])), range=((-0.5, 0.5),(0., 1500.)), bins=50, label='Gen-matched & Not PV '+r'$\mu$')
    plt.title(r'$\Delta z^{\mu}_{IsoTrk} vs. \Delta t^{\mu}_{IsoTrk}$ for Real & Not PV Muons')
    plt.xlabel(r'$\Delta z^{\mu}_{IsoTrk}$')
    plt.ylabel(r'$\Delta t^{\mu}_{IsoTrk}$')
    plt.colorbar(image)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"deltaz_vs_deltat_notPVreal_IsoTrk.png"))

if __name__ == "__main__":
    args = parser.parse_args()

    # ROOT files to use
    root_files = args.root_files.split(',')
    root_files = [(os.path.join(root_file, '*.root') if not root_file.endswith('.root') else root_file) for root_file in root_files]

    # Output directory for plots
    if args.plot_dir.find('/') < 0: plot_dir = os.path.join(os.getcwd(), args.plot_dir)
    else: plot_dir = os.path.normpath(args.plot_dir)
    os.makedirs(plot_dir, exist_ok=True)

    # Config
    with open(args.config, 'r') as f: CONFIG = json.load(f)

    # Run code
    main(root_files, plot_dir, args.load_method)

    print_event_cutflow()
    print_object_cutflow("L1mu")
    print_object_cutflow("L1trk")
    print_object_cutflow("HLTtrk")
    print_object_cutflow("L1vtx")
    print_object_cutflow("HLTvtx")
