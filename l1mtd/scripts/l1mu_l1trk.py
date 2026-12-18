import argparse
import os

import awkward as ak
import numpy as np
import matplotlib.pyplot as plt
import mplhep as hep
import hist
import vector
from matplotlib import rcParams

from .. import utils
from .. import objects as obj
from .. import analysis as an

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

CUTFLOWS = {}
REQUIRED_FIELDS = ['event', 'L1GTgmtTkMuon_*', 'L1PV_*', 'Level1TTTrack_*', 'hltGeneralTrack_*', 'hltPrimaryVertex4D_*', 'GenPart_*']
######################################################
    

def main(files: list[str], plot_dir: str, load_method: str):
    events = utils.load_uproot(files, load_method, filter_name=REQUIRED_FIELDS)
    event_mask = utils.add_cut(CUTFLOWS, 'Event', np.ones(ak.num(events['event'], axis=0), dtype=bool), 'before selections')

    l1vtx = obj.getGoodL1vtx(events, cutflows=CUTFLOWS)
    hltvtx = obj.getGoodHLTvtx(events, cutflows=CUTFLOWS)

    l1mu = obj.getGoodL1mu(events, cutflows=CUTFLOWS)
    hlttrk = obj.getGoodHLTtrk(events, cutflows=CUTFLOWS)
    l1mu_matched_hlttrk = obj.getL1muMatchedHLTtrk(events, l1mu=l1mu, hlttrk=hlttrk, cutflows=CUTFLOWS)

    genpromptmu = obj.getGenmu(events, status=[1, 4096], cutflows=CUTFLOWS)
    gennonpromptmu = obj.getGenmu(events, status=[4096], NOTstatus=[1], cutflows=CUTFLOWS)
    l1muhlttrk_matched_prompt = obj.getL1muMatchedGenmu(events, l1mu=l1mu_matched_hlttrk, genmu=genpromptmu, cutflows=CUTFLOWS)
    l1muhlttrk_matched_nonprompt = obj.getL1muMatchedGenmu(events, l1mu=l1mu_matched_hlttrk, genmu=gennonpromptmu, cutflows=CUTFLOWS)

    l1trk = obj.getGoodL1trk(events, cutflows=CUTFLOWS)
    l1trk_matched_hlttrk = obj.getL1trkMatchedHLTtrk(events, l1trk=l1trk, hlttrk=hlttrk, cutflows=CUTFLOWS, badIdxs=l1mu_matched_hlttrk['hltidx'], removeUnmatched=False)

    ############################
    ## EVENT SELECTIONS ##
    cut_sequence = [
        (ak.num(l1mu, axis=1) > 0, 'after requiring at least 1 good L1-mu', {}),
        (ak.num(hlttrk, axis=1) > 0, 'after requiring at least 1 good HLT track', {}),
        (ak.num(l1vtx, axis=1) > 0, 'after requiring at least 1 good L1 vertex', {}),
        (ak.num(hltvtx, axis=1) > 0, 'after requiring at least 1 good HLT vertex', {}),
        ((ak.num(genpromptmu, axis=1) > 0) | (ak.num(gennonpromptmu, axis=1) > 0), 'after requiring at least 1 prompt or nonprompt Gen-mu', {}),
        (ak.num(l1mu_matched_hlttrk, axis=1) > 0, 'after requiring at least 1 L1 muon matched to a good HLT track', {'bypass_singular': True}),
        ((ak.num(l1muhlttrk_matched_prompt, axis=1) > 0) | (ak.num(l1muhlttrk_matched_nonprompt, axis=1) > 0), 'after requiring at least 1 L1 muon matched to a good HLT track & 1 prompt or nonprompt Gen-mu', {'bypass_singular': True}),
        (ak.num(l1trk_matched_hlttrk, axis=1) > 0, 'after requiring at least 1 good L1 track matched to an unmatched, good HLT track', {'bypass_singular': True}),
    ]
    for cut_mask, label, kwargs in cut_sequence:
        event_mask = utils.add_cut(CUTFLOWS, 'Event', event_mask & cut_mask, label, **kwargs)

    utils.add_cut(CUTFLOWS, 'L1mu matched-to HLTtrk & gen-prompt', utils.objmask(l1muhlttrk_matched_prompt) & event_mask, 'after requiring event selections', bypass_group=True)
    utils.add_cut(CUTFLOWS, 'L1mu matched-to HLTtrk & gen-nonprompt', utils.objmask(l1muhlttrk_matched_nonprompt) & event_mask, 'after requiring event selections', bypass_group=True)
    utils.add_cut(CUTFLOWS, 'L1trk matched-to HLTtrk', utils.objmask(l1trk_matched_hlttrk) & event_mask, 'after requiring event selections', bypass_group=True)

    ############################
    ## Prompt and Non-prompt Muons  ##
    prompt_match = obj.getL1muMatchedL1trk(events, l1mu=l1muhlttrk_matched_prompt, l1trk=l1trk_matched_hlttrk)
    nonprompt_match = obj.getL1muMatchedL1trk(events, l1mu=l1muhlttrk_matched_nonprompt, l1trk=l1trk_matched_hlttrk)

    ############################
    ## PLOTS ##
    # Iso deltat
    fig, ax = plt.subplots()
    prompt_hist = hist.Hist(hist.axis.Regular(50, 0., 1500., name='deltat', label='Prompt '+r'$\mu$', flow=False)).fill(deltat=utils.flatnp(prompt_match['deltat'][event_mask]))
    nonprompt_hist = hist.Hist(hist.axis.Regular(50, 0., 1500., name='deltat', label='Not prompt '+r'$\mu$', flow=False)).fill(deltat=utils.flatnp(nonprompt_match['deltat'][event_mask]))
    hep.histplot([prompt_hist, nonprompt_hist], label=[prompt_hist.axes[0].label, nonprompt_hist.axes[0].label], ax=ax, histtype='step', stack=False, alpha=0.8)
    ax.legend(loc="upper right")
    ax.set_title(r'$\Delta t^{\mu}_{IsoTrk}$ for Real and non-PV Muons', y=1.0)
    ax.set_xlabel(r'$\Delta t^{\mu}_{IsoTrk}$')
    ax.set_ylabel('N. muons')
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"deltat_prompt_nonpromptIsoTrk.png"))

    fig, ax = plt.subplots()
    prompt_hist = hist.Hist(hist.axis.Regular(50, 0., 1500., name='signift', label='Prompt '+r'$\mu$', flow=False)).fill(signift=utils.flatnp(prompt_match['signift'][event_mask]))
    nonprompt_hist = hist.Hist(hist.axis.Regular(50, 0., 1500., name='signift', label='Not prompt '+r'$\mu$', flow=False)).fill(signift=utils.flatnp(nonprompt_match['signift'][event_mask]))
    hep.histplot([prompt_hist, nonprompt_hist], label=[prompt_hist.axes[0].label, nonprompt_hist.axes[0].label], ax=ax, histtype='step', stack=False, alpha=0.8)
    ax.legend(loc="upper right")
    ax.set_title(r'$\Delta t^{\mu}_{IsoTrk} / \sum_{\mu,IsoTrk}\sigma_t$ for Real and non-PV Muons', y=1.0)
    ax.set_xlabel(r'$\Delta t^{\mu}_{IsoTrk} / \sum_{\mu,IsoTrk}\sigma_t$')
    ax.set_ylabel('N. muons')
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"signift_prompt_nonpromptIsoTrk.png"))

    # Iso deltaz
    fig, ax = plt.subplots()
    prompt_hist = hist.Hist(hist.axis.Regular(50, -10., 10., name='deltaz', label='Prompt '+r'$\mu$', flow=False)).fill(deltaz=utils.flatnp(prompt_match['deltaz'][event_mask]))
    nonprompt_hist = hist.Hist(hist.axis.Regular(50, -10., 10., name='deltaz', label='Not prompt '+r'$\mu$', flow=False)).fill(deltaz=utils.flatnp(nonprompt_match['deltaz'][event_mask]))
    hep.histplot([prompt_hist, nonprompt_hist], label=[prompt_hist.axes[0].label, nonprompt_hist.axes[0].label], ax=ax, histtype='step', stack=False, alpha=0.8)
    ax.legend(loc="upper right")
    ax.set_title(r'$\Delta z^{\mu}_{IsoTrk}$ for Real and non-PV Muons', y=1.0)
    ax.set_xlabel(r'$\Delta z^{\mu}_{IsoTrk}$')
    ax.set_ylabel('N. muons')
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"deltaz_prompt_nonpromptIsoTrk.png"))

    # Iso deltat vs. deltaz
    plt.figure()
    h = hist.Hist(
        hist.axis.Regular(50, -5., 5., name='deltaz', flow=False),
        hist.axis.Regular(50, 0., 1500., name='deltat', flow=False)
    ).fill(deltaz=utils.flatnp(prompt_match['deltaz'][event_mask]), deltat=utils.flatnp(prompt_match['deltat'][event_mask]))
    h.plot2d_full()
    plt.title(r'$\Delta z^{\mu}_{IsoTrk} vs. \Delta t^{\mu}_{IsoTrk}$ for Prompt Muons', y=1.0)
    plt.xlabel(r'$\Delta z^{\mu}_{IsoTrk}$')
    plt.ylabel(r'$\Delta t^{\mu}_{IsoTrk}$')
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"deltaz_vs_deltat_promptIsoTrk.png"))
    plt.close()

    plt.figure()
    h = hist.Hist(
        hist.axis.Regular(50, -5., 5., name='deltaz', flow=False),
        hist.axis.Regular(50, 0., 1500., name='deltat', flow=False)
    ).fill(deltaz=utils.flatnp(nonprompt_match['deltaz'][event_mask]), deltat=utils.flatnp(nonprompt_match['deltat'][event_mask]))
    h.plot2d_full()
    plt.title(r'$\Delta z^{\mu}_{IsoTrk} vs. \Delta t^{\mu}_{IsoTrk}$ for Non-prompt Muons', y=1.0)
    plt.xlabel(r'$\Delta z^{\mu}_{IsoTrk}$')
    plt.ylabel(r'$\Delta t^{\mu}_{IsoTrk}$')
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"deltaz_vs_deltat_notPromptIsoTrk.png"))
    plt.close()

    # Iso
    fig, ax = plt.subplots()
    prompt_hist = hist.Hist(hist.axis.Regular(50, 0., 150., name='sumptiso', label='Prompt '+r'$\mu$', flow=False)).fill(sumptiso=utils.flatnp(an.sumPtIso(prompt_match)[event_mask]))
    nonprompt_hist = hist.Hist(hist.axis.Regular(50, 0., 150., name='sumptiso', label='Not prompt '+r'$\mu$', flow=False)).fill(sumptiso=utils.flatnp(an.sumPtIso(nonprompt_match)[event_mask]))
    hep.histplot([prompt_hist, nonprompt_hist], label=[prompt_hist.axes[0].label, nonprompt_hist.axes[0].label], ax=ax, histtype='step', stack=False, alpha=0.8)
    ax.legend(loc="upper right")
    ax.set_title(r'$\sum_{IsoTrk} p_T$ for Real and non-PV Muons', y=1.0)
    ax.set_xlabel(r'$\sum_{IsoTrk} p_T$')
    ax.set_ylabel('N. muons')
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"sumPtIso_prompt_nonpromptIsoTrk.png"))

    # RelIso
    fig, ax = plt.subplots()
    prompt_hist = hist.Hist(hist.axis.Regular(50, 0., 150., name='sumptiso', label='Prompt '+r'$\mu$', flow=False)).fill(sumptiso=utils.flatnp(an.sumPtIso(prompt_match)[event_mask] / prompt_match['mu'].pt[event_mask]))
    nonprompt_hist = hist.Hist(hist.axis.Regular(50, 0., 150., name='sumptiso', label='Not prompt '+r'$\mu$', flow=False)).fill(sumptiso=utils.flatnp(an.sumPtIso(nonprompt_match)[event_mask] / nonprompt_match['mu'].pt[event_mask]))
    hep.histplot([prompt_hist, nonprompt_hist], label=[prompt_hist.axes[0].label, nonprompt_hist.axes[0].label], ax=ax, histtype='step', stack=False, alpha=0.8)
    ax.legend(loc="upper right")
    ax.set_title(r'$\sum_{IsoTrk} p_T / p_T$ for Real and non-PV Muons', y=1.0)
    ax.set_xlabel(r'$\sum_{IsoTrk} p_T / p_T$')
    ax.set_ylabel('N. muons')
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"RelsumPtIso_prompt_nonpromptIsoTrk.png"))

if __name__ == "__main__":
    args = parser.parse_args()

    # ROOT files to use
    root_files = args.root_files.split(',')
    root_files = [(os.path.join(root_file, '*.root') if not root_file.endswith('.root') else root_file) for root_file in root_files]

    # Output directory for plots
    if args.plot_dir.find('/') < 0: plot_dir = os.path.join(os.getcwd(), args.plot_dir)
    else: plot_dir = os.path.normpath(args.plot_dir)
    os.makedirs(plot_dir, exist_ok=True)

    # Run code
    main(root_files, plot_dir, args.load_method)

    utils.print_cutflow(CUTFLOWS, 'Event', event_level=True)
    utils.print_cutflow(CUTFLOWS, 'L1mu')
    utils.print_cutflow(CUTFLOWS, 'HLTtrk')
    utils.print_cutflow(CUTFLOWS, 'L1trk')
    utils.print_cutflow(CUTFLOWS, 'L1mu matched-to HLTtrk')
    utils.print_cutflow(CUTFLOWS, 'L1trk matched-to HLTtrk')
    utils.print_cutflow(CUTFLOWS, 'L1mu matched-to HLTtrk & gen-prompt')
    utils.print_cutflow(CUTFLOWS, 'L1mu matched-to HLTtrk & gen-nonprompt')
