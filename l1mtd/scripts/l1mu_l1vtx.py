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
REQUIRED_FIELDS = ['event', 'L1GTgmtTkMuon_*', 'L1PV_*', 'hltGeneralTrack_*', 'hltPrimaryVertex4D_*', 'GenPart_*']
######################################################
    

def main(files: list[str], plot_dir: str, load_method: str):
    events = utils.load_uproot(files, load_method, filter_name=REQUIRED_FIELDS)
    event_mask = utils.add_cut(CUTFLOWS, 'Event', np.ones(ak.num(events['event'], axis=0), dtype=bool), 'before selections')

    l1mu = obj.getGoodL1mu(events, cutflows=CUTFLOWS)
    hlttrk = obj.getGoodHLTtrk(events, cutflows=CUTFLOWS)
    l1mu_matched_hlttrk = obj.getL1muMatchedHLTtrk(events, l1mu=l1mu, hlttrk=hlttrk, cutflows=CUTFLOWS)

    genpromptmu = obj.getGenmu(events, status=[1, 4096], cutflows=CUTFLOWS)
    gennonpvmu = obj.getGenmu(events, NOTstatus=[128], cutflows=CUTFLOWS)
    l1muhlttrk_matched_prompt = obj.getL1muMatchedGenmu(events, l1mu=l1mu_matched_hlttrk, genmu=genpromptmu, cutflows=CUTFLOWS)
    l1muhlttrk_matched_nonpv = obj.getL1muMatchedGenmu(events, l1mu=l1mu_matched_hlttrk, genmu=gennonpvmu, cutflows=CUTFLOWS)
    l1muhlttrk_fake = obj.getL1muMatchedGenmu(events, l1mu=l1mu_matched_hlttrk, cutflows=CUTFLOWS, anti=True)
    
    l1vtx = obj.getGoodL1vtx(events, cutflows=CUTFLOWS)
    hltvtx = obj.getGoodHLTvtx(events, cutflows=CUTFLOWS, onlyPV=True)
    l1vtx_matched_hltvtx = obj.getL1vtxMatchedHLTvtx(events, l1vtx=l1vtx, hltvtx=hltvtx, cutflows=CUTFLOWS)

    ############################
    ## EVENT SELECTIONS ##
    cut_sequence = [
        (ak.num(l1mu, axis=1) > 0, 'after requiring at least 1 good L1-mu', {}),
        (ak.num(hlttrk, axis=1) > 0, 'after requiring at least 1 good HLT track', {}),
        (ak.num(l1vtx, axis=1) > 0, 'after requiring at least 1 good L1 vertex', {}),
        (ak.num(hltvtx, axis=1) > 0, 'after requiring at least 1 good HLT vertex', {}),
        ((ak.num(genpromptmu, axis=1) > 0) | (ak.num(gennonpvmu, axis=1) > 0), 'after requiring at least 1 prompt or nonPV Gen-mu', {}),
        (ak.num(l1mu_matched_hlttrk, axis=1) > 0, 'after requiring at least 1 L1 muon matched to a good HLT track', {'bypass_singular': True}),
        ((ak.num(l1muhlttrk_matched_prompt, axis=1) > 0) | (ak.num(l1muhlttrk_matched_nonpv, axis=1) > 0) | (ak.num(l1muhlttrk_fake, axis=1) > 0), 'after requiring at least 1 L1 muon matched to a good HLT track & 1 prompt, nonPV Gen-mu, or a Fake', {'bypass_singular': True}),
        (ak.num(l1vtx_matched_hltvtx, axis=1) > 0, 'after requiring at least 1 good L1 vertex matched to the HLT PV', {'bypass_singular': True}),
    ]
    for cut_mask, label, kwargs in cut_sequence:
        event_mask = utils.add_cut(CUTFLOWS, 'Event', event_mask & cut_mask, label, **kwargs)

    utils.add_cut(CUTFLOWS, 'L1mu matched-to HLTtrk & gen-prompt', utils.objmask(l1muhlttrk_matched_prompt) & event_mask, 'after requiring event selections', bypass_group=True)
    utils.add_cut(CUTFLOWS, 'L1mu matched-to HLTtrk & gen-nonPV', utils.objmask(l1muhlttrk_matched_nonpv) & event_mask, 'after requiring event selections', bypass_group=True)
    utils.add_cut(CUTFLOWS, 'L1vtx matched-to HLTvtx', utils.objmask(l1vtx_matched_hltvtx) & event_mask, 'after requiring event selections', bypass_group=True)

    ############################
    ## Prompt and Non-prompt Muons  ##
    prompt_match = obj.getL1muMatchedL1vtx(events, l1mu=l1muhlttrk_matched_prompt, l1vtx=l1vtx_matched_hltvtx, cutflows=CUTFLOWS)
    nonpv_match = obj.getL1muMatchedL1vtx(events, l1mu=l1muhlttrk_matched_nonpv, l1vtx=l1vtx_matched_hltvtx)
    fake_match = obj.getL1muMatchedL1vtx(events, l1mu=l1muhlttrk_fake, l1vtx=l1vtx_matched_hltvtx)
    
    ############################
    ## PLOTS ##
    # L1 muon - L1 vertex deltat
    for density in [True, False]:
        prompt_hist = hist.Hist(hist.axis.Regular(50, 0., 1500., name='deltat', label='Gen-matched & PV '+r'$\mu$', flow=False)).fill(deltat=np.abs(utils.flatnp(prompt_match['deltat'])))
        nonpv_hist = hist.Hist(hist.axis.Regular(50, 0., 1500., name='deltat', label='Gen-matched & Not PV '+r'$\mu$', flow=False)).fill(deltat=np.abs(utils.flatnp(nonpv_match['deltat'])))
        fake_hist = hist.Hist(hist.axis.Regular(50, 0., 1500., name='deltat', label='No Gen-match '+r'$\mu$', flow=False)).fill(deltat=np.abs(utils.flatnp(fake_match['deltat'])))
        fig, ax = plt.subplots()
        hep.histplot([prompt_hist, nonpv_hist, fake_hist], label=[prompt_hist.label, nonpv_hist.label, fake_hist.label], ax=ax, histtype='step', stack=False, alpha=0.8, density=density)
        ax.legend(loc="upper right")
        ax.set_title(('Density ' if density else '')+r'$\Delta t^{\mu}_{vtx}$ for Real and Fake Muons')
        ax.set_xlabel(r'$\Delta t^{\mu}_{vtx}$')
        ax.set_ylabel('N. events')
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, f"deltat_real_fake{'_density' if density else ''}.png"))

    # pt vs. eta L1 muon - HLT track matching
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(rcParams["figure.figsize"][0]*2.5, rcParams["figure.figsize"][1]*1.25))
    hdenom = hist.Hist(
        hist.axis.Regular(50, 0., 100., name='pt', flow=False),
        hist.axis.Regular(50, -2.4, 2.4, name='eta', flow=False)
    ).fill(pt=utils.flatnp(l1mu.pt), eta=utils.flatnp(l1mu.eta))
    hdenom.plot2d_full(ax=ax1)
    ax1.set_title(f"{ak.sum(ak.num(l1mu, axis=1), axis=0)} "+'L1 '+r'$\mu$')
    ax1.set_xlabel(r'$\mu_{p_T}$')
    ax1.set_ylabel(r'$\mu_{\eta}$')
    fig.colorbar(image_denom, ax=ax1)
    hnum = hist.Hist(
        hist.axis.Regular(50, 0., 100., name='pt', flow=False).fill(pt=utils.flatnp(l1mu_matched_hlttrk.pt)),
        hist.axis.Regular(50, -2.4, 2.4, name='eta', flow=False).fill(eta=utils.flatnp(l1mu_matched_hlttrk.eta))
    )
    hnum.plot2d_full(ax=ax2)
    ax2.set_title(f"{ak.sum(ak.num(l1mu_matched_hlttrk, axis=1), axis=0)} "+'L1 '+r'$\mu$'+' matched to HLT track')
    ax2.set_xlabel(r'$\mu_{p_T}$')
    ax2.set_ylabel(r'$\mu_{\eta}$')
    fig.colorbar(image_num, ax=ax2)
    fig.suptitle(r'$p_T vs. \eta$ of L1 $\mu$ with and without HLT track matching')
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"l1mu_pt_vs_eta_with_without_match.png"))

    # pt vs. eta L1 muon - HLT track matching efficiency
    plt.figure(figsize=(rcParams["figure.figsize"][0]*1.2, rcParams["figure.figsize"][1]))
    image = plt.imshow((hnum / hdenom).T, extent=[xbins[0], xbins[-1], ybins[0], ybins[-1]], aspect='auto', origin='lower')
    plt.title(r'$p_T vs. \eta$ of L1 $\mu$ to HLT track matching efficiency')
    plt.xlabel(r'$\mu_{p_T}$')
    plt.ylabel(r'$\mu_{\eta}$')
    plt.colorbar(image)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"matchedl1mu_pt_vs_eta_efficiency.png"))

    # pt vs. delta t
    plt.figure()
    _, _, _, image = plt.hist2d(utils.flatnp(prompt_match['mu'].pt), np.abs(utils.flatnp(prompt_match['deltat'])), range=((0., 20.),(0., 1500.)), bins=50, label='Real (gen-matched) '+r'$\mu$')
    plt.title('Density '+r'$\mu_{p_T} vs. \Delta t^{\mu}_{vtx}$ for Real Muons')
    plt.xlabel(r'$\mu_{p_T}$')
    plt.ylabel(r'$\Delta t^{\mu}_{vtx}$')
    plt.colorbar(image)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"pt_vs_deltat_real_density.png"))

    # eta vs. delta t
    plt.figure()
    _, _, _, image = plt.hist2d(utils.flatnp(prompt_match['mu'].eta), np.abs(utils.flatnp(prompt_match['deltat'])), range=((-5., 5.),(0., 1500.)), bins=50, label='Real (gen-matched) '+r'$\mu$')
    plt.title('Density '+r'$\mu_{\eta} vs. \Delta t^{\mu}_{vtx}$ for Real Muons')
    plt.xlabel(r'$\mu_{\eta}$')
    plt.ylabel(r'$\Delta t^{\mu}_{vtx}$')
    plt.colorbar(image)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"eta_vs_deltat_real_density.png"))

    # t_tk vs. delta t
    plt.figure()
    _, _, _, image = plt.hist2d(utils.flatnp(prompt_match['mu'].t), np.abs(utils.flatnp(prompt_match['deltat'])), range=((-1500., 1500.),(0., 1500.)), bins=50, label='Real (gen-matched) '+r'$\mu$')
    plt.title('Density '+r'$\mu_t vs. \Delta t^{\mu}_{vtx}$ for Real Muons')
    plt.xlabel(r'$\mu_t$')
    plt.ylabel(r'$\Delta t^{\mu}_{vtx}$')
    plt.colorbar(image)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"ttk_vs_deltat_real_density.png"))

    # sigmat_tk vs. delta t
    plt.figure()
    _, _, _, image = plt.hist2d(utils.flatnp(prompt_match['mu']['sigmat']), np.abs(utils.flatnp(prompt_match['deltat'])), range=((0., 50.),(0., 1500.)), bins=50, label='Real (gen-matched) '+r'$\mu$')
    plt.title('Density '+r'$\mu_{\sigma_t} vs. \Delta t^{\mu}_{vtx}$ for Real Muons')
    plt.xlabel(r'$\mu_{\sigma_t}$')
    plt.ylabel(r'$\Delta t^{\mu}_{vtx}$')
    plt.colorbar(image)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"sigmattk_vs_deltat_real_density.png"))

    # t_vtx vs. delta t
    plt.figure()
    _, _, _, image = plt.hist2d(utils.flatnp(prompt_match['vtx'].t), np.abs(utils.flatnp(prompt_match['deltat'])), range=((-1500., 1500.),(0., 1500.)), bins=50, label='Real (gen-matched) '+r'$\mu$')
    plt.title('Density '+r'$vtx_t vs. \Delta t^{\mu}_{vtx}$ for Real Muons')
    plt.xlabel(r'$vtx_t$')
    plt.ylabel(r'$\Delta t^{\mu}_{vtx}$')
    plt.colorbar(image)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"tvtx_vs_deltat_real_density.png"))

    # sigmat_vtx vs. delta t
    plt.figure()
    _, _, _, image = plt.hist2d(utils.flatnp(prompt_match['vtx']['sigmat']), np.abs(utils.flatnp(prompt_match['deltat'])), range=((0., 50.),(0., 1500.)), bins=50, label='Real (gen-matched) '+r'$\mu$')
    plt.title('Density '+r'$vtx_{\sigma_t} vs. \Delta t^{\mu}_{vtx}$ for Real Muons')
    plt.xlabel(r'$vtx_{\sigma_t}$')
    plt.ylabel(r'$\Delta t^{\mu}_{vtx}$')
    plt.colorbar(image)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"sigmatvtx_vs_deltat_real_density.png"))

    # x vs. delta t
    plt.figure()
    _, _, _, image = plt.hist2d(utils.flatnp(prompt_match['vtx'].x), np.abs(utils.flatnp(prompt_match['deltat'])), range=((-0.005, 0.005),(0., 1500.)), bins=50, label='Real (gen-matched) '+r'$\mu$')
    plt.title('Density '+r'$vtx_x vs. \Delta t^{\mu}_{vtx}$ for Real Muons')
    plt.xlabel(r'$vtx_x$')
    plt.ylabel(r'$\Delta t^{\mu}_{vtx}$')
    plt.colorbar(image)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"x_vs_deltat_real_density.png"))

    # y vs. delta t
    plt.figure()
    _, _, _, image = plt.hist2d(utils.flatnp(prompt_match['vtx'].y), np.abs(utils.flatnp(prompt_match['deltat'])), range=((-0.005, 0.005),(0., 1500.)), bins=50, label='Real (gen-matched) '+r'$\mu$')
    plt.title('Density '+r'$vtx_y vs. \Delta t^{\mu}_{vtx}$ for Real Muons')
    plt.xlabel(r'$vtx_y$')
    plt.ylabel(r'$\Delta t^{\mu}_{vtx}$')
    plt.colorbar(image)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"y_vs_deltat_real_density.png"))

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
    utils.print_cutflow(CUTFLOWS, 'L1vtx')
    utils.print_cutflow(CUTFLOWS, 'HLTvtx')
    utils.print_cutflow(CUTFLOWS, 'L1mu matched-to HLTtrk')
    utils.print_cutflow(CUTFLOWS, 'L1vtx matched-to HLTvtx')
    utils.print_cutflow(CUTFLOWS, 'L1mu matched-to HLTtrk & gen-prompt')
    utils.print_cutflow(CUTFLOWS, 'L1mu matched-to HLTtrk & gen-nonPV')
