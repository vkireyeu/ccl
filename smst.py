#!/usr/bin/env python3

"""
Example of post-processing script for CCL sMST.

The macro also contains optional GEMINI++ support for de-excitation
of hot clusters. However, in its present state it must not be used.
"""



import sys
try:
    import os
    import argparse
    import math
    import glob
    import logging
    import re
    import gzip
    import ROOT
    from rich import print
    from collections import defaultdict
    from rich.console import Console
    from rich.table import Table
    from rich.logging import RichHandler
    import cppyy
    import ctypes.util
    import time as tm


except ModuleNotFoundError as err:
    missing = err.name
    sys.stderr.write(
        f'Error: missing required module {missing}.\n'
        f'Please install it with: pip install {missing}\n\n'
    )
    sys.exit(1)


def datgz_open(filename, mode='rt'):
    with open(filename, 'rb') as test_f:
        magic = test_f.read(2)
    if magic == b'\x1f\x8b':
        return gzip.open(filename, mode)
    else:
        return open(filename, mode)


# -----------------------------------------------------------
# Logging settings
# -----------------------------------------------------------
LOG_MORE   = 15
setattr(logging, 'MORE',   LOG_MORE)
def more(self, message, *args, **kws):
    if self.isEnabledFor(LOG_MORE):
        self._log(LOG_MORE, message, args, **kws)
logging.Logger.more = more


LOG_DETAIL =  9
setattr(logging, 'DETAIL', LOG_DETAIL)
def detail(self, message, *args, **kws):
    if self.isEnabledFor(LOG_DETAIL):
        self._log(LOG_DETAIL, message, args, **kws)
logging.Logger.detail = detail
# -----------------------------------------------------------


# -----------------------------------------------------------
# Arguments parser
# -----------------------------------------------------------
parser = argparse.ArgumentParser(
                    prog        = 'smst.py',
                    description = 'MST + tracking program (sMST) for CCL')

parser.add_argument('-i', '--input',  metavar = 'INPUT.dat',
                    help     = 'Input file with baryons only.',
                    required = True)
parser.add_argument('--mesons',  metavar = 'mesons.dat',
                    help     = 'Additional input file with baryons and mesons',
                    required = True)

parser.add_argument('-o', '--output' , metavar = 'OUTPUT.dat',
                    help     = 'Output ASCII file',
                    required = True)

parser.add_argument('-s', '--subs', metavar = 'SUBS',
                    help    = 'Number of subsequent runs in the input file',
                    type    = int,
                    default = 1)

parser.add_argument('--root',  metavar = 'OUTPUT.root',
                    help     = 'Output ROOT file',
                    required = False)

parser.add_argument('-g', '--gemini',
                    help   = 'Pass MST clusters through GEMINI++',
                    action = 'store_true')


parser.add_argument('--exclude-spectators',
                    help   = 'Bypass stabilization and binding-energy selection for spectators',
                    action = 'store_true')

parser.add_argument('--eos', metavar = 'EOS',
                    help = 'Equation-of-state preset (0, 1, 2); replace model parameters before use (default: 0)',
                    type = int,
                    choices = (0, 1, 2),
                    default = 0)

parser.add_argument('-r', '--radius', metavar = 'DELTA_R',
                    help = 'Clusterization radius in fm',
                    type = float,
                    default = 4.0)

parser.add_argument('-p', '--momentum', metavar = 'DELTA_P',
                    help = 'Constituents momentum cut (GeV/c) in the cluster COM frame',
                    type = float)

parser.add_argument('-e', '--event',  metavar = 'EVENT',
                    help     = 'Number of events to proceed',
                    type     = int,
                    default  = 1)

parser.add_argument('-l', '--last-step',  metavar = 'LAST_STEP',
                    help     = 'Last time step number (or total number of time steps)',
                    type     = int,
                    default  = 26)

parser.add_argument('-v', '--verbose',
                    help     = 'Increase verbosity (-v, -vv, -vvv, -vvvv)',
                    action   = 'count',
                    default  = 0)

parser.add_argument('--no-print',
                    help   = 'Do not print script description at startup',
                    action = 'store_true')
# -----------------------------------------------------------


# Parsing
args        = parser.parse_args()
delta_r     = args.radius
delta_p     = args.momentum
EVT         = args.event
last_tstep  = args.last_step
SUBS        = args.subs

in_file     = args.input
mesons_file = args.mesons

ascii_file  = args.output
root_file   = args.root

if __doc__ and not args.no_print:
    print(__doc__.strip())
    print('\nTo suppress this print, use --no-print.')

GEMINI     = args.gemini
if GEMINI:
    GEMINI = False  #        !!!DO NOT USE UNLESS YOU KNOW WHAT YOU DO!!!


ROOT_FILE = None
if root_file:
    ROOT_FILE = ROOT.TFile.Open(root_file, 'RECREATE')
    ROOT_FILE.cd()

ROOT.gROOT.SetBatch(True)
ROOT.gStyle.SetErrorX(0) 


# Decide the logging level
level = logging.WARNING
if args.verbose == 1:
    level = logging.INFO
elif args.verbose == 2:
    level = logging.MORE
elif args.verbose == 3:
    level = logging.DEBUG
elif args.verbose >= 4:
    level = logging.DETAIL


logging.basicConfig(
    level=level,
    format='%(message)s',
    handlers=[RichHandler(rich_tracebacks = True,
                          show_level      = False,
                          show_time       = False,
                          show_path       = False,
                          markup          = True)],
)

logger = logging.getLogger('smst')


# -----------------------------------------------------------
#               Load CCL C++ library
# -----------------------------------------------------------
cppyy.include('libccl.h')
cppyy.load_library('libccl')

CCParticle = cppyy.gbl.CCParticle
CCParticle_vector = cppyy.gbl.std.vector[CCParticle]
ParticleType = cppyy.gbl.ParticleType


SkyrmeInput   = cppyy.gbl.SkyrmeInput
SkyrmeFormula = cppyy.gbl.SkyrmeFormula

# Model dependent Skyrme form -- check what is in the model first
def my_skyrme(in_):
    V = 0.0
    for density in in_.pair_density:
        V += in_.alpha0 * density \
           + in_.beta0  * (density ** in_.gamma)
    return V


# Model-dependent placeholders: replace every preset with your model values.
# These are example numbers, not physical Hard/Soft/Soft-MD parameters.
EOS_PARAMETERS = {
    0: (-0.8, 0.5, 1.0),  # REPLACE: alpha, beta, gamma
    1: (-0.8, 0.5, 1.0),  # REPLACE: alpha, beta, gamma
    2: (-0.8, 0.5, 1.0),  # REPLACE: alpha, beta, gamma
}
ALPHA, BETA, GAMMA = EOS_PARAMETERS[args.eos]

# Settings
clusterizer = cppyy.gbl.CClusterizer()
clusterizer.setRadius(delta_r)      # dr in fm
if delta_p:
    clusterizer.setMomentum(delta_p)
    clusterizer.setCheckMomentum(True)

# Model dependent QMD parameters
# Replace everything!
clusterizer.setAl(4.0)                       # REPLACE
clusterizer.setSal(7.0)                      # REPLACE
clusterizer.setHyPot(2./3.)                  # REPLACE
clusterizer.setAlphaBetaGamma(ALPHA, BETA, GAMMA) # REPLACE presets above

clusterizer.setComputeEbind(True)
clusterizer.setSkyrmeFormula(SkyrmeFormula(my_skyrme))
clusterizer.setTrackingUseEbind(True)
clusterizer.setTrackingEbindCut(0)
# -----------------------------------------------------------



# -----------------------------------------------------------
# GEMINI++       !!!DO NOT USE UNLESS YOU KNOW WHAT YOU DO!!!
# -----------------------------------------------------------
if GEMINI:
    cppyy.include('gemini/CNucleus.h')
    cppyy.load_library('libGemini')

    mass_model   = cppyy.gbl.CMass.instance()
    u_mev        = 931.49410242
    electron_mev = 0.51099895
    c_cm_ns      = 29.9792458
# -----------------------------------------------------------




# -----------------------------------------------------------
# Spectators selection
# -----------------------------------------------------------
NUCLEON_MASS   = 0.938    # GeV
FERMI_MOMENTUM = 0.300    # GeV/c

FERMI_RAPIDITY    = math.asinh(FERMI_MOMENTUM / NUCLEON_MASS)
SPECTATOR_KIN_CUT = NUCLEON_MASS * (math.cosh(FERMI_RAPIDITY) - 1.0)

spectator_clusters_per_event = defaultdict(dict)

def is_spectator(cluster, beam_gamma, beam_gamma_beta):
    if not args.exclude_spectators:
        return False

    A = len(cluster.getChilds())
    if A == 0:
        return False

    # Smaller energy in the projectile or target rest frame (NN-CM input).
    energy_beam_frame = (
        beam_gamma * cluster.getE()
        - beam_gamma_beta * abs(cluster.getPz())
    )
    kinetic_per_baryon = (energy_beam_frame - cluster.getMass()) / A
    return kinetic_per_baryon < SPECTATOR_KIN_CUT


# Some QA hists
if ROOT_FILE:
    heatmap  = ROOT.TH2D('heatmap', '; y; A', 120, -3, 3, 200, 1, 200)
    impact   = ROOT.TH2D('impact',  '; b; n_{free baryons} + n_{clusters}', 160, 0, 16, 400, 0, 400)
# -----------------------------------------------------------

evt = -1

stable_clusters_per_event   = defaultdict(dict)
last_step_baryons_per_event = defaultdict(dict)
impact_per_event            = defaultdict(dict)
participants_per_event      = defaultdict(dict)

logger.info(f'File {in_file}')
with datgz_open(in_file, 'rt') as f:
    while True:
        fbuffer = f.readline()
        if not fbuffer:
            break  # End of file
        line = fbuffer.strip().split()
        evt  = int(line[0])
        sub  = int(line[1])
        imp  = float(line[2])
        time = float(line[3])
        step = int(line[4])
        beam_gamma = 1.0
        beam_gamma_beta = 0.0
        if args.exclude_spectators:
            beam_kinetic_energy = float(line[9]) * 0.001  # MeV -> GeV/nucleon
            beam_gamma_beta = math.sqrt(beam_kinetic_energy / (2.0 * NUCLEON_MASS))
            beam_gamma = math.sqrt(1.0 + beam_gamma_beta**2)

        if sub > SUBS:
            break
        impact_per_event[sub][evt] = imp

        fbuffer = f.readline()

        fbuffer = f.readline()
        if not fbuffer:
            break  # End of file

        # Parse first line (event header)
        line = fbuffer.strip().split()
        npart = int(line[0])

        logger.detail(f' * * * * * * * * * * * * * * * * * * * * * * * *')
        logger.more(f'  Sub {sub}, Event {evt}, Time {time}, Step {step}, Npart = {npart}')
        logger.detail(f' * * * * * * * * * * * * * * * * * * * * * * * *')


        p    = CCParticle()
        pvec = CCParticle_vector()
        if evt not in stable_clusters_per_event[sub]:
            stable_clusters_per_event[sub][evt] = CCParticle_vector()


        # -----------------------------------------------------------
        # Loop over particles in the event
        # -----------------------------------------------------------
        for i in range(npart):
            fbuffer = f.readline()
            if not fbuffer:
                break

            particle = fbuffer.strip().split()
            pnr = int(particle[0])
            pid = int(particle[1])
            px, py, pz  = map(float, particle[2:5])
            x, y, z, m  = map(float, particle[5:9])
            uid         = int(particle[11])
            ptime       = float(particle[16])

            pdg = -1
            charge = 0
            if pid == 0:
                pdg = 2112
            elif pid == 1:
                pdg = 2212
                charge = 1
            elif pid == 17:
                pdg = 3122
            elif pid == 18:
                pdg = 3212

            p.setIDS(-1, pdg, pnr)
            p.setCharge(charge)
            p.setPosition(x, y, z, 0)
            p.setMomentum(px, py, pz, m)
            p.setCollisionTime(ptime)
            p.setUniqueID(uid)
            pvec.push_back(p)

        if step == last_tstep:
            last_step_baryons_per_event[sub][evt] = CCParticle_vector()
            for b in pvec:
                last_step_baryons_per_event[sub][evt].push_back(b)

        particles_after_mst = clusterizer.makeMST(pvec)

# Spectators selection
        spectators     = CCParticle_vector()
        spectator_uids = set()
        tracking_input = CCParticle_vector()

        for particle in particles_after_mst:
            if particle.getType() >= 3 and is_spectator(particle, beam_gamma, beam_gamma_beta):
                spectators.push_back(particle)
                spectator_uids.update(ch.getUniqueID() for ch in particle.getChilds())
            else:
                tracking_input.push_back(particle)

        stable = stable_clusters_per_event[sub][evt]
        if len(tracking_input):
            clusterizer.updateStableVector(tracking_input, time, stable)
        else:
            stable.clear()


# second pass of the MST after current step clusters stabilisation
# with this block it is full "sMST"
        stable_uids = spectator_uids.copy()
        for cluster in stable_clusters_per_event[sub][evt]:
            for cluster_child in cluster.getChilds():
                stable_uids.add(cluster_child.getUniqueID())

        pvec = [b for b in pvec if b.getUniqueID() not in stable_uids]

        second_burn = clusterizer.makeMST(pvec)
        for particle in second_burn:
            ptype = particle.getType()
            if ptype < 3:
                continue
            if is_spectator(particle, beam_gamma, beam_gamma_beta):
                spectators.push_back(particle)
                continue
            ebind = particle.getBindingEnergy()
            if ebind < 0:
                time_check_passed = True
                for cluster_child in particle.getChilds():
                    if cluster_child.getCollisionTime() > time:
                        time_check_passed = False
                        break
                if time_check_passed:
                    stable_clusters_per_event[sub][evt].push_back(particle)
# ^^^^^^
# -----------------------------------------------------------
        spectator_clusters_per_event[sub][evt] = spectators



# -----------------------------------------------------------
# Block to find when cluster was stable for last time before storing it
# This updates constituents (for their momentum) to conserve excitation
# -----------------------------------------------------------
        current_step_clusters = {}
        for particle in particles_after_mst:
            if particle.getType() < 3:
                continue

            child_ids = []
            for child in particle.getChilds():
                child_ids.append(str(child.getUniqueID()))

            child_ids.sort()
            cluster_key = ",".join(child_ids)
            current_step_clusters[cluster_key] = particle

        for particle in second_burn:
            if particle.getType() < 3:
                continue

            child_ids = []
            for child in particle.getChilds():
                child_ids.append(str(child.getUniqueID()))

            child_ids.sort()
            cluster_key = ",".join(child_ids)
            current_step_clusters[cluster_key] = particle

        for i in range(len(stable_clusters_per_event[sub][evt])):
            cluster = stable_clusters_per_event[sub][evt][i]

            child_ids = []
            for child in cluster.getChilds():
                child_ids.append(str(child.getUniqueID()))

            child_ids.sort()
            cluster_key = ",".join(child_ids)

            if cluster_key in current_step_clusters:
                current_cluster = current_step_clusters[cluster_key]
                if current_cluster.getBindingEnergy() <= 0:
                    stable_clusters_per_event[sub][evt][i] = current_cluster
# -----------------------------------------------------------




for sub, events in spectator_clusters_per_event.items():
    for evt, spectators in events.items():
        for cluster in spectators:
            stable_clusters_per_event[sub][evt].push_back(cluster)


# -----------------------------------------------------------
# particles from mesons file (but can be repeated baryons)
# -----------------------------------------------------------
mes_particles_per_event = defaultdict(lambda: defaultdict(list))
logger.info(f'File {mesons_file}')
with datgz_open(mesons_file, 'rt') as f:
    while True:
        header = f.readline() # header 1
        if not header:
            break

        line = header.strip().split()
        if len(line) < 3:
            continue

        npart   = int(line[0])
        mes_sub = int(line[1])
        mes_evt = int(line[2])

        header = f.readline() # header 2
        if not header:
            break
        line = header.strip().split()
        if len(line) < 3:
            continue
        nparticipants = int(line[0])
        participants_per_event[mes_sub][mes_evt] = nparticipants 

        for _ in range(npart):
            fbuffer = f.readline()
            if not fbuffer:
                break
            particle = fbuffer.strip().split()
            if len(particle) < 9:
                continue
            mes_particles_per_event[mes_sub][mes_evt].append(particle)
# -----------------------------------------------------------



# -----------------------------------------------------------
# GEMINI++       !!!DO NOT USE UNLESS YOU KNOW WHAT YOU DO!!!
# -----------------------------------------------------------
if GEMINI:
    gemini_particles_per_event = defaultdict(lambda: defaultdict(list))

    proton_excess = mass_model.getExpMass(1, 1)
    neutron_excess = mass_model.getExpMass(0, 1)

    for sub in stable_clusters_per_event:
        for ev in stable_clusters_per_event[sub]:
            for cl in stable_clusters_per_event[sub][ev]:
                px, py, pz = cl.getPx(), cl.getPy(), cl.getPz()
                pdg = cl.getPID()
                A = (pdg // 10) % 1000
                Z = (pdg // 10000) % 1000
                L = (pdg // 10000000) % 10

                # Preserve hypernuclei without passing them to GEMINI.
                if L != 0:
                    gemini_particles_per_event[sub][ev].append((pdg, px, py, pz, cl.getE(), A))
                    continue

                if mass_model.chart.getIndex(Z, A) < 0:
                    gemini_particles_per_event[sub][ev].append((pdg, px, py, pz, cl.getE(), A))
                    continue

                # getExpMass already includes GEMINI's model fallback.
                mass_excess = mass_model.getExpMass(Z, A)
                M0 = A * u_mev + mass_excess - Z * electron_mev  # MeV

                # Ground-state energy relative to free nucleons, in MeV.
                ground_binding = mass_excess - Z * proton_excess - (A - Z) * neutron_excess

                # CCL binding energy is per baryon, in GeV.
                excitation_energy = (1000.0 * A * cl.getBindingEnergy() - ground_binding)
                if not math.isfinite(excitation_energy):
                    raise ValueError(f'Non-finite excitation for Z={Z}, A={A}')

                # Below the GEMINI ground-state reference: preserve without decay.
                if excitation_energy <= 0.0:
                    gemini_particles_per_event[sub][ev].append((pdg, px, py, pz, cl.getE(), A))
                    continue

                # Keep parent momentum; reconstruct its excited mass.
                parent_mass = (M0 + excitation_energy) / 1000.0  # GeV
                pe = math.sqrt(px*px + py*py + pz*pz + parent_mass*parent_mass)
                bx, by, bz = px / pe, py / pe, pz / pe
                gamma = pe / parent_mass

                cppyy.gbl.CNucleus.resetGlobal()
                # Zero input spin remains an approximation.
                heavy = cppyy.gbl.CNucleus(Z, A, excitation_energy, 0.0)
                heavy.__python_owns__ = False
                heavy.decay()

                n = heavy.getNumberOfProducts()
                for i in range(n):
                    prod = heavy.getProducts(i)
                    prod.__python_owns__ = False
                    mom = prod.getMomentumVector()
                    z = int(prod.iZ)
                    a = int(prod.iA)

                    if z == 1 and a == 1:
                        prod_pdg = 2212
                    elif z == 0 and a == 1:
                        prod_pdg = 2112
                    else:
                        prod_pdg = 1000000000 + z * 10000 + a * 10

                    prod_mass_excess = mass_model.getExpMass(z, a)
                    prod_m0_mev = (
                        a * u_mev + prod_mass_excess - z * electron_mev
                    )
                    prod_m_mev = prod_m0_mev + prod.fEx

                    e_local = math.sqrt(mom[0]**2 + mom[1]**2 + mom[2]**2 + prod_m_mev**2)
                    bp = bx * mom[0] + by * mom[1] + bz * mom[2]

                    # Equivalent boost formula, also valid at zero velocity.
                    boost = gamma * e_local + gamma**2 / (gamma + 1.0) * bp

                    prod_px = (mom[0] + boost * bx) / 1000.0
                    prod_py = (mom[1] + boost * by) / 1000.0
                    prod_pz = (mom[2] + boost * bz) / 1000.0
                    prod_e = gamma * (e_local + bp) / 1000.0

                    gemini_particles_per_event[sub][ev].append((prod_pdg, prod_px, prod_py, prod_pz, prod_e, a))
# -----------------------------------------------------------



# -----------------------------------------------------------
# Output
# -----------------------------------------------------------
out_ev = 0
with open(ascii_file, 'wt') as af:
    for sub in sorted(stable_clusters_per_event):
        for ev in sorted(stable_clusters_per_event[sub]):
            bound_uids = set()
            for cl in stable_clusters_per_event[sub][ev]:
                for ch in cl.getChilds():
                    bound_uids.add(ch.getUniqueID())

            selected_mes = []
            for particle in mes_particles_per_event[sub].get(ev, []):
                pdg        = int(particle[0])
                charge     = int(particle[1])
                px, py, pz = map(float, particle[2:5])
                energy     = float(particle[5])
                uid        = int(particle[8])

                if pdg < 999:
                    selected_mes.append((pdg, px, py, pz, energy, uid))
                    continue
                else:
                    if uid in bound_uids:
                        continue
                    selected_mes.append((pdg, px, py, pz, energy, uid))

            if GEMINI:
                total_particles = len(gemini_particles_per_event[sub][ev]) + len(selected_mes)
            else:
                total_particles = len(stable_clusters_per_event[sub][ev])  + len(selected_mes)

            out_ev += 1
            af.write(f'{out_ev:6d} {total_particles:4d} {impact_per_event[sub][ev]:8.4f} {participants_per_event[sub][ev]:6d}\n')

            if ROOT_FILE:
                impact.Fill(impact_per_event[sub][ev], total_particles)

            if GEMINI:
                for pdg, px, py, pz, energy, a in gemini_particles_per_event[sub][ev]:
                    af.write(f'{pdg:12d} {px:9.5f} {py:9.5f} {pz:9.5f} {energy:9.5f}\n')
                    if ROOT_FILE:
                        y = 0.5 * math.log((energy + pz) / (energy - pz))
                        heatmap.Fill(y, a)
            else:
                for particle in stable_clusters_per_event[sub][ev]:
                    af.write(f'{particle.getPID():12d} {particle.getPx():9.5f} {particle.getPy():9.5f} {particle.getPz():9.5f} {particle.getE():9.5f}\n')
                    if ROOT_FILE:
                        A = particle.getChilds().size()
                        heatmap.Fill(particle.getRapidity(), A)

            for pdg, px, py, pz, energy, _ in selected_mes:
                af.write(f'{pdg:12d} {px:9.5f} {py:9.5f} {pz:9.5f} {energy:9.5f}\n')
                if ROOT_FILE:
                    y = 0.5 * math.log((energy + pz) / (energy - pz))
                    heatmap.Fill(y, 1)
# -----------------------------------------------------------

if ROOT_FILE:
    ROOT_FILE.Write()
    ROOT_FILE.Close()
