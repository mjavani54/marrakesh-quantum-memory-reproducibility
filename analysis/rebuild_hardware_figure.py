#!/usr/bin/env python3
"""Verify the archived Marrakesh counts and regenerate the hardware figure and data."""

import csv
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from io import StringIO
from json import loads
from math import isclose, log, sqrt
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from scipy.stats import beta, binom


COUNT_FIELDS = ("calibration_ones", "calibration_shots", "witness_passes", "witness_shots")
PREPARATIONS = ("Original", "Driven identity", "Driven Z")


def read_archive(path, prefix):
    files = {}
    with ZipFile(path) as archive:
        for member in archive.infolist():
            if not member.is_dir() and not member.filename.startswith("__MACOSX/"):
                name = PurePosixPath(member.filename).name
                if name in files:
                    raise ValueError(f"Duplicate member {name} in {path.name}.")
                files[name] = archive.read(member)
    job, raw, summary = (loads(files[f"{prefix}_{suffix}.json"]) for suffix in ("job", "bitstrings", "summary"))
    if job["job_id"] != raw["job_id"] or job["job_id"] != summary["job_id"]:
        raise ValueError(f"Job IDs disagree in {path.name}.")
    circuit_digest = job.get("submitted_circuits_sha256",job.get("compiled_circuits_sha256"))
    if sha256(files["submitted_circuits.qpy"]).hexdigest() != circuit_digest:
        raise ValueError(f"Circuit digest mismatch in {path.name}.")
    return job, raw, summary, files


def decode(shots, width, mask, expected):
    if any(len(shot) != width or set(shot) - {"0", "1"} for shot in shots):
        raise ValueError("A measured bitstring does not match the circuit register width.")
    flipped = mask.count("1") % 2
    return sum(((shot.count("1") % 2) ^ flipped) == expected for shot in shots)


def witness_metrics(calibration, nc, passes, nw, contents, digest):
    if sha256(contents).hexdigest() != digest:
        raise ValueError("The witness table does not match its frozen digest.")
    rows = list(csv.DictReader(StringIO(contents.decode("utf-8"))))
    if len(rows) != nc + 1:
        raise ValueError("The witness table has the wrong number of calibration rows.")
    fields = tuple(rows[0])
    if [int(row[fields[0]]) for row in rows] != list(range(nc + 1)):
        raise ValueError("The cutoff table calibration indices are invalid.")
    table = np.array([int(row[fields[1]]) for row in rows])
    if np.any(np.diff(table) < 0):
        raise ValueError("The cutoff is expected to increase monotonically.")
    return dict(zip(COUNT_FIELDS, (calibration, nc, passes, nw))) | {"cutoff": int(table[calibration])}, table


def certify_size(table, nc, nw, cflip, wflip):
    gain = 1 - 2*cflip
    grid = np.linspace(cflip, cflip + gain/4, 513)
    envelope = wflip + (1 - 2*wflip)*(2 + 4*(grid[1:] - cflip)/gain)/3
    weights = binom.pmf(np.arange(nc+1), nc, grid[:-1, None])
    tails = binom.sf(table[None, :] - 1, nw, np.clip(envelope[:, None],0,1))
    return float(np.max(np.sum(weights*tails, axis=1))) + 1e-12 + 0.01


def pilot_readout(path):
    with path.open(newline="", encoding="utf-8") as handle:
        controls = list(csv.DictReader(handle))
    intervals = defaultdict(list)
    for row in controls:
        n, k = int(row["shots"]), int(row["errors"])
        tail = 0.01/12
        intervals[row["readout"]].append((beta.ppf(tail,k,n+1-k), beta.isf(tail,k+1,n-k)))
    if [len(intervals[key]) for key in ("calibration", "witness_parity")] != [2,4]:
        raise ValueError("The expected pilot assignment controls are missing.")
    return {key: np.mean(bounds, axis=0).tolist() for key,bounds in intervals.items()}


def pilot(data):
    job, raw, summary, files = read_archive(data/"marrakesh_pilot_run_v2.zip", "pilot")
    strings = raw["bitstrings_by_block"]
    if len(strings) != len(job["shot_blocks"]) or sum(map(len,strings)) != job["hardware_shots"]:
        raise ValueError("The pilot bitstrings disagree with the submission plan.")
    shots, events = Counter(), Counter()
    for block, readout in zip(job["shot_blocks"], strings):
        variant = job["variants"][block["variant_index"]]
        group, basis, mask = [variant[key] for key in ("group", "setting", "mask")]
        used = readout[:block["scored_shots"]]
        shots[group] += len(used)
        events[group] += decode(used, len(mask), mask, int(group == "calibration" or basis == "Y"))
    values, table = witness_metrics(events["calibration"],shots["calibration"],events["witness"],shots["witness"],
                                   files["qualified_rejection_thresholds.csv"],job["cutoff_table_sha256"])
    if any(values[key] != summary[key] for key in COUNT_FIELDS) or values["cutoff"] != summary["minimum_witness_passes_to_reject"]:
        raise ValueError("Pilot rescoring differs from the recorded summary.")
    intervals = pilot_readout(data/"pilot_readout_counts.csv")
    bound = certify_size(table,shots["calibration"],shots["witness"],
                         intervals["calibration"][0],intervals["witness_parity"][0])
    if not isclose(bound,summary["modeled_false_positive_upper_bound"],abs_tol=1e-11):
        raise ValueError("The recalculated pilot certificate differs from the recorded value.")
    return values | {"modeled_size_bound":bound,"readout_intervals":intervals}, job


def phase_intervention(data):
    job, raw, summary, _ = read_archive(data/"marrakesh_dephasing_run.zip", "dephasing")
    pubs = raw["bitstrings_by_pub"]
    if len(pubs) != 2*len(job["pairs"]) or sum(map(len,pubs)) != job["hardware_shots"]:
        raise ValueError("The single-phase run is incomplete.")
    transverse = []
    for i,pair in enumerate(job["pairs"]):
        axis, mask = pair["basis"], pair["mask"]
        index = 2*i + pair["first_phase"]
        other = 2*i + 1 - pair["first_phase"]
        delta = decode(pubs[index],2,mask,int(axis=="Y")) - decode(pubs[other],2,mask,int(axis=="Y"))
        if axis in "XY":
            transverse.append(delta)
    if len(transverse) != 32 or min(transverse) <= 0:
        raise ValueError("Expected 32 strictly positive transverse differences for this archive.")
    info = {"pairs":len(transverse),"one_sided_p":2.0**(-len(transverse)),
            "baseline_minus_dephased":sum(transverse)/(2*len(transverse)*job["shots_per_pub"])}
    if not isclose(info["one_sided_p"],summary["transverse_primary_test"]["one_sided_p_value"],rel_tol=1e-12):
        raise ValueError("The paired test differs from the recorded result.")
    return info, job


def retrieval_metrics(blocks, indexed, recorded, shots_per_pub=64):
    counts, sizes = defaultdict(lambda:[0]*6), Counter()
    for i,block in enumerate(blocks):
        basis, mask = block["basis"], block["mask"]
        sizes[basis] += shots_per_pub
        for slot,cond in enumerate(block["order"]):
            sample = indexed[i,slot]
            if len(sample) != shots_per_pub:
                raise ValueError("A retrieval PUB is incomplete.")
            counts[basis][cond] += decode(sample,2,mask,int(basis=="Y"))
    n = sizes["X"]+sizes["Y"]
    if n != 2048 or sizes["Z"] != 1024:
        raise ValueError("The expected matched retrieval shot counts were not present.")
    xy = [a+b for a,b in zip(counts["X"],counts["Y"])]
    contrast = dict(zip(PREPARATIONS, ((xy[i]-xy[i+1])/n for i in (0,2,4))))
    res = (contrast["Driven identity"]+contrast["Driven Z"])/2
    radius = sqrt(log(120)/(2*n))
    intervals = {prep:(contrast[prep] - radius*sqrt(2),contrast[prep] + radius*sqrt(2))
                 for prep in PREPARATIONS[:2]}
    intervals["Residual"] = res-radius, res+radius
    upper = max(abs(x) for x in intervals["Residual"])
    if not isclose(upper,recorded["transverse_bounds"]["absolute_residual_upper_bound"],abs_tol=1e-12):
        raise ValueError("The recomputed residual does not match the recorded bound.")
    return {"transverse":contrast,"residual":res,"intervals":intervals,"absolute_upper":upper,
            "relative_upper":upper/intervals["Driven identity"][0],"counts":dict(counts)}


def retrieval(data):
    job, raw, summary, _ = read_archive(data/"marrakesh_retrieval_control_run.zip", "retrieval_control")
    pubs = raw["bitstrings_by_pub"]
    if len(pubs) != 6*len(job["blocks"]) or sum(map(len,pubs)) != job["hardware_shots"]:
        raise ValueError("The retrieval control run is incomplete.")
    return retrieval_metrics(job["blocks"],{divmod(i,6):s for i,s in enumerate(pubs)},summary), job


def confirmation(data):
    job, raw, summary, files = read_archive(data/"marrakesh_confirm_run.zip", "confirm")
    pubs = raw["bitstrings_by_pub"]
    if len(pubs) != len(job["plan"]) or sum(map(len,pubs)) != job["hardware_shots"]:
        raise ValueError("The confirmation run is incomplete.")
    counts, events = Counter(), Counter()
    indexed = {}
    for spec, strings in zip(job["plan"],pubs):
        group, basis, mask = [spec[key] for key in ("group", "setting", "mask")]
        if group == "retrieval":
            indexed[spec["phase_block"],spec["phase_slot"]] = strings
        elif group == "readout":
            counts[basis] += len(strings)
            events[basis] += len(strings) - decode(strings,len(basis),"",basis.count("1")%2)
        else:
            used = strings[:spec["keep"]]
            counts[group] += len(used)
            events[group] += decode(used,len(mask),mask,int(group=="bypass" or basis=="Y"))
    values, table = witness_metrics(events["bypass"],counts["bypass"],events["witness"],counts["witness"],
                                   files["confirmatory_cutoffs.csv"],job["thresholds"]["cutoff_sha256"])
    controls = {state:{"shots":counts[state],"errors":events[state]} for state in ("0","1","00","01","10","11")}
    if controls != summary["readout_controls"] or any(values[key] != summary["witness"][key] for key in (*COUNT_FIELDS,"cutoff")):
        raise ValueError("Confirmation scoring differs from the recorded summary.")
    bound = certify_size(table,counts["bypass"],counts["witness"],0.0,0.0)
    if not isclose(bound,summary["witness"]["modeled_false_positive_upper"],abs_tol=1e-11):
        raise ValueError("The recalculated confirmation certificate differs from the recorded value.")
    phase = retrieval_metrics(job["retrieval_blocks"],indexed,summary["retrieval_control"])
    passed = (max(row["errors"] for row in controls.values()) <= 31 and values["witness_passes"] >= values["cutoff"]
              and all(phase["intervals"][prep][0] >= .40 for prep in PREPARATIONS[:2]) and phase["absolute_upper"] <= .05)
    if passed != summary["confirmation_criteria_met"]:
        raise ValueError("The recalculated confirmation decision differs from the recorded decision.")
    return values | {"modeled_size_bound":bound,"readout":controls}, phase, job


def verify(data):
    pre, pilot_job = pilot(data)
    paired, paired_job = phase_intervention(data)
    dev, dev_job = retrieval(data)
    confirm, phase, job = confirmation(data)
    for record in (pilot_job,paired_job,dev_job):
        for key in ("backend","physical_layout","transfer","hold_ticks","backend_dt_seconds"):
            if record[key] != job[key]:
                raise ValueError(f"The {key} differs across the hardware runs.")
    return {"pilot":pre,"paired":paired,"development":dev,"confirmation":confirm,"confirmation_phase":phase,
            "jobs":[pilot_job,paired_job,dev_job,job]}


def write_values(path, values):
    with path.open("w",newline="",encoding="utf-8") as output:
        writer = csv.writer(output,lineterminator="\n")
        writer.writerow(("run","quantity","value","unit","lower_95","upper_95","numerator","denominator"))
        for run in ("pilot","confirmation"):
            observed = values[run]
            n = observed["witness_shots"]
            for key in ("witness_passes","cutoff"):
                writer.writerow((run,key,observed[key]/n,"proportion","","",observed[key],n))
            writer.writerow((run,"bypass_outcome_one",observed["calibration_ones"]/observed["calibration_shots"],"proportion",
                             "","",observed["calibration_ones"],observed["calibration_shots"]))
            writer.writerow((run,"modeled_false_positive_upper",observed["modeled_size_bound"],"proportion","","","",""))
        for run in ("development","confirmation_phase"):
            phase = values[run]
            for key,value in (phase["transverse"] | {"Residual":phase["residual"]}).items():
                lo,hi = phase["intervals"].get(key,("",""))
                writer.writerow((run,key,value,"pass_probability_difference",lo,hi,"",""))
            writer.writerow((run,"absolute_residual_upper",phase["absolute_upper"],"pass_probability_difference","","","",""))
        writer.writerow(("single_phase_intervention","one_sided_exact_randomization_p",values["paired"]["one_sided_p"],"probability","","","",""))


def render_figure(values, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyBboxPatch

    colors = {"ink":"#1a2940","navy":"#24517b","teal":"#087f83","gray":"#686f7c","line":"#ced6df",
              "light":"#eef2f6","violet":"#704b9f","highlight":"#e3f1ed"}
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.labelcolor":colors["ink"],
                         "xtick.color":colors["gray"],"ytick.color":colors["ink"],"text.color":colors["ink"],
                         "pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
    fig, axes = plt.subplots(2,2,figsize=(8.0,5.9),gridspec_kw={"height_ratios":[1,1.03]})
    fig.subplots_adjust(left=.155,right=.976,bottom=.102,top=.922,hspace=.62,wspace=.51)

    def title(ax,tag,label):
        ax.text(-.16,1.10,tag,transform=ax.transAxes,ha="left",va="center",weight="bold",fontsize=11)
        ax.set_title(label,loc="left",fontweight="bold",fontsize=10.2,pad=8)

    ax=axes[0,0]
    title(ax,"a","Fresh-output circuit")
    ax.set(xlim=(0,8.1),ylim=(-.65,3.75))
    ax.axis("off")
    ys=(3,2,1,0)
    for y,name in zip(ys,(r"$R_0$",r"$S_1$",r"$M_2$",r"$O_3$")):
        ax.text(.61,y,name,ha="right",va="center",fontsize=10)
        ax.hlines(y,.85,7.6,color=colors["line"],lw=1.2,zorder=0)

    def gate(x1,x2,y1,y2,text,fill):
        rectangle=FancyBboxPatch((x1,y1),x2-x1,y2-y1,boxstyle="round,pad=.045,rounding_size=.12",
                                 facecolor=fill,edgecolor="none",zorder=2)
        ax.add_patch(rectangle)
        ax.text((x1+x2)/2,(y1+y2)/2,text,color="white",ha="center",va="center",fontsize=8.8,zorder=3)

    gate(1.1,2.23,1.74,3.25,"Bell\nprep",colors["navy"])
    gate(2.52,3.59,.74,2.26,"Write",colors["teal"])
    gate(5.24,6.35,-.25,1.25,"Read",colors["teal"])
    for y in (3,0):
        gate(6.63,7.72,y-.23,y+.23,"Pauli",colors["navy"])
    ax.text(4.48,1.63,"1 µs hold",ha="center",va="center",fontsize=7.7)
    ax.annotate("",(5.11,1.27),(3.76,1.27),arrowprops={"arrowstyle":"|-|","color":colors["gray"],"lw":.85})
    ax.text(5.21,2.19,"Retired",ha="center",va="bottom",color=colors["gray"],fontsize=8.3)

    ax=axes[0,1]
    title(ax,"b","Joint witness decisions")
    for y,run,label in ((1,"pilot","Pilot"),(0,"confirmation","Confirmation")):
        result=values[run]
        cutoff, observed = (100*result[k]/result["witness_shots"] for k in ("cutoff","witness_passes"))
        ax.hlines(y,cutoff,observed,color=colors["navy"],lw=1.8)
        ax.plot(cutoff,y,"o",mec=colors["gray"],mfc="white",mew=1.35,ms=6)
        ax.plot(observed,y,"o",color=colors["navy"],ms=6)
        ax.annotate(f"{result['cutoff']:,}",(cutoff,y),xytext=(0,9),textcoords="offset points",ha="center",fontsize=8.1)
        ax.annotate(f"{result['witness_passes']:,}",(observed,y),xytext=(0,9),textcoords="offset points",ha="center",fontsize=8.1)
    ax.set(ylim=(-.55,1.63),xlim=(66,78),yticks=(0,1),yticklabels=("Confirmation","Pilot"),
           xlabel="Witness pass rate (%)",xticks=(66,69,72,75,78))
    ax.tick_params(axis="y",length=0)
    ax.spines["left"].set_visible(False)
    ax.legend(handles=[Line2D([],[],ls="",marker="o",mfc="white",mec=colors["gray"],label="Cutoff"),
                       Line2D([],[],ls="",marker="o",color=colors["navy"],label="Measured")],
              loc="lower right",frameon=False,ncol=2,fontsize=7.7,handletextpad=.15,columnspacing=.8,borderaxespad=.05)

    ax=axes[1,0]
    title(ax,"c","Transverse phase contrast")
    for key,offs,color,marker,label in (("development",.095,colors["teal"],"o","Development"),
                                       ("confirmation_phase",-.095,colors["violet"],"s","Confirmation")):
        for i,prep in enumerate(PREPARATIONS):
            ax.plot(100*values[key]["transverse"][prep],2-i+offs,marker=marker,color=color,ms=5.6,
                    ls="",label=label if i==0 else "_nolegend_")
    ax.axvline(0,color=colors["line"],lw=1,zorder=0)
    ax.set(xlim=(-68,68),ylim=(-.65,2.6),yticks=(2,1,0),yticklabels=PREPARATIONS,
           xlabel=r"Late $I_M$ minus late $Z_M$ (pp)",xticks=(-60,-30,0,30,60))
    ax.tick_params(axis="y",length=0)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="lower right",frameon=False,fontsize=7.4,handletextpad=.1,borderaxespad=.03)

    ax=axes[1,1]
    title(ax,"d","Residual after early dephasing")
    ax.axvspan(-5,5,color=colors["highlight"],lw=0,zorder=0)
    ax.axvline(0,color=colors["gray"],lw=.8,zorder=1)
    for y,key,color,marker in ((1,"development",colors["teal"],"o"),(0,"confirmation_phase",colors["violet"],"s")):
        row=values[key]
        lo,hi=row["intervals"]["Residual"]
        v=row["residual"]
        ax.errorbar(100*v,y,xerr=[[100*(v-lo)],[100*(hi-v)]],fmt=marker,color=color,ms=5.5,capsize=3,lw=1.25)
    ax.set(xlim=(-6.5,6.5),ylim=(-.52,1.56),yticks=(0,1),yticklabels=("Confirmation","Development"),
           xlabel="Run-average residual (pp)",xticks=(-5,-2.5,0,2.5,5))
    ax.tick_params(axis="y",length=0)
    ax.spines["left"].set_visible(False)
    for extension in ("pdf","png"):
        fig.savefig(out.with_suffix("."+extension),dpi=360,facecolor="white")
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=root/"data")
    parser.add_argument("--output",type=Path,default=root/"build")
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    values = verify(args.data)
    write_values(args.output/"Marrakesh_Hardware_Data.csv",values)
    render_figure(values,args.output/"Marrakesh_Hardware_Figure")
    for label in ("pilot","confirmation"):
        row = values[label]
        print(f"{label}: {row['witness_passes']}/{row['witness_shots']} passes, cutoff {row['cutoff']}.")
    print(f"Confirmation absolute residual upper bound {100*values['confirmation_phase']['absolute_upper']:.3f} percentage points.")


if __name__ == "__main__":
    main()
