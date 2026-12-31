<a href="https://proto.evodesign.org/docs/tools/epitope-prediction/netmhcpan"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# netMHCpan

![netMHCpan](https://proto-bio.github.io/proto-assets/images/tool/netmhcpan/hero.png)

> [!NOTE]
> **License:** netMHCpan is licensed under Custom (DTU Health Tech Academic Software License) and has restrictions around commercial use and may require explicit attribution when utilized. Model weights are not publicly distributed and must be requested from the provider. Please refer to [the license](https://services.healthtech.dtu.dk/services/NetMHCpan-4.2/) for full terms.
>
> netMHCpan cannot be auto-downloaded and the license forbids redistribution, so in order to use these tools you must accept terms to download the software. The agreement is shown on the [Linux download request form](https://services.healthtech.dtu.dk/cgi-bin/sw_request?software=netMHCpan&version=4.2&packageversion=4.2estatic&platform=Linux), also reachable from the **Downloads** tab of the [netMHCpan 4.2 service page](https://services.healthtech.dtu.dk/services/NetMHCpan-4.2/). After agreeing to terms of use, you will be able to submit a request to download the software. An institutional e-mail address is required, and a download link is e-mailed to you once approved.
>
> The license is free for publicly funded academic, educational, and research institutions. Commercial use requires a separate license from <health-software@dtu.dk>. The 4.2 archive bundles its network weights and threshold tables, so the one download is all you need. See [SETUP.md](SETUP.md) for setup steps. Please cite Nilsson et al. (2025).

## Overview

[netMHCpan 4.2](https://services.healthtech.dtu.dk/services/NetMHCpan-4.2/), from DTU Health Tech, predicts which peptides an [MHC class I](https://en.wikipedia.org/wiki/MHC_class_I) molecule presents. Artificial neural networks trained on more than 1,000,000 binding-affinity and mass-spectrometry eluted-ligand peptides score peptides against any MHC molecule of known sequence, including alleles with no measurements of their own. This toolkit wraps a local netMHCpan install, scores the 8-14mers that class I presents, returns the per-allele %rank that makes predictions comparable across alleles, and adds smooth summary metrics suited to use as an optimization target.

## Background

[MHC class I](https://en.wikipedia.org/wiki/MHC_class_I) molecules bind short peptides produced by cytosolic protein degradation and display them at the cell surface, where CD8+ T cells inspect them. Which peptides are displayed is decided largely by the MHC binding groove, whose anchor-residue preferences differ from allele to allele, and the human [HLA](https://en.wikipedia.org/wiki/Human_leukocyte_antigen) loci are among the most polymorphic in the genome. The question "is this peptide presented?" therefore has thousands of allele-specific answers, and for most alleles there is little or no direct experimental data. The "pan" in netMHCpan is the response to that: rather than fitting one model per allele, the network takes a pseudo-sequence encoding of the MHC molecule itself - the polymorphic groove positions that contact the peptide - alongside the peptide, so a single model generalizes to alleles it was never trained on ([Nielsen et al., 2007](https://doi.org/10.1371/journal.pone.0000796)).

NetMHCpan-4.2 ([Nilsson et al., 2025](https://doi.org/10.3389/fimmu.2025.1616113)) is trained with an updated NNAlign_MA framework on more than 1,000,000 peptides drawn from two kinds of measurement: quantitative binding affinity (BA) and mass-spectrometry eluted ligands (EL). The BA data covers 171 MHC molecules spanning human HLA-A, -B, -C and -E, mouse H-2, cattle BoLA, the primate Patr, Mamu and Gogo loci, swine SLA and equine Eqca; the EL data covers 201, spanning human HLA-A, -B, -C and -G, mouse H-2, cattle BoLA, the primate Mamu locus and dog DLA. Eluted-ligand data mostly comes from multi-allelic cell lines, where the allele responsible for each observed peptide is unknown; NNAlign_MA resolves that by deconvolving the binding motifs concurrently with training, and adds features for amino-acid deletions. The two measurement types become two prediction heads: an EL score, read as the likelihood that a peptide is a naturally presented ligand, and a BA score with a predicted affinity in nM. EL is the default, and the EL likelihood is what the authors use for their epitope benchmark.

Three changes in 4.2 matter when reading its output. The first is not configurable and is simply how 4.2 scores. The network takes input features encoding the structural constraints of the peptide-binding cleft, which the authors report improves both predictive power and the identification of the peptide residues that contact the MHC. The second is that the method is fine-tuned by transfer learning on experimentally validated epitopes - roughly 43,000 pathogen-derived epitopes from [IEDB](https://www.iedb.org/) and 5,200 neoepitopes from [CEDAR](https://cedar.iedb.org/) - which `include_pathogen` and `include_neoepitope` surface as extra score and %rank columns. The authors are explicit that this fine-tuning yields only a minor accuracy boost, and that transferability between cancer- and pathogen-derived epitopes is limited, so the two heads are best read as task-specific second opinions rather than replacements for the EL score. The third is that 4.2 can encode each peptide's flanking residues (`use_context` on the protein scan), which affects the ligand likelihood through the processing signal that the flanks carry.

Each raw score is accompanied by a %rank, the percentile of that score against a large background set of random natural peptides scored on the same allele. This matters in practice, because raw scores sit on different per-allele background distributions and are not comparable across alleles, whereas a %rank is. The conventional thresholds are 0.5% for a strong binder and 2% for a weak one, and they are what this toolkit's `strong_rank` and `weak_rank` default to. Finally, a presented peptide is not necessarily an [immunogenic](https://en.wikipedia.org/wiki/Immunogenicity) one. Proteasomal processing, TAP transport, TCR repertoire and self-tolerance all sit between presentation and a T-cell response, so these predictions bound the space of candidate [epitopes](https://en.wikipedia.org/wiki/Epitope) rather than identifying immunogenic ones.

### Learning Resources

- [NetMHCpan-4.2 service page](https://services.healthtech.dtu.dk/services/NetMHCpan-4.2/) (DTU Health Tech) - the canonical home: usage instructions, the output-column description, the supported-allele list, the changelog, and the gated academic download.
- [IEDB](https://www.iedb.org/) (NIAID / La Jolla Institute for Immunology) - a major public source of the curated binding measurements these methods are trained on, and the place to check whether a candidate peptide already has experimental support. Its companion [CEDAR](https://cedar.iedb.org/) covers cancer epitopes and is the source of the neoepitopes 4.2 is fine-tuned on.

## Tools

<a href="https://proto.evodesign.org/docs/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

### netMHCpan Peptides (`netmhcpan-peptides`)

Scores explicit 8-14mer peptides against a panel of MHC class I alleles, returning one prediction per peptide per allele with the EL score, the EL %rank, a binder class, and - with `include_binding_affinity`, `include_pathogen` or `include_neoepitope` - the binding-affinity, pathogen-epitope and neoepitope scores and %ranks.

#### Applications

Use this when the peptides already exist: a list of candidate vaccine epitopes to rank, mutation-derived [neoantigens](https://en.wikipedia.org/wiki/Neoantigen) enumerated upstream from variant calls, peptides identified by immunopeptidomics, or a set of designed sequences you want checked against a population-representative allele panel. The whole panel is scored in a single netMHCpan invocation, so adding alleles costs rows rather than runs.

### netMHCpan Protein Scan (`netmhcpan-protein`)

Enumerates every k-mer window of each protein sequence, scores all of them against the configured allele panel, and returns the per-window predictions together with summary metrics and epitope density for the sequence.

#### Applications

Use this to screen whole sequences rather than peptide lists: scanning a designed protein, antibody or other biologic for class I epitopes before deimmunization, surveying a pathogen antigen for vaccine epitope candidates, or scoring a round of designs so that predicted immunogenicity can be traded off against the rest of an objective. Windowing happens inside the tool, and `position` is reported 1-indexed against the sequence you supplied.

## Hardware Compatibility

<table>
<tr><th align="left">Platform</th><th>Compatible</th><th align="left" width="100%">Notes</th></tr>
<tr><td>Linux&nbsp;x86_64</td><td align="center">✓</td><td></td></tr>
<tr><td>Linux&nbsp;aarch64</td><td align="center">–</td><td></td></tr>
<tr><td>macOS&nbsp;arm64</td><td align="center">–</td><td></td></tr>
</table>

– not yet tested on this platform. ✗ incompatible with this platform.
