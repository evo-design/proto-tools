# Proto Tools

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://proto-bio.github.io/proto-assets/covers/animated/proto-logo-dark.gif">
    <img src="https://proto-bio.github.io/proto-assets/covers/animated/proto-logo-light.gif" alt="Proto Tools" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://proto.evodesign.org/docs/mcp/installation">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/evo-design/proto-tools/main/guides/assets/readme/set-up-mcp-dark.svg">
      <img src="https://raw.githubusercontent.com/evo-design/proto-tools/main/guides/assets/readme/set-up-mcp-light.svg" alt="Set up MCP" height="44">
    </picture>
  </a>
  <a href="#step-1-install-the-package">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/evo-design/proto-tools/main/guides/assets/readme/pip-install-dark.svg">
      <img src="https://raw.githubusercontent.com/evo-design/proto-tools/main/guides/assets/readme/pip-install-light.svg" alt="pip install proto-bio" height="44">
    </picture>
  </a>
</p>

[![Checks](https://github.com/evo-design/proto-tools/actions/workflows/checks.yml/badge.svg?branch=main&event=push)](https://github.com/evo-design/proto-tools/actions/workflows/checks.yml)
[![Unit Tests](https://github.com/evo-design/proto-tools/actions/workflows/unit-tests.yml/badge.svg?branch=main&event=push)](https://github.com/evo-design/proto-tools/actions/workflows/unit-tests.yml)
[![PyPI](https://img.shields.io/pypi/v/proto-bio)](https://pypi.org/project/proto-bio/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/evo-design/proto-tools/blob/main/LICENSE)
[![Docs](https://img.shields.io/badge/docs-proto.evodesign.org-blue)](https://proto.evodesign.org/docs/tools/introduction)
[![MCP](https://img.shields.io/badge/MCP-connect-046e7a?logo=modelcontextprotocol&logoColor=white)](https://proto.evodesign.org/docs/mcp/installation)
[![bioRxiv](https://img.shields.io/badge/bioRxiv-2026.06.22.733870-b31b1b.svg)](https://www.biorxiv.org/content/10.64898/2026.06.22.733870)
[![Modal](https://img.shields.io/badge/Modal-ready--to--deploy-brightgreen?logo=modal&logoColor=white)](proto_tools/modal/README.md)
[![Arc Institute blog](https://img.shields.io/badge/Blog-0073E6?logo=data%3Aimage%2Fpng%3Bbase64%2CiVBORw0KGgoAAAANSUhEUgAAADAAAAAwCAQAAAD9CzEMAAADrElEQVR42u2WX4jUVRTHv%2Bf%2BfjM7iqXWmFZGmWEFWiBR%2BxBBsSY9CFKQGT1ElKhsEuRrEVFPGVu2RpsplWGUCWbURpkSYZtDEj4oKmYvGxHUruui7czvz6eHuTPzm3HsaQSD%2BcIMzJl77znf7zn33CN10UUX%2F39YqwFvMS6xZ%2BySMCCnuGqztDMOXObwQFKfftUxHdVxHsYIOiwKxiz%2BoIrvJVyndQ8kdhJRJiZmSYddYBJFxoCUCBiQCNsyDaviYYTNQhIQ4jBcbU12YyixnjJfAxHwJzObqwkjvDgnrLXyWtbiJE7wObcACRHwZDsOXMdjfMprGDN4hRHeoafGg%2FsYosRJfmCQB5rCI5BYDKyUOAxUgIONKDCMhWzkSyYA2CYxDEDKHEliPnuBw6ynn1EANrcKNMQ40zDWAhEJCUt9%2BYoA40HOATBFxEs8BJSBCeZK3MRvwCf%2BtIVMkgArsgkuMMlmCeNqxjyHLQ2RMInZHCChDLzNUeAcE4xSxPEj8DfXSOQJJY4QU%2BHNevwYq4DbJfISW72Dv7iqoSR5iXeBCinjlFjFAuYwV%2BIJIGF3na9xEoD%2BbIJ%2F4oiEI8DorSd6TYZDiPEBMEXKPnIZgUdIgeex6lqM99jPFgqN4xcAT2PkCMlJHPQcSlg90aHE%2B8A%2FwCaJgg%2FnBqZIgNUXVp2rf69VRZ%2FJWWSxRTh9I8mU6i7dLdp0pQKm2FLJ0CL1KG5unbiq81DClBDoKX1hZySu1Uqt0B0KlShUrFDP2CHa3itq%2FXieJCRloq91Y%2Bc%2Fy1XUCyxmj47rOZ1Sv5Zqp9%2F2CEVL%2FvN9cH7lrW3vMoHEML8zxFk%2Bprf%2B5z31RD%2Fr9c%2Fm4C3%2FO5BY5vN1qFZF2eOdxHwmgRGW1KslIMAo%2BY2%2F4LCLOKjunwJi4H6JHq9%2FIHFbddFG4HV%2FdLZi1vgbDfdiBE0OBmsVg5P4jpQKKae4McPgUU6InMRpfq7dwKbGW2Tcc%2FhQIk%2BekO3ewRsEFDAvUh9QIQZG2cCd3EwfA8C6agdM2dW2AecZJaJMhTGu97YdREwSsb3loRoAUsr%2BPTwPwFeS%2BIgEgBKDLPKEHcZytnKaBs6wgWXsyFi%2BZRNF32cDiZeJyGIvs3ChAm1TLGmGisrXithSrtCVOqBhmZAp0XT1aJrO6tV64DM1XYGfoRKcvchuPa5ezdN5HdMe29W54acxlaj5BZGsqXckjXkOp9bHEXGBLclOgDg5pZZWnVlymc%2BEXXTRxeWDfwGkGF0Pfq%2BibAAAAABJRU5ErkJggg%3D%3D)](https://arcinstitute.org/news/proto)

`proto-tools` is an open-source Python package that gives computational biology and biological AI tools a common interface. It includes language models, structure prediction, inverse folding, sequence analysis, gene annotation, conformational dynamics, genomic scoring, and more, all available through a single `pip install` command.

Tool environments are isolated and managed automatically, so you can use tools with conflicting dependencies together. Device management and GPU fan-out support repeated calls and parallel workloads. You can use it as a standalone Python library, as part of the broader [proto-language](https://github.com/evo-design/proto-language) optimization system, or from an AI assistant through our [hosted MCP server](https://proto.evodesign.org/docs/mcp/installation). Tools can run on local compute or on Modal.

Proto-tools is open source under an MIT license. Contributions are welcome!

## Setup

### Step 1: Install the package

Proto-tools requires Python 3.10+:

```bash
pip install proto-bio
```

To use these tools from Claude, ChatGPT, or another AI assistant, connect our MCP server. See the [MCP installation guide](https://proto.evodesign.org/docs/mcp/installation).

> [!NOTE]
> If you are developing or contributing to this project, follow the setup instructions in [CONTRIBUTING.md](CONTRIBUTING.md) instead.

### Step 2: Configure storage (optional)

All persistent data (model weights and tool environments) is cached under the `PROTO_HOME` directory on first use (defaults to `~/.proto/`).

To choose another storage location, set this environment variable.

```bash
# Add to your shell profile:
export PROTO_HOME=/path/to/your/proto_home
```

For shared filesystems, model weights can be reused to avoid downloading duplicate copies. The `PROTO_MODEL_CACHE` environment variable lets you point just the weights at that shared location (sharing tool environments is not recommended): `export PROTO_MODEL_CACHE=/path/to/shared/weights`. `PROTO_TOOL_ENVS` is the matching override for the tool environments themselves. See [notes/storage.md](notes/storage.md) for all details and options.

### Step 3: Gated model access (optional)

A few tools use gated models or software that require accepting a license / terms-of-use first (e.g. AlphaGenome, SpliceAI2, X3DNA). See [notes/gated-models.md](notes/gated-models.md) for the full list and per-model access steps.

### Step 4: Remote compute (optional) <a href="https://modal.com"><img src="guides/assets/modal/modal-logo.png" alt="Modal" height="20" align="absmiddle"></a>

Run tools remotely with [Modal](https://modal.com), a serverless compute platform.
See [proto_tools/modal/README.md](proto_tools/modal/README.md) for account setup,
deployment, and costs, or work through the [Cloud Inference guide](guides/cloud_inference.ipynb).

> [!TIP]
> **You're all set up!** Start with the [quickstart](guides/quickstart.ipynb), then check out the rest of the [guides](guides/) — short notebooks covering tool environments, persistent execution, device management, parallel multi-GPU runs, and remote execution.

## Guides and Documentation

<a href="https://proto.evodesign.org/docs/tools/introduction"><img src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a>

Runnable walkthroughs of the core framework features live in [`guides/`](guides/) and are also available on our [docs page](https://proto.evodesign.org/docs/tools/introduction):

1. [Quickstart](guides/quickstart.ipynb) — installation, the `Input + Config → run → Output` contract, and running a tool
2. [Tool Environments](guides/tool_environments.ipynb) — how isolated environments are built and cached on first call.
3. [Tool Persistence](guides/tool_persistence.ipynb) — keep models warm across calls
4. [Device Management](guides/device_management.ipynb) — GPU allocation, LRU eviction, CPU offload
5. [Parallel Execution](guides/parallel_execution.ipynb) — fan out work across every GPU with `ToolPool`
6. [Cloud Inference](guides/cloud_inference.ipynb) — deploy tools to a Modal workspace you own, then call them with `device="modal"`

Each specific tool also ships a minimal `examples/example.ipynb` under `proto_tools/tools/{category}/{tool}/examples/`.

## Using with an AI assistant

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://proto-bio.github.io/proto-assets/images/mcp/animation-dark.gif">
    <img src="https://proto-bio.github.io/proto-assets/images/mcp/animation-light.gif" alt="An AI assistant exchanging messages with Proto over MCP" width="560">
  </picture>
</p>

<p align="center">
  <a href="https://proto.evodesign.org/docs/mcp/installation">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/evo-design/proto-tools/main/guides/assets/readme/set-up-mcp-dark.svg">
      <img src="https://raw.githubusercontent.com/evo-design/proto-tools/main/guides/assets/readme/set-up-mcp-light.svg" alt="Set up MCP" height="44">
    </picture>
  </a>
</p>

Our hosted MCP server lets Claude, ChatGPT, and other AI assistants find and run these tools for you. To set up, follow our [MCP installation guide here](https://proto.evodesign.org/docs/mcp/installation).

## Available Tools

> [!NOTE]
> **To add a tool, please fork our repo and open a pull request!** We will help you integrate it. See [CONTRIBUTING.md](CONTRIBUTING.md) for layout and conventions.
>
> [Contact us](https://forms.gle/8PiYPDiuf3YfNxxH8) and let us know how we can help!

<!-- tool-catalog:start -->

<h3 align="center">Language models</h3>
<p align="center">
<a href="proto_tools/tools/masked_models/ablang/"><img src="https://proto-bio.github.io/proto-assets/images/tool/ablang/carousel.png" width="200" alt="ablang"></a>
<a href="proto_tools/tools/masked_models/codonfm/"><img src="https://proto-bio.github.io/proto-assets/images/tool/codonfm/carousel.png" width="200" alt="codonfm"></a>
<a href="proto_tools/tools/masked_models/esm2/"><img src="https://proto-bio.github.io/proto-assets/images/tool/esm2/carousel.png" width="200" alt="esm2"></a>
<a href="proto_tools/tools/masked_models/esm3/"><img src="https://proto-bio.github.io/proto-assets/images/tool/esm3/carousel.png" width="200" alt="esm3"></a>
<a href="proto_tools/tools/masked_models/esmc/"><img src="https://proto-bio.github.io/proto-assets/images/tool/esmc/carousel.png" width="200" alt="esmc"></a>
<a href="proto_tools/tools/causal_models/evo1/"><img src="https://proto-bio.github.io/proto-assets/images/tool/evo1/carousel.png" width="200" alt="evo1"></a>
<a href="proto_tools/tools/causal_models/evo2/"><img src="https://proto-bio.github.io/proto-assets/images/tool/evo2/carousel.png" width="200" alt="evo2"></a>
<a href="proto_tools/tools/masked_models/glm2/"><img src="https://proto-bio.github.io/proto-assets/images/tool/glm2/carousel.png" width="200" alt="glm2"></a>
<a href="proto_tools/tools/causal_models/iglm/"><img src="https://proto-bio.github.io/proto-assets/images/tool/iglm/carousel.png" width="200" alt="iglm"></a>
<a href="proto_tools/tools/masked_models/minerva/"><img src="https://proto-bio.github.io/proto-assets/images/tool/minerva/carousel.png" width="200" alt="minerva"></a>
<a href="proto_tools/tools/causal_models/progen2/"><img src="https://proto-bio.github.io/proto-assets/images/tool/progen2/carousel.png" width="200" alt="progen2"></a>
<a href="proto_tools/tools/causal_models/progen3/"><img src="https://proto-bio.github.io/proto-assets/images/tool/progen3/carousel.png" width="200" alt="progen3"></a>
</p>

<h3 align="center">Structure prediction and design</h3>
<p align="center">
<a href="proto_tools/tools/structure_prediction/alphafold2/"><img src="https://proto-bio.github.io/proto-assets/images/tool/alphafold2/carousel.png" width="200" alt="alphafold2"></a>
<a href="proto_tools/tools/structure_prediction/alphafold3/"><img src="https://proto-bio.github.io/proto-assets/images/tool/alphafold3/carousel.png" width="200" alt="alphafold3"></a>
<a href="proto_tools/tools/structure_dynamics/bioemu/"><img src="https://proto-bio.github.io/proto-assets/images/tool/bioemu/carousel.png" width="200" alt="bioemu"></a>
<a href="proto_tools/tools/structure_prediction/boltz2/"><img src="https://proto-bio.github.io/proto-assets/images/tool/boltz2/carousel.png" width="200" alt="boltz2"></a>
<a href="proto_tools/tools/structure_prediction/chai1/"><img src="https://proto-bio.github.io/proto-assets/images/tool/chai1/carousel.png" width="200" alt="chai1"></a>
<a href="proto_tools/tools/structure_prediction/esmfold/"><img src="https://proto-bio.github.io/proto-assets/images/tool/esmfold/carousel.png" width="200" alt="esmfold"></a>
<a href="proto_tools/tools/structure_prediction/esmfold2/"><img src="https://proto-bio.github.io/proto-assets/images/tool/esmfold2/carousel.png" width="200" alt="esmfold2"></a>
<a href="proto_tools/tools/structure_prediction/mol1/"><img src="https://proto-bio.github.io/proto-assets/images/tool/mol1/carousel.png" width="200" alt="mol1"></a>
<a href="proto_tools/tools/structure_prediction/opendde/"><img src="https://proto-bio.github.io/proto-assets/images/tool/opendde/carousel.png" width="200" alt="opendde"></a>
<a href="proto_tools/tools/structure_prediction/opendde_v2/"><img src="https://proto-bio.github.io/proto-assets/images/tool/opendde_v2/carousel.png" width="200" alt="opendde_v2"></a>
<a href="proto_tools/tools/structure_prediction/protenix/"><img src="https://proto-bio.github.io/proto-assets/images/tool/protenix/carousel.png" width="200" alt="protenix"></a>
<a href="proto_tools/tools/structure_prediction/rf3/"><img src="https://proto-bio.github.io/proto-assets/images/tool/rf3/carousel.png" width="200" alt="rf3"></a>
<a href="proto_tools/tools/structure_design/rfd4/"><img src="https://proto-bio.github.io/proto-assets/images/tool/rfd4/carousel.png" width="200" alt="rfd4"></a>
<a href="proto_tools/tools/structure_design/rfdiffusion3/"><img src="https://proto-bio.github.io/proto-assets/images/tool/rfdiffusion3/carousel.png" width="200" alt="rfdiffusion3"></a>
<a href="proto_tools/tools/structure_prediction/viennarna/"><img src="https://proto-bio.github.io/proto-assets/images/tool/viennarna/carousel.png" width="200" alt="viennarna"></a>
<a href="proto_tools/tools/structure_prediction/x3dna/"><img src="https://proto-bio.github.io/proto-assets/images/tool/x3dna/carousel.png" width="200" alt="x3dna"></a>
</p>

<h3 align="center">Structure analysis</h3>
<p align="center">
<a href="proto_tools/tools/structure_scoring/dssp/"><img src="https://proto-bio.github.io/proto-assets/images/tool/dssp/carousel.png" width="200" alt="dssp"></a>
<a href="proto_tools/tools/structure_alignment/foldmason/"><img src="https://proto-bio.github.io/proto-assets/images/tool/foldmason/carousel.png" width="200" alt="foldmason"></a>
<a href="proto_tools/tools/structure_alignment/foldseek/"><img src="https://proto-bio.github.io/proto-assets/images/tool/foldseek/carousel.png" width="200" alt="foldseek"></a>
<a href="proto_tools/tools/structure_scoring/ipsae/"><img src="https://proto-bio.github.io/proto-assets/images/tool/ipsae/carousel.png" width="200" alt="ipsae"></a>
<a href="proto_tools/tools/structure_scoring/metal3d/"><img src="https://proto-bio.github.io/proto-assets/images/tool/metal3d/carousel.png" width="200" alt="metal3d"></a>
<a href="proto_tools/tools/structure_scoring/pdockq2/"><img src="https://proto-bio.github.io/proto-assets/images/tool/pdockq2/carousel.png" width="200" alt="pdockq2"></a>
<a href="proto_tools/tools/structure_alignment/pymol_rmsd/"><img src="https://proto-bio.github.io/proto-assets/images/tool/pymol_rmsd/carousel.png" width="200" alt="pymol_rmsd"></a>
<a href="proto_tools/tools/structure_scoring/pyrosetta/"><img src="https://proto-bio.github.io/proto-assets/images/tool/pyrosetta/carousel.png" width="200" alt="pyrosetta"></a>
<a href="proto_tools/tools/structure_scoring/structure_metrics/"><img src="https://proto-bio.github.io/proto-assets/images/tool/structure_metrics/carousel.png" width="200" alt="structure_metrics"></a>
<a href="proto_tools/tools/structure_alignment/tmalign/"><img src="https://proto-bio.github.io/proto-assets/images/tool/tmalign/carousel.png" width="200" alt="tmalign"></a>
<a href="proto_tools/tools/structure_alignment/usalign/"><img src="https://proto-bio.github.io/proto-assets/images/tool/usalign/carousel.png" width="200" alt="usalign"></a>
<a href="proto_tools/tools/molecular_docking/vina/"><img src="https://proto-bio.github.io/proto-assets/images/tool/vina/carousel.png" width="200" alt="vina"></a>
</p>

<h3 align="center">Sequence design</h3>
<p align="center">
<a href="proto_tools/tools/binder_design/bindcraft/"><img src="https://proto-bio.github.io/proto-assets/images/tool/bindcraft/carousel.png" width="200" alt="bindcraft"></a>
<a href="proto_tools/tools/inverse_folding/caliby/"><img src="https://proto-bio.github.io/proto-assets/images/tool/caliby/carousel.png" width="200" alt="caliby"></a>
<a href="proto_tools/tools/inverse_folding/esm_if1/"><img src="https://proto-bio.github.io/proto-assets/images/tool/esm_if1/carousel.png" width="200" alt="esm_if1"></a>
<a href="proto_tools/tools/inverse_folding/fampnn/"><img src="https://proto-bio.github.io/proto-assets/images/tool/fampnn/carousel.png" width="200" alt="fampnn"></a>
<a href="proto_tools/tools/binder_design/freebindcraft/"><img src="https://proto-bio.github.io/proto-assets/images/tool/freebindcraft/carousel.png" width="200" alt="freebindcraft"></a>
<a href="proto_tools/tools/binder_design/germinal/"><img src="https://proto-bio.github.io/proto-assets/images/tool/germinal/carousel.png" width="200" alt="germinal"></a>
<a href="proto_tools/tools/inverse_folding/ligandmpnn/"><img src="https://proto-bio.github.io/proto-assets/images/tool/ligandmpnn/carousel.png" width="200" alt="ligandmpnn"></a>
<a href="proto_tools/tools/inverse_folding/proteinmpnn/"><img src="https://proto-bio.github.io/proto-assets/images/tool/proteinmpnn/carousel.png" width="200" alt="proteinmpnn"></a>
<a href="proto_tools/tools/mutagenesis/random_nucleotide/"><img src="https://proto-bio.github.io/proto-assets/images/tool/random_nucleotide/carousel.png" width="200" alt="random_nucleotide"></a>
<a href="proto_tools/tools/mutagenesis/random_protein/"><img src="https://proto-bio.github.io/proto-assets/images/tool/random_protein/carousel.png" width="200" alt="random_protein"></a>
</p>

<h3 align="center">Sequence scoring</h3>
<p align="center">
<a href="proto_tools/tools/sequence_scoring/alphagenome/"><img src="https://proto-bio.github.io/proto-assets/images/tool/alphagenome/carousel.png" width="200" alt="alphagenome"></a>
<a href="proto_tools/tools/sequence_scoring/borzoi/"><img src="https://proto-bio.github.io/proto-assets/images/tool/borzoi/carousel.png" width="200" alt="borzoi"></a>
<a href="proto_tools/tools/sequence_scoring/cherimoya/"><img src="https://proto-bio.github.io/proto-assets/images/tool/cherimoya/carousel.png" width="200" alt="cherimoya"></a>
<a href="proto_tools/tools/sequence_scoring/deeppbs_specificity/"><img src="https://proto-bio.github.io/proto-assets/images/tool/deeppbs_specificity/carousel.png" width="200" alt="deeppbs_specificity"></a>
<a href="proto_tools/tools/sequence_scoring/enformer/"><img src="https://proto-bio.github.io/proto-assets/images/tool/enformer/carousel.png" width="200" alt="enformer"></a>
<a href="proto_tools/tools/sequence_scoring/genomic_intelligence/"><img src="https://proto-bio.github.io/proto-assets/images/tool/genomic_intelligence/carousel.png" width="200" alt="genomic_intelligence"></a>
<a href="proto_tools/tools/sequence_scoring/malinois/"><img src="https://proto-bio.github.io/proto-assets/images/tool/malinois/carousel.png" width="200" alt="malinois"></a>
<a href="proto_tools/tools/sequence_scoring/na_mpnn_specificity/"><img src="https://proto-bio.github.io/proto-assets/images/tool/na_mpnn_specificity/carousel.png" width="200" alt="na_mpnn_specificity"></a>
<a href="proto_tools/tools/epitope_prediction/netmhcpan/"><img src="https://proto-bio.github.io/proto-assets/images/tool/netmhcpan/carousel.png" width="200" alt="netmhcpan"></a>
<a href="proto_tools/tools/rna_splicing/pangolin/"><img src="https://proto-bio.github.io/proto-assets/images/tool/pangolin/carousel.png" width="200" alt="pangolin"></a>
<a href="proto_tools/tools/sequence_scoring/parade/"><img src="https://proto-bio.github.io/proto-assets/images/tool/parade/carousel.png" width="200" alt="parade"></a>
<a href="proto_tools/tools/sequence_scoring/primer3/"><img src="https://proto-bio.github.io/proto-assets/images/tool/primer3/carousel.png" width="200" alt="primer3"></a>
<a href="proto_tools/tools/sequence_scoring/puffin/"><img src="https://proto-bio.github.io/proto-assets/images/tool/puffin/carousel.png" width="200" alt="puffin"></a>
<a href="proto_tools/tools/sequence_scoring/rs3/"><img src="https://proto-bio.github.io/proto-assets/images/tool/rs3/carousel.png" width="200" alt="rs3"></a>
<a href="proto_tools/tools/sequence_scoring/segmasker/"><img src="https://proto-bio.github.io/proto-assets/images/tool/segmasker/carousel.png" width="200" alt="segmasker"></a>
<a href="proto_tools/tools/rna_splicing/splice_transformer/"><img src="https://proto-bio.github.io/proto-assets/images/tool/splice_transformer/carousel.png" width="200" alt="splice_transformer"></a>
<a href="proto_tools/tools/rna_splicing/spliceai/"><img src="https://proto-bio.github.io/proto-assets/images/tool/spliceai/carousel.png" width="200" alt="spliceai"></a>
<a href="proto_tools/tools/rna_splicing/spliceai2/"><img src="https://proto-bio.github.io/proto-assets/images/tool/spliceai2/carousel.png" width="200" alt="spliceai2"></a>
</p>

<h3 align="center">Annotation and alignment</h3>
<p align="center">
<a href="proto_tools/tools/sequence_alignment/blast/"><img src="https://proto-bio.github.io/proto-assets/images/tool/blast/carousel.png" width="200" alt="blast"></a>
<a href="proto_tools/tools/gene_annotation/crispr_guides/"><img src="https://proto-bio.github.io/proto-assets/images/tool/crispr_guides/carousel.png" width="200" alt="crispr_guides"></a>
<a href="proto_tools/tools/gene_annotation/crispr_tracr_rna/"><img src="https://proto-bio.github.io/proto-assets/images/tool/crispr_tracr_rna/carousel.png" width="200" alt="crispr_tracr_rna"></a>
<a href="proto_tools/tools/sequence_alignment/crispritz/"><img src="https://proto-bio.github.io/proto-assets/images/tool/crispritz/carousel.png" width="200" alt="crispritz"></a>
<a href="proto_tools/tools/sequence_alignment/mafft/"><img src="https://proto-bio.github.io/proto-assets/images/tool/mafft/carousel.png" width="200" alt="mafft"></a>
<a href="proto_tools/tools/gene_annotation/meme/"><img src="https://proto-bio.github.io/proto-assets/images/tool/meme/carousel.png" width="200" alt="meme"></a>
<a href="proto_tools/tools/gene_annotation/minced/"><img src="https://proto-bio.github.io/proto-assets/images/tool/minced/carousel.png" width="200" alt="minced"></a>
<a href="proto_tools/tools/gene_annotation/miranda/"><img src="https://proto-bio.github.io/proto-assets/images/tool/miranda/carousel.png" width="200" alt="miranda"></a>
<a href="proto_tools/tools/sequence_alignment/mmseqs2/"><img src="https://proto-bio.github.io/proto-assets/images/tool/mmseqs2/carousel.png" width="200" alt="mmseqs2"></a>
<a href="proto_tools/tools/orf_prediction/orfipy/"><img src="https://proto-bio.github.io/proto-assets/images/tool/orfipy/carousel.png" width="200" alt="orfipy"></a>
<a href="proto_tools/tools/orf_prediction/prodigal/"><img src="https://proto-bio.github.io/proto-assets/images/tool/prodigal/carousel.png" width="200" alt="prodigal"></a>
<a href="proto_tools/tools/gene_annotation/promoter_calculator/"><img src="https://proto-bio.github.io/proto-assets/images/tool/promoter_calculator/carousel.png" width="200" alt="promoter_calculator"></a>
<a href="proto_tools/tools/gene_annotation/pyhmmer/"><img src="https://proto-bio.github.io/proto-assets/images/tool/pyhmmer/carousel.png" width="200" alt="pyhmmer"></a>
</p>

<h3 align="center">Databases</h3>
<p align="center">
<a href="proto_tools/tools/database_retrieval/alphafold_db/"><img src="https://proto-bio.github.io/proto-assets/images/tool/alphafold_db/carousel.png" width="200" alt="alphafold_db"></a>
<a href="proto_tools/tools/database_retrieval/alphamissense_db/"><img src="https://proto-bio.github.io/proto-assets/images/tool/alphamissense_db/carousel.png" width="200" alt="alphamissense_db"></a>
<a href="proto_tools/tools/database_retrieval/arxiv/"><img src="https://proto-bio.github.io/proto-assets/images/tool/arxiv/carousel.png" width="200" alt="arxiv"></a>
<a href="proto_tools/tools/database_retrieval/biorxiv/"><img src="https://proto-bio.github.io/proto-assets/images/tool/biorxiv/carousel.png" width="200" alt="biorxiv"></a>
<a href="proto_tools/tools/database_retrieval/ccd_lookup/"><img src="https://proto-bio.github.io/proto-assets/images/tool/ccd_lookup/carousel.png" width="200" alt="ccd_lookup"></a>
<a href="proto_tools/tools/database_retrieval/encode/"><img src="https://proto-bio.github.io/proto-assets/images/tool/encode/carousel.png" width="200" alt="encode"></a>
<a href="proto_tools/tools/database_retrieval/ensembl/"><img src="https://proto-bio.github.io/proto-assets/images/tool/ensembl/carousel.png" width="200" alt="ensembl"></a>
<a href="proto_tools/tools/database_retrieval/europepmc/"><img src="https://proto-bio.github.io/proto-assets/images/tool/europepmc/carousel.png" width="200" alt="europepmc"></a>
<a href="proto_tools/tools/database_retrieval/interproscan/"><img src="https://proto-bio.github.io/proto-assets/images/tool/interproscan/carousel.png" width="200" alt="interproscan"></a>
<a href="proto_tools/tools/database_retrieval/ncbi/"><img src="https://proto-bio.github.io/proto-assets/images/tool/ncbi/carousel.png" width="200" alt="ncbi"></a>
<a href="proto_tools/tools/database_retrieval/paperclip/"><img src="https://proto-bio.github.io/proto-assets/images/tool/paperclip/carousel.png" width="200" alt="paperclip"></a>
<a href="proto_tools/tools/database_retrieval/pdb/"><img src="https://proto-bio.github.io/proto-assets/images/tool/pdb/carousel.png" width="200" alt="pdb"></a>
<a href="proto_tools/tools/database_retrieval/pubchem/"><img src="https://proto-bio.github.io/proto-assets/images/tool/pubchem/carousel.png" width="200" alt="pubchem"></a>
<a href="proto_tools/tools/database_retrieval/rfam/"><img src="https://proto-bio.github.io/proto-assets/images/tool/rfam/carousel.png" width="200" alt="rfam"></a>
<a href="proto_tools/tools/database_retrieval/sequence_fetch/"><img src="https://proto-bio.github.io/proto-assets/images/tool/sequence_fetch/carousel.png" width="200" alt="sequence_fetch"></a>
<a href="proto_tools/tools/database_retrieval/synbiohub/"><img src="https://proto-bio.github.io/proto-assets/images/tool/synbiohub/carousel.png" width="200" alt="synbiohub"></a>
<a href="proto_tools/tools/database_retrieval/uniprot/"><img src="https://proto-bio.github.io/proto-assets/images/tool/uniprot/carousel.png" width="200" alt="uniprot"></a>
</p>

<!-- tool-catalog:end -->

## Development and Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for full developer setup, storage
configuration, PR format, code style, and testing conventions.

### Use of AI assistance

Since the beginning of 2026, most of the code in this repository has been written with the assistance of AI tools. The architecture of the code and the overall design of the system are the result of careful human decisions. All non-trivial code has been reviewed by a human developer, and we manually review all external PRs.

## Citation

If you use Proto in your research, please cite our preprint:

> Merchant AT, Guo D, Viggiano B, Brennan-Almaraz LE, Hur E, Mai T, Yin P, King SH, Ashley E, Hie BL. **A high-level programming language for generative biology with Proto.** *bioRxiv* (2026). doi: [10.64898/2026.06.22.733870](https://doi.org/10.64898/2026.06.22.733870)

```bibtex
@article{Merchant2026.06.22.733870,
  author = {Merchant, Aditi T and Guo, Daniel and Viggiano, Ben and
            Brennan-Almaraz, Lucas Emmanuel and Hur, Evelyn and Mai, Tina and
            Yin, Peter and King, Samuel H and Ashley, Euan and Hie, Brian L},
  title = {A high-level programming language for generative biology with Proto},
  elocation-id = {2026.06.22.733870},
  year = {2026},
  doi = {10.64898/2026.06.22.733870},
  publisher = {Cold Spring Harbor Laboratory},
  URL = {https://www.biorxiv.org/content/10.64898/2026.06.22.733870},
  journal = {bioRxiv}
}
```

Please also cite the underlying tools you use in your work, in addition to our preprint. Every tool's citation is available on its [documentation page](https://proto.evodesign.org/docs/tools/introduction).

## Acknowledgements

Thank you to <a href="https://modal.com"><img src="https://github.com/modal-labs.png?size=40" alt="" height="16" align="absmiddle"> Modal</a>
for sponsoring the compute used to develop and test the remote execution layer, and for making it
straightforward to host this catalogue.

Thank you to <a href="https://github.com/sokrypton"><img src="https://github.com/sokrypton.png?size=40" alt="" height="16" align="absmiddle"> Sergey Ovchinnikov</a>
and the <a href="https://github.com/sokrypton/colabfold-cuda">colabfold-cuda</a> and
<a href="https://github.com/sokrypton/colabfold-metal">colabfold-metal</a> projects for the fast
native CUDA and Apple Silicon (Metal) backends that power structure prediction across AlphaFold2,
AlphaFold3, Boltz-2, Chai-1, ESMFold2, Mol-1, OpenDDE, Protenix, and RoseTTAFold3.

Thank you to <a href="https://www.stanford.edu"><img src="https://www.stanford.edu/icon1.png" alt="" height="16" align="absmiddle"> Stanford University</a>
and the <a href="https://arcinstitute.org"><img src="https://github.com/arcinstitute.png?size=40" alt="" height="16" align="absmiddle"> Arc Institute</a>
for supporting this work's development.

Thank you to everyone who has contributed to `proto-tools`. Contributions of every size are
welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) to get started.

<!-- contributors:start -->
<p align="center">
<a href="https://github.com/bviggiano"><img src="https://github.com/bviggiano.png?size=96" width="48" height="48" alt="bviggiano" title="bviggiano"></a>
<a href="https://github.com/dguo8412"><img src="https://github.com/dguo8412.png?size=96" width="48" height="48" alt="dguo8412" title="dguo8412"></a>
<a href="https://github.com/adititm"><img src="https://github.com/adititm.png?size=96" width="48" height="48" alt="adititm" title="adititm"></a>
<a href="https://github.com/leba01"><img src="https://github.com/leba01.png?size=96" width="48" height="48" alt="leba01" title="leba01"></a>
<a href="https://github.com/peteryin21"><img src="https://github.com/peteryin21.png?size=96" width="48" height="48" alt="peteryin21" title="peteryin21"></a>
<a href="https://github.com/brianhie"><img src="https://github.com/brianhie.png?size=96" width="48" height="48" alt="brianhie" title="brianhie"></a>
<a href="https://github.com/twidatalla"><img src="https://github.com/twidatalla.png?size=96" width="48" height="48" alt="twidatalla" title="twidatalla"></a>
<a href="https://github.com/boldakov"><img src="https://github.com/boldakov.png?size=96" width="48" height="48" alt="boldakov" title="boldakov"></a>
<a href="https://github.com/roknabadi"><img src="https://github.com/roknabadi.png?size=96" width="48" height="48" alt="roknabadi" title="roknabadi"></a>
<a href="https://github.com/chronicgiardia"><img src="https://github.com/chronicgiardia.png?size=96" width="48" height="48" alt="chronicgiardia" title="chronicgiardia"></a>
<a href="https://github.com/jmschrei"><img src="https://github.com/jmschrei.png?size=96" width="48" height="48" alt="jmschrei" title="jmschrei"></a>
<a href="https://github.com/jaeHbk"><img src="https://github.com/jaeHbk.png?size=96" width="48" height="48" alt="jaeHbk" title="jaeHbk"></a>
<a href="https://github.com/jsilbergDS"><img src="https://github.com/jsilbergDS.png?size=96" width="48" height="48" alt="jsilbergDS" title="jsilbergDS"></a>
<a href="https://github.com/nndahiro"><img src="https://github.com/nndahiro.png?size=96" width="48" height="48" alt="nndahiro" title="nndahiro"></a>
<a href="https://github.com/sophial05"><img src="https://github.com/sophial05.png?size=96" width="48" height="48" alt="sophial05" title="sophial05"></a>
<a href="https://github.com/Xiaowei0402"><img src="https://github.com/Xiaowei0402.png?size=96" width="48" height="48" alt="Xiaowei0402" title="Xiaowei0402"></a>
</p>
<!-- contributors:end -->
