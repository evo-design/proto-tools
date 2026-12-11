# Proto Tools

![Proto Tools](https://proto-bio.github.io/proto-assets/covers/open-wings-code/carousel.png)

<p align="center">
  <a href="https://proto.evodesign.org/docs/mcp/installation">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/evo-design/proto-tools/main/guides/assets/readme/set-up-mcp-dark.svg">
      <img src="https://raw.githubusercontent.com/evo-design/proto-tools/main/guides/assets/readme/set-up-mcp-light.svg" alt="Set up MCP" height="44">
    </picture>
  </a>
</p>

[![Checks](https://github.com/evo-design/proto-tools/actions/workflows/checks.yml/badge.svg?branch=main&event=push)](https://github.com/evo-design/proto-tools/actions/workflows/checks.yml)
[![Unit Tests](https://github.com/evo-design/proto-tools/actions/workflows/unit-tests.yml/badge.svg?branch=main&event=push)](https://github.com/evo-design/proto-tools/actions/workflows/unit-tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/evo-design/proto-tools/blob/main/LICENSE)
[![Docs](https://img.shields.io/badge/docs-proto.evodesign.org-blue)](https://proto.evodesign.org/docs/tools/introduction)
[![MCP](https://img.shields.io/badge/MCP-connect-046e7a?logo=modelcontextprotocol&logoColor=white)](https://proto.evodesign.org/docs/mcp/installation)
[![bioRxiv](https://img.shields.io/badge/bioRxiv-2026.06.22.733870-b31b1b.svg)](https://www.biorxiv.org/content/10.64898/2026.06.22.733870)
[![Modal](https://img.shields.io/badge/Modal-ready--to--deploy-brightgreen?logo=modal&logoColor=white)](proto_tools/modal/README.md)
[![Arc Institute blog](https://img.shields.io/badge/Blog-0073E6?logo=data%3Aimage%2Fpng%3Bbase64%2CiVBORw0KGgoAAAANSUhEUgAAADAAAAAwCAQAAAD9CzEMAAADrElEQVR42u2WX4jUVRTHv%2Bf%2BfjM7iqXWmFZGmWEFWiBR%2BxBBsSY9CFKQGT1ElKhsEuRrEVFPGVu2RpsplWGUCWbURpkSYZtDEj4oKmYvGxHUruui7czvz6eHuTPzm3HsaQSD%2BcIMzJl77znf7zn33CN10UUX%2F39YqwFvMS6xZ%2BySMCCnuGqztDMOXObwQFKfftUxHdVxHsYIOiwKxiz%2BoIrvJVyndQ8kdhJRJiZmSYddYBJFxoCUCBiQCNsyDaviYYTNQhIQ4jBcbU12YyixnjJfAxHwJzObqwkjvDgnrLXyWtbiJE7wObcACRHwZDsOXMdjfMprGDN4hRHeoafGg%2FsYosRJfmCQB5rCI5BYDKyUOAxUgIONKDCMhWzkSyYA2CYxDEDKHEliPnuBw6ynn1EANrcKNMQ40zDWAhEJCUt9%2BYoA40HOATBFxEs8BJSBCeZK3MRvwCf%2BtIVMkgArsgkuMMlmCeNqxjyHLQ2RMInZHCChDLzNUeAcE4xSxPEj8DfXSOQJJY4QU%2BHNevwYq4DbJfISW72Dv7iqoSR5iXeBCinjlFjFAuYwV%2BIJIGF3na9xEoD%2BbIJ%2F4oiEI8DorSd6TYZDiPEBMEXKPnIZgUdIgeex6lqM99jPFgqN4xcAT2PkCMlJHPQcSlg90aHE%2B8A%2FwCaJgg%2FnBqZIgNUXVp2rf69VRZ%2FJWWSxRTh9I8mU6i7dLdp0pQKm2FLJ0CL1KG5unbiq81DClBDoKX1hZySu1Uqt0B0KlShUrFDP2CHa3itq%2FXieJCRloq91Y%2Bc%2Fy1XUCyxmj47rOZ1Sv5Zqp9%2F2CEVL%2FvN9cH7lrW3vMoHEML8zxFk%2Bprf%2B5z31RD%2Fr9c%2Fm4C3%2FO5BY5vN1qFZF2eOdxHwmgRGW1KslIMAo%2BY2%2F4LCLOKjunwJi4H6JHq9%2FIHFbddFG4HV%2FdLZi1vgbDfdiBE0OBmsVg5P4jpQKKae4McPgUU6InMRpfq7dwKbGW2Tcc%2FhQIk%2BekO3ewRsEFDAvUh9QIQZG2cCd3EwfA8C6agdM2dW2AecZJaJMhTGu97YdREwSsb3loRoAUsr%2BPTwPwFeS%2BIgEgBKDLPKEHcZytnKaBs6wgWXsyFi%2BZRNF32cDiZeJyGIvs3ChAm1TLGmGisrXithSrtCVOqBhmZAp0XT1aJrO6tV64DM1XYGfoRKcvchuPa5ezdN5HdMe29W54acxlaj5BZGsqXckjXkOp9bHEXGBLclOgDg5pZZWnVlymc%2BEXXTRxeWDfwGkGF0Pfq%2BibAAAAABJRU5ErkJggg%3D%3D)](https://arcinstitute.org/news/proto)

> [!NOTE]
> **To add a tool, please fork our repo and open a pull request!** We will help you integrate it. See [CONTRIBUTING.md](CONTRIBUTING.md) for layout and conventions.
>
> [Contact us](https://forms.gle/8PiYPDiuf3YfNxxH8) and let us know how we can help!

`proto-tools` is an open-source Python package that gives computational biology and biological AI tools a common interface. It includes language models, structure prediction, inverse folding, sequence analysis, gene annotation, conformational dynamics, genomic scoring, and more, all available through a single `pip install` command.

Tool environments are isolated and managed automatically, so you can use tools with conflicting dependencies together. Device management and GPU fan-out support repeated calls and parallel workloads. You can use it as a standalone Python library, as part of the broader [proto-language](https://github.com/evo-design/proto-language) optimization system, or from an AI assistant through our [hosted MCP server](https://proto.evodesign.org/docs/mcp/installation). Tools can run on local compute or on Modal.

Proto-tools is open source under an MIT license. Contributions are welcome!

## Setup

### Step 1: Install the package

Proto-tools requires Python 3.10+:

```bash
pip install git+https://github.com/evo-design/proto-tools.git
```

Proto-tools requires Pydantic 2.12 or newer. Registered calls revalidate input
and configuration models while excluding computed fields, so environments pinned
to an older Pydantic release must upgrade before installing this version.

To use these tools from Claude, ChatGPT, or another AI assistant, connect our MCP server. See the [MCP installation guide](https://proto.evodesign.org/docs/mcp/installation).

> [!NOTE]
> A direct PyPI install (`pip install proto-tools`) will be available soon.

> [!NOTE]
> If you are developing or contributing to this project, follow the setup instructions in [CONTRIBUTING.md](CONTRIBUTING.md) instead.

### Step 2: Configure storage (optional)

All persistent data (model weights and tool environments) is cached under the `PROTO_HOME` directory on first use (defaults to `~/.proto/`).

To choose another storage location, set this environment variable.

```bash
# Add to your shell profile:
export PROTO_HOME=/path/to/your/proto_home
```

For shared filesystems, model weights can be reused to avoid downloading duplicate copies. The `PROTO_MODEL_CACHE` environment variable lets you point just the weights at that shared location (sharing tool environments is not recommended): `export PROTO_MODEL_CACHE=/path/to/shared/weights`. See [notes/storage.md](notes/storage.md) for all details and options.

### Step 3: Gated model access (optional)

A few tools use gated models or software that require accepting a license / terms-of-use first (e.g. AlphaGenome, SpliceAI2, X3DNA). See [notes/gated-models.md](notes/gated-models.md) for the full list and per-model access steps.

### Step 4: Remote compute (optional) <a href="https://modal.com"><img src="guides/assets/modal/modal-logo.png" alt="Modal" height="20" align="absmiddle"></a>

Run tools remotely with [Modal](https://modal.com), a serverless compute platform.
See [proto_tools/modal/README.md](proto_tools/modal/README.md) for account setup,
deployment, and costs, or work through the [Cloud Inference guide](guides/cloud_inference.ipynb).

> [!TIP]
> **You're all set up!** Start with the [quickstart](guides/quickstart.ipynb), then check out the rest of the [guides](guides/) — short notebooks covering tool environments, persistent execution, device management, parallel multi-GPU runs, and remote execution.

## Available Tools

<pre>
<a href="proto_tools/tools/binder_design/">binder_design/</a>                  # De novo antibody / binder design pipelines
├── <a href="proto_tools/tools/binder_design/bindcraft/">bindcraft/</a>
├── <a href="proto_tools/tools/binder_design/freebindcraft/">freebindcraft/</a>
└── <a href="proto_tools/tools/binder_design/germinal/">germinal/</a>
<a href="proto_tools/tools/causal_models/">causal_models/</a>                 # Autoregressive sequence models
├── <a href="proto_tools/tools/causal_models/evo1/">evo1/</a>
├── <a href="proto_tools/tools/causal_models/evo2/">evo2/</a>
├── <a href="proto_tools/tools/causal_models/iglm/">iglm/</a>
├── <a href="proto_tools/tools/causal_models/progen2/">progen2/</a>
└── <a href="proto_tools/tools/causal_models/progen3/">progen3/</a>
<a href="proto_tools/tools/database_retrieval/">database_retrieval/</a>             # Sequence and structure database access
├── <a href="proto_tools/tools/database_retrieval/alphafold_db/">alphafold_db/</a>
├── <a href="proto_tools/tools/database_retrieval/alphamissense_db/">alphamissense_db/</a>
├── <a href="proto_tools/tools/database_retrieval/arxiv/">arxiv/</a>
├── <a href="proto_tools/tools/database_retrieval/biorxiv/">biorxiv/</a>
├── <a href="proto_tools/tools/database_retrieval/ccd_lookup/">ccd_lookup/</a>
├── <a href="proto_tools/tools/database_retrieval/encode/">encode/</a>
├── <a href="proto_tools/tools/database_retrieval/ensembl/">ensembl/</a>
├── <a href="proto_tools/tools/database_retrieval/europepmc/">europepmc/</a>
├── <a href="proto_tools/tools/database_retrieval/interproscan/">interproscan/</a>
├── <a href="proto_tools/tools/database_retrieval/ncbi/">ncbi/</a>
├── <a href="proto_tools/tools/database_retrieval/paperclip/">paperclip/</a>
├── <a href="proto_tools/tools/database_retrieval/pdb/">pdb/</a>
├── <a href="proto_tools/tools/database_retrieval/pubchem/">pubchem/</a>
├── <a href="proto_tools/tools/database_retrieval/rfam/">rfam/</a>
├── <a href="proto_tools/tools/database_retrieval/sequence_fetch/">sequence_fetch/</a>
├── <a href="proto_tools/tools/database_retrieval/synbiohub/">synbiohub/</a>
└── <a href="proto_tools/tools/database_retrieval/uniprot/">uniprot/</a>
<a href="proto_tools/tools/epitope_prediction/">epitope_prediction/</a>             # MHC binding and T-cell epitope prediction
├── <a href="proto_tools/tools/epitope_prediction/absolut/">absolut/</a>
└── <a href="proto_tools/tools/epitope_prediction/netmhcpan/">netmhcpan/</a>
<a href="proto_tools/tools/evaluation/">evaluation/</a>                     # Answer scoring against known labels
└── <a href="proto_tools/tools/evaluation/answer/">answer/</a>
<a href="proto_tools/tools/gene_annotation/">gene_annotation/</a>                # Sequence annotation
├── <a href="proto_tools/tools/gene_annotation/antismash/">antismash/</a>
├── <a href="proto_tools/tools/gene_annotation/cctyper/">cctyper/</a>
├── <a href="proto_tools/tools/gene_annotation/commec/">commec/</a>
├── <a href="proto_tools/tools/gene_annotation/crispr_guides/">crispr_guides/</a>
├── <a href="proto_tools/tools/gene_annotation/crispr_tracr_rna/">crispr_tracr_rna/</a>
├── <a href="proto_tools/tools/gene_annotation/defensefinder/">defensefinder/</a>
├── <a href="proto_tools/tools/gene_annotation/infernal/">infernal/</a>
├── <a href="proto_tools/tools/gene_annotation/meme/">meme/</a>
├── <a href="proto_tools/tools/gene_annotation/minced/">minced/</a>
├── <a href="proto_tools/tools/gene_annotation/miranda/">miranda/</a>
├── <a href="proto_tools/tools/gene_annotation/ostir/">ostir/</a>
├── <a href="proto_tools/tools/gene_annotation/plannotate/">plannotate/</a>
├── <a href="proto_tools/tools/gene_annotation/promoter_calculator/">promoter_calculator/</a>
├── <a href="proto_tools/tools/gene_annotation/pyhmmer/">pyhmmer/</a>
├── <a href="proto_tools/tools/gene_annotation/transtermhp/">transtermhp/</a>
└── <a href="proto_tools/tools/gene_annotation/trnascan_se/">trnascan_se/</a>
<a href="proto_tools/tools/inverse_folding/">inverse_folding/</a>                # Sequence design from structures
├── <a href="proto_tools/tools/inverse_folding/caliby/">caliby/</a>
├── <a href="proto_tools/tools/inverse_folding/esm_if1/">esm_if1/</a>
├── <a href="proto_tools/tools/inverse_folding/fampnn/">fampnn/</a>
├── <a href="proto_tools/tools/inverse_folding/ligandmpnn/">ligandmpnn/</a>
└── <a href="proto_tools/tools/inverse_folding/proteinmpnn/">proteinmpnn/</a>
<a href="proto_tools/tools/masked_models/">masked_models/</a>                  # Masked language models
├── <a href="proto_tools/tools/masked_models/ablang/">ablang/</a>
├── <a href="proto_tools/tools/masked_models/biophi/">biophi/</a>
├── <a href="proto_tools/tools/masked_models/codonfm/">codonfm/</a>
├── <a href="proto_tools/tools/masked_models/esm2/">esm2/</a>
├── <a href="proto_tools/tools/masked_models/esm3/">esm3/</a>
├── <a href="proto_tools/tools/masked_models/esmc/">esmc/</a>
├── <a href="proto_tools/tools/masked_models/glm2/">glm2/</a>
└── <a href="proto_tools/tools/masked_models/minerva/">minerva/</a>
<a href="proto_tools/tools/molecular_docking/">molecular_docking/</a>              # Protein-ligand binding pose prediction
└── <a href="proto_tools/tools/molecular_docking/vina/">vina/</a>
<a href="proto_tools/tools/mutagenesis/">mutagenesis/</a>                    # Random sequence mutagenesis
├── <a href="proto_tools/tools/mutagenesis/random_nucleotide/">random_nucleotide/</a>
└── <a href="proto_tools/tools/mutagenesis/random_protein/">random_protein/</a>
<a href="proto_tools/tools/orf_prediction/">orf_prediction/</a>                 # Open reading frame detection
├── <a href="proto_tools/tools/orf_prediction/orfipy/">orfipy/</a>
└── <a href="proto_tools/tools/orf_prediction/prodigal/">prodigal/</a>
<a href="proto_tools/tools/protein_property/">protein_property/</a>               # Protein property prediction
├── <a href="proto_tools/tools/protein_property/aiupred/">aiupred/</a>
├── <a href="proto_tools/tools/protein_property/clean/">clean/</a>
├── <a href="proto_tools/tools/protein_property/deepfri/">deepfri/</a>
├── <a href="proto_tools/tools/protein_property/deeploc2/">deeploc2/</a>
├── <a href="proto_tools/tools/protein_property/deepstabp/">deepstabp/</a>
├── <a href="proto_tools/tools/protein_property/deeptmhmm/">deeptmhmm/</a>
├── <a href="proto_tools/tools/protein_property/metapredict/">metapredict/</a>
├── <a href="proto_tools/tools/protein_property/netsolp/">netsolp/</a>
├── <a href="proto_tools/tools/protein_property/s4pred/">s4pred/</a>
├── <a href="proto_tools/tools/protein_property/signalp6/">signalp6/</a>
├── <a href="proto_tools/tools/protein_property/spurs/">spurs/</a>
├── <a href="proto_tools/tools/protein_property/temstapro/">temstapro/</a>
└── <a href="proto_tools/tools/protein_property/thermompnn/">thermompnn/</a>
<a href="proto_tools/tools/rna_splicing/">rna_splicing/</a>                   # RNA splice site prediction
├── <a href="proto_tools/tools/rna_splicing/pangolin/">pangolin/</a>
├── <a href="proto_tools/tools/rna_splicing/splice_transformer/">splice_transformer/</a>
├── <a href="proto_tools/tools/rna_splicing/spliceai/">spliceai/</a>
└── <a href="proto_tools/tools/rna_splicing/spliceai2/">spliceai2/</a>
<a href="proto_tools/tools/sequence_alignment/">sequence_alignment/</a>             # Sequence search and multiple sequence alignment
├── <a href="proto_tools/tools/sequence_alignment/blast/">blast/</a>
├── <a href="proto_tools/tools/sequence_alignment/cas_offinder/">cas_offinder/</a>
├── <a href="proto_tools/tools/sequence_alignment/crispritz/">crispritz/</a>
├── <a href="proto_tools/tools/sequence_alignment/mafft/">mafft/</a>
└── <a href="proto_tools/tools/sequence_alignment/mmseqs2/">mmseqs2/</a>
<a href="proto_tools/tools/sequence_scoring/">sequence_scoring/</a>               # Genomic and regulatory scoring
├── <a href="proto_tools/tools/sequence_scoring/akitav2/">akitav2/</a>
├── <a href="proto_tools/tools/sequence_scoring/alphagenome/">alphagenome/</a>
├── <a href="proto_tools/tools/sequence_scoring/aparent2/">aparent2/</a>
├── <a href="proto_tools/tools/sequence_scoring/borzoi/">borzoi/</a>
├── <a href="proto_tools/tools/sequence_scoring/cherimoya/">cherimoya/</a>
├── <a href="proto_tools/tools/sequence_scoring/chrombpnet/">chrombpnet/</a>
├── <a href="proto_tools/tools/sequence_scoring/crispron/">crispron/</a>
├── <a href="proto_tools/tools/sequence_scoring/deep_nuclease/">deep_nuclease/</a>
├── <a href="proto_tools/tools/sequence_scoring/deeppbs_specificity/">deeppbs_specificity/</a>
├── <a href="proto_tools/tools/sequence_scoring/deepsilencer/">deepsilencer/</a>
├── <a href="proto_tools/tools/sequence_scoring/deepstarr/">deepstarr/</a>
├── <a href="proto_tools/tools/sequence_scoring/dream_models/">dream_models/</a>
├── <a href="proto_tools/tools/sequence_scoring/enformer/">enformer/</a>
├── <a href="proto_tools/tools/sequence_scoring/genomic_intelligence/">genomic_intelligence/</a>
├── <a href="proto_tools/tools/sequence_scoring/grace/">grace/</a>
├── <a href="proto_tools/tools/sequence_scoring/jores_cnn/">jores_cnn/</a>
├── <a href="proto_tools/tools/sequence_scoring/legnet_lentimpra/">legnet_lentimpra/</a>
├── <a href="proto_tools/tools/sequence_scoring/malinois/">malinois/</a>
├── <a href="proto_tools/tools/sequence_scoring/na_mpnn_specificity/">na_mpnn_specificity/</a>
├── <a href="proto_tools/tools/sequence_scoring/optimus_5prime/">optimus_5prime/</a>
├── <a href="proto_tools/tools/sequence_scoring/parade/">parade/</a>
├── <a href="proto_tools/tools/sequence_scoring/parm/">parm/</a>
├── <a href="proto_tools/tools/sequence_scoring/primer3/">primer3/</a>
├── <a href="proto_tools/tools/sequence_scoring/probound/">probound/</a>
├── <a href="proto_tools/tools/sequence_scoring/puffin/">puffin/</a>
├── <a href="proto_tools/tools/sequence_scoring/rebeca/">rebeca/</a>
├── <a href="proto_tools/tools/sequence_scoring/reglm/">reglm/</a>
├── <a href="proto_tools/tools/sequence_scoring/rs3/">rs3/</a>
├── <a href="proto_tools/tools/sequence_scoring/saluki/">saluki/</a>
├── <a href="proto_tools/tools/sequence_scoring/sapiens_rbs/">sapiens_rbs/</a>
├── <a href="proto_tools/tools/sequence_scoring/segmasker/">segmasker/</a>
├── <a href="proto_tools/tools/sequence_scoring/tiger/">tiger/</a>
└── <a href="proto_tools/tools/sequence_scoring/toehold/">toehold/</a>
<a href="proto_tools/tools/structure_alignment/">structure_alignment/</a>            # Structure comparison
├── <a href="proto_tools/tools/structure_alignment/foldmason/">foldmason/</a>
├── <a href="proto_tools/tools/structure_alignment/foldseek/">foldseek/</a>
├── <a href="proto_tools/tools/structure_alignment/pymol_rmsd/">pymol_rmsd/</a>
├── <a href="proto_tools/tools/structure_alignment/tmalign/">tmalign/</a>
└── <a href="proto_tools/tools/structure_alignment/usalign/">usalign/</a>
<a href="proto_tools/tools/structure_design/">structure_design/</a>               # De novo structure generation
├── <a href="proto_tools/tools/structure_design/rfd4/">rfd4/</a>
└── <a href="proto_tools/tools/structure_design/rfdiffusion3/">rfdiffusion3/</a>
<a href="proto_tools/tools/structure_dynamics/">structure_dynamics/</a>             # Conformational dynamics
└── <a href="proto_tools/tools/structure_dynamics/bioemu/">bioemu/</a>
<a href="proto_tools/tools/structure_prediction/">structure_prediction/</a>           # 3D structure prediction
├── <a href="proto_tools/tools/structure_prediction/alphafold2/">alphafold2/</a>
├── <a href="proto_tools/tools/structure_prediction/alphafold3/">alphafold3/</a>
├── <a href="proto_tools/tools/structure_prediction/boltz2/">boltz2/</a>
├── <a href="proto_tools/tools/structure_prediction/chai1/">chai1/</a>
├── <a href="proto_tools/tools/structure_prediction/esmfold/">esmfold/</a>
├── <a href="proto_tools/tools/structure_prediction/esmfold2/">esmfold2/</a>
├── <a href="proto_tools/tools/structure_prediction/eternafold/">eternafold/</a>
├── <a href="proto_tools/tools/structure_prediction/immunebuilder/">immunebuilder/</a>
├── <a href="proto_tools/tools/structure_prediction/ipknot/">ipknot/</a>
├── <a href="proto_tools/tools/structure_prediction/mol1/">mol1/</a>
├── <a href="proto_tools/tools/structure_prediction/nucleo/">nucleo/</a>
├── <a href="proto_tools/tools/structure_prediction/opendde/">opendde/</a>
├── <a href="proto_tools/tools/structure_prediction/opendde_v2/">opendde_v2/</a>
├── <a href="proto_tools/tools/structure_prediction/protenix/">protenix/</a>
├── <a href="proto_tools/tools/structure_prediction/rf3/">rf3/</a>
├── <a href="proto_tools/tools/structure_prediction/ribonanzanet/">ribonanzanet/</a>
├── <a href="proto_tools/tools/structure_prediction/ribonanzanet2/">ribonanzanet2/</a>
├── <a href="proto_tools/tools/structure_prediction/viennarna/">viennarna/</a>
└── <a href="proto_tools/tools/structure_prediction/x3dna/">x3dna/</a>
<a href="proto_tools/tools/structure_scoring/">structure_scoring/</a>              # Structure quality scoring
├── <a href="proto_tools/tools/structure_scoring/dssp/">dssp/</a>
├── <a href="proto_tools/tools/structure_scoring/ipsae/">ipsae/</a>
├── <a href="proto_tools/tools/structure_scoring/metal3d/">metal3d/</a>
├── <a href="proto_tools/tools/structure_scoring/pdockq2/">pdockq2/</a>
├── <a href="proto_tools/tools/structure_scoring/pyrosetta/">pyrosetta/</a>
├── <a href="proto_tools/tools/structure_scoring/structure_metrics/">structure_metrics/</a>
└── <a href="proto_tools/tools/structure_scoring/tap/">tap/</a>
</pre>

## Guides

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

## Development and Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for full developer setup, storage
configuration, PR format, code style, and testing conventions.

## Use of AI assistance

Since the beginning of 2026, most of the code in this repository has been written with the assistance of AI tools. The architecture of the code and the overall design of the system are the result of careful human decisions. All non-trivial code has been reviewed by a human developer, and we manually review all external PRs.

## Citation

If you use Proto in your research, please cite our preprint:

> Merchant AT, Guo D, Viggiano B, Brennan-Almaraz LE, Hur E, Mai T, Yin P, King SH, Ashley E, Hie BL. **A high-level programming language for generative biology with Proto.** *bioRxiv* (2026). doi: [10.64898/2026.06.22.733870](https://doi.org/10.64898/2026.06.22.733870)

```bibtex
@article{Merchant2026.06.22.733870,
  author = {Merchant, Aditi T and Guo, Daniel and Viggiano, Ben and Brennan-Almaraz, Lucas Emmanuel and Hur, Evelyn and Mai, Tina and Yin, Peter and King, Samuel H and Ashley, Euan and Hie, Brian L},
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

Thank you to <a href="https://www.stanford.edu"><img src="https://www.stanford.edu/icon1.png" alt="" height="16" align="absmiddle"> Stanford University</a>
and the <a href="https://arcinstitute.org"><img src="https://github.com/arcinstitute.png?size=40" alt="" height="16" align="absmiddle"> Arc Institute</a>
for supporting this work's development.

Thank you to everyone who has contributed to `proto-tools`. Contributions of every size are
welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) to get started.

<p align="center">
  <a href="https://github.com/evo-design/proto-tools/graphs/contributors">
    <img src="https://contrib.rocks/image?repo=evo-design/proto-tools" alt="Contributors">
  </a>
</p>
