# Gated model access

A few tools use gated models or software that require accepting a license or
terms-of-use before the weights or binary can be downloaded. The access flow
depends on how the upstream author distributes them.

| Model/Tool | Source | Access |
|------------|--------|--------|
| AlphaGenome | HuggingFace: [google/alphagenome-all-folds](https://huggingface.co/google/alphagenome-all-folds) | Accept Google DeepMind terms, then authenticate with HF (see below) |
| SpliceAI2 | HuggingFace: [illumina-ai/SpliceAI2](https://huggingface.co/illumina-ai/SpliceAI2) | Accept the Illumina SpliceAI2 Model Terms of Use (non-commercial organizations only) in the form at the top of the model card, then authenticate with HF (see below) |
| X3DNA | Gated software (used by `x3dna-fiber`): register free at [x3dna.org](https://x3dna.org/) | After registering, see [`x3dna/SETUP.md`](../proto_tools/tools/structure_prediction/x3dna/SETUP.md) to stage it into the cache (no environment variable needed). |
| netMHCpan | Gated software (used by `netmhcpan-peptides`, `netmhcpan-protein`): request the academic package at [NetMHCpan-4.2](https://services.healthtech.dtu.dk/services/NetMHCpan-4.2/) | Academic/non-profit only, no redistribution; commercial use needs a separate license from <health-software@dtu.dk>. A download link will be sent via email after you are approved. See [`netmhcpan/SETUP.md`](../proto_tools/tools/epitope_prediction/netmhcpan/SETUP.md) for next steps. |
| PARM | Gated software and models (used by `parm-score`): [vansteensellab/PARM](https://github.com/vansteensellab/PARM), under the Oncode Evaluation Software License Agreement | Licensed only to users who agree to its terms (evaluation and academic research use, no distribution, no derivative works); commercial use via <valorization@oncode.nl>. Clone the repository yourself and see [`parm/SETUP.md`](../proto_tools/tools/sequence_scoring/parm/SETUP.md) to stage it in the cache or set `PROTO_PARM_WEIGHTS_DIR`. |
| DeepLoc 2.1 | Gated software (used by `deeploc2-predict`): request the package at [DeepLoc-2.1](https://services.healthtech.dtu.dk/services/DeepLoc-2.1/) | Academic/non-profit only, no redistribution; commercial use needs a separate license from <health-software@dtu.dk>. A download link is e-mailed after you are approved. See [`deeploc2/SETUP.md`](../proto_tools/tools/protein_property/deeploc2/SETUP.md) for next steps. |
| SignalP 6.0 | Gated software (used by `signalp6-predict`): request the package at [SignalP-6.0](https://services.healthtech.dtu.dk/services/SignalP-6.0/) | Academic/non-profit only, no redistribution; commercial use needs a separate license from <health-software@dtu.dk>. A download link is e-mailed after you are approved. See [`signalp6/SETUP.md`](../proto_tools/tools/protein_property/signalp6/SETUP.md) for next steps. |
| Absolut! | Gated software (used by `absolut-binding`): source at [csi-greifflab/Absolut](https://github.com/csi-greifflab/Absolut) under the Inven2 Non-Commercial Use License | Non-profit teaching and research only; no distribution outside your organization, so proto-tools never downloads it. Stage the binary or source and the antigen Structures files as described in [`absolut/SETUP.md`](../proto_tools/tools/epitope_prediction/absolut/SETUP.md). |
| RibonanzaNet2 | Kaggle: [shujun717/ribonanzanet2](https://www.kaggle.com/models/shujun717/ribonanzanet2) (MIT) | Kaggle needs a signed-in account to download; stage the model (and, for secondary structure, the `rnet2-alpha-ss-weights` dataset) yourself. See [`ribonanzanet2/SETUP.md`](../proto_tools/tools/structure_prediction/ribonanzanet2/SETUP.md). |

## For HuggingFace-gated models

1. Create a [HuggingFace](https://huggingface.co) account
2. Visit each model page above and **accept the license/terms**
3. Install the [HuggingFace CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli) and log in:
   ```bash
   curl -LsSf https://hf.co/cli/install.sh | bash
   hf auth login
   ```
   Or set the token directly in your environment:
   ```bash
   export HF_TOKEN=hf_...
   ```
