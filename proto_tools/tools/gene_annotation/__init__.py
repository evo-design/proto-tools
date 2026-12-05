"""Gene annotation and sequence search tools."""

# antiSMASH tools
from proto_tools.tools.gene_annotation.antismash import (
    AntismashCoreGene,
    AntismashKnownClusterHit,
    AntismashProtocluster,
    AntismashRegion,
    AntismashRegionsConfig,
    AntismashRegionsInput,
    AntismashRegionsOutput,
    AntismashSequenceResult,
    run_antismash_regions,
)
from proto_tools.tools.gene_annotation.cctyper import (
    CCTyperCasGene,
    CCTyperCasOperon,
    CCTyperCrisprArray,
    CCTyperLociConfig,
    CCTyperLociInput,
    CCTyperLociOutput,
    CCTyperLocus,
    CCTyperSequenceResult,
    run_cctyper_loci,
)

# Common Mechanism tools
from proto_tools.tools.gene_annotation.commec import (
    CommecHit,
    CommecScreenConfig,
    CommecScreenInput,
    CommecScreenOutput,
    CommecSequenceResult,
    run_commec_screen,
)

# CRISPR guide tools
from proto_tools.tools.gene_annotation.crispr_guides import (
    CRISPRGuideCandidate,
    CRISPRGuideEnumerationConfig,
    CRISPRGuideEnumerationInput,
    CRISPRGuideEnumerationOutput,
    CRISPRGuideRegion,
    CRISPRGuideRegionResult,
    run_crispr_guides_enumerate,
)

# CRISPRtracrRNA tools
from proto_tools.tools.gene_annotation.crispr_tracr_rna import (
    CrisprTracrRNAConfig,
    CrisprTracrRNAInput,
    CrisprTracrRNAOutput,
    CrisprTracrRNAPrediction,
    CrisprTracrRNASequenceResult,
    run_crispr_tracr_rna,
)

# DefenseFinder tools
from proto_tools.tools.gene_annotation.defensefinder import (
    DefenseFinderSequenceResult,
    DefenseFinderSystemsConfig,
    DefenseFinderSystemsInput,
    DefenseFinderSystemsOutput,
    DefenseGene,
    DefenseSystem,
    run_defensefinder_systems,
)

# Infernal tools
from proto_tools.tools.gene_annotation.infernal import (
    InfernalCmscanConfig,
    InfernalCmscanInput,
    InfernalCmscanOutput,
    InfernalCmsearchConfig,
    InfernalCmsearchInput,
    InfernalCmsearchOutput,
    InfernalHit,
    InfernalSequenceResult,
    run_infernal_cmscan,
    run_infernal_cmsearch,
)

# MEME tools
from proto_tools.tools.gene_annotation.meme import (
    FimoMatch,
    FimoSequenceMatches,
    MEMEFimoScanConfig,
    MEMEFimoScanInput,
    MEMEFimoScanOutput,
    run_meme_fimo_scan,
)

# MinCED tools
from proto_tools.tools.gene_annotation.minced import (
    CrisprArray,
    CrisprRepeatSpacer,
    MincedConfig,
    MincedInput,
    MincedOutput,
    MincedSequenceResult,
    run_minced,
)

# miRanda tools
from proto_tools.tools.gene_annotation.miranda import (
    MirandaConfig,
    MirandaInput,
    MirandaOutput,
    MirandaSequenceResult,
    MirandaTargetSite,
    run_miranda_scan,
)

# OSTIR tools
from proto_tools.tools.gene_annotation.ostir import (
    OstirConfig,
    OstirInput,
    OstirOutput,
    OstirPrediction,
    OstirSequenceResult,
    run_ostir,
)

# pLannotate tools
from proto_tools.tools.gene_annotation.plannotate import (
    PlannotateAnnotateConfig,
    PlannotateAnnotateInput,
    PlannotateAnnotateOutput,
    PlannotateSequenceResult,
    PlasmidFeature,
    run_plannotate_annotate,
)

# Promoter Calculator tools
from proto_tools.tools.gene_annotation.promoter_calculator import (
    PromoterCalculatorConfig,
    PromoterCalculatorInput,
    PromoterCalculatorOutput,
    PromoterCalculatorSequenceResult,
    PromoterPrediction,
    run_promoter_calculator,
)

# PyHMMER tools
from proto_tools.tools.gene_annotation.pyhmmer import (
    DomainHit,
    PyHmmerConfig,
    PyHmmscanConfig,
    PyHmmscanInput,
    PyHmmscanOutput,
    PyHmmsearchConfig,
    PyHmmsearchInput,
    PyHmmsearchOutput,
    PyJackhmmerConfig,
    PyJackhmmerInput,
    PyJackhmmerOutput,
    PyNhmmerConfig,
    PyNhmmerInput,
    PyNhmmerOutput,
    PyPhmmerConfig,
    PyPhmmerInput,
    PyPhmmerOutput,
    SequenceHit,
    run_pyhmmer_hmmscan,
    run_pyhmmer_hmmsearch,
    run_pyhmmer_jackhmmer,
    run_pyhmmer_nhmmer,
    run_pyhmmer_phmmer,
)

# TransTermHP tools
from proto_tools.tools.gene_annotation.transtermhp import (
    TransTermHPConfig,
    TransTermHPInput,
    TransTermHPOutput,
    TransTermHPSequenceResult,
    TransTermHPTerminator,
    run_transtermhp,
)

# tRNAscan-SE tools
from proto_tools.tools.gene_annotation.trnascan_se import (
    TrnaPrediction,
    TrnascanSEScanConfig,
    TrnascanSEScanInput,
    TrnascanSEScanOutput,
    TrnascanSESequenceResult,
    run_trnascan_se_scan,
)

__all__ = [
    # tRNAscan-SE
    "TrnaPrediction",
    "TrnascanSEScanConfig",
    "TrnascanSEScanInput",
    "TrnascanSEScanOutput",
    "TrnascanSESequenceResult",
    "run_trnascan_se_scan",
    # CRISPRCasTyper
    "CCTyperCasGene",
    "CCTyperCasOperon",
    "CCTyperCrisprArray",
    "CCTyperLociConfig",
    "CCTyperLociInput",
    "CCTyperLociOutput",
    "CCTyperLocus",
    "CCTyperSequenceResult",
    "run_cctyper_loci",
    # Common Mechanism
    "CommecHit",
    "CommecScreenConfig",
    "CommecScreenInput",
    "CommecScreenOutput",
    "CommecSequenceResult",
    "run_commec_screen",
    "AntismashCoreGene",
    "AntismashKnownClusterHit",
    "AntismashProtocluster",
    "AntismashRegion",
    "AntismashRegionsConfig",
    "AntismashRegionsInput",
    "AntismashRegionsOutput",
    "AntismashSequenceResult",
    "run_antismash_regions",
    # CRISPR tools
    "CRISPRGuideCandidate",
    "CRISPRGuideEnumerationConfig",
    "CRISPRGuideEnumerationInput",
    "CRISPRGuideEnumerationOutput",
    "CRISPRGuideRegion",
    "CRISPRGuideRegionResult",
    "run_crispr_guides_enumerate",
    # PyHMMER
    "run_pyhmmer_hmmsearch",
    "run_pyhmmer_hmmscan",
    "run_pyhmmer_phmmer",
    "run_pyhmmer_nhmmer",
    "run_pyhmmer_jackhmmer",
    "PyHmmsearchInput",
    "PyHmmsearchConfig",
    "PyHmmsearchOutput",
    "PyHmmscanInput",
    "PyHmmscanConfig",
    "PyHmmscanOutput",
    "PyPhmmerInput",
    "PyPhmmerConfig",
    "PyPhmmerOutput",
    "PyNhmmerInput",
    "PyNhmmerConfig",
    "PyNhmmerOutput",
    "PyJackhmmerInput",
    "PyJackhmmerConfig",
    "PyJackhmmerOutput",
    "SequenceHit",
    "DomainHit",
    "PyHmmerConfig",
    # CRISPRtracrRNA
    "CrisprTracrRNAConfig",
    "CrisprTracrRNAInput",
    "CrisprTracrRNAOutput",
    "CrisprTracrRNAPrediction",
    "CrisprTracrRNASequenceResult",
    "run_crispr_tracr_rna",
    # DefenseFinder
    "DefenseFinderSequenceResult",
    "DefenseFinderSystemsConfig",
    "DefenseFinderSystemsInput",
    "DefenseFinderSystemsOutput",
    "DefenseGene",
    "DefenseSystem",
    "run_defensefinder_systems",
    # Infernal
    "InfernalCmscanConfig",
    "InfernalCmscanInput",
    "InfernalCmscanOutput",
    "InfernalCmsearchConfig",
    "InfernalCmsearchInput",
    "InfernalCmsearchOutput",
    "InfernalHit",
    "InfernalSequenceResult",
    "run_infernal_cmscan",
    "run_infernal_cmsearch",
    # MEME
    "FimoMatch",
    "FimoSequenceMatches",
    "MEMEFimoScanConfig",
    "MEMEFimoScanInput",
    "MEMEFimoScanOutput",
    "run_meme_fimo_scan",
    # MinCED
    "run_minced",
    "MincedInput",
    "MincedConfig",
    "MincedOutput",
    "MincedSequenceResult",
    "CrisprArray",
    "CrisprRepeatSpacer",
    # miRanda
    "run_miranda_scan",
    "MirandaInput",
    "MirandaConfig",
    "MirandaOutput",
    "MirandaSequenceResult",
    "MirandaTargetSite",
    # pLannotate
    "PlannotateAnnotateConfig",
    "PlannotateAnnotateInput",
    "PlannotateAnnotateOutput",
    "PlannotateSequenceResult",
    "PlasmidFeature",
    "run_plannotate_annotate",
    # Promoter Calculator
    "run_promoter_calculator",
    "PromoterCalculatorInput",
    "PromoterCalculatorConfig",
    "PromoterCalculatorOutput",
    "PromoterCalculatorSequenceResult",
    "PromoterPrediction",
    # OSTIR
    "OstirConfig",
    "OstirInput",
    "OstirOutput",
    "OstirPrediction",
    "OstirSequenceResult",
    "run_ostir",
    # TransTermHP
    "run_transtermhp",
    "TransTermHPConfig",
    "TransTermHPInput",
    "TransTermHPOutput",
    "TransTermHPSequenceResult",
    "TransTermHPTerminator",
]
