# CS781 Capstone: Domain Adaptation & Parameter-Efficient Fine-Tuning for Indian Legal NLP

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![HuggingFace Transformers](https://img.shields.io/badge/%F0%9F%A4%97-Transformers-FFD21E?style=flat-square)](https://huggingface.co/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)
[![Academic Benchmark](https://img.shields.io/badge/Benchmark-IIT%20Kanpur-red?style=flat-square)](https://www.iitk.ac.in/)

> **Course:** CS781: Large Language Models (Odd Sem 2026)  
> **Instructor:** Prof. Ashutosh Modi & Teaching Staff  
> **Affiliation:** Department of Computer Science & Engineering, Indian Institute of Technology Kanpur (IITK)  
> **Remote Model Weights:** Synchronized to Hugging Face Hub under [`Paramr/Capstone-Project`](https://huggingface.co/Paramr/Capstone-Project)

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Nomenclature & Method Legend](#nomenclature--method-legend)
3. [Official Dataset Sources & Splits](#official-dataset-sources--splits)
4. [Phase-by-Phase Architecture & Submissions](#phase-by-phase-architecture--submissions)
   - [Phase 1: Legal Language Model Pre-training](#phase-1-legal-language-model-pre-training)
   - [Phase 2: Legal Named Entity Recognition (L-NER)](#phase-2-legal-named-entity-recognition-l-ner)
   - [Phase 3: Rhetorical Role Prediction (RRP)](#phase-3-rhetorical-role-prediction-rrp)
   - [Phase 4: Court Judgment Prediction (CJP)](#phase-4-court-judgment-prediction-cjp)
   - [Phase 5: Legal Statute Identification (LSI)](#phase-5-legal-statute-identification-lsi)
   - [Phase 6: Legal Abstractive Summarization](#phase-6-legal-abstractive-summarization)
   - [Phase 7: Prior Case Retrieval (PCR)](#phase-7-prior-case-retrieval-pcr)
5. [Official Codabench Leaderboard & Best Models](#official-codabench-leaderboard--best-models)
6. [Repository Structure](#repository-structure)
7. [Submission Artifacts](#submission-artifacts)
8. [Quick-Start & Environment Setup](#quick-start--environment-setup)
9. [Academic References & Citation](#academic-references--citation)
10. [Authors & Acknowledgments](#authors--acknowledgments)

---

## Project Overview
This repository contains the complete implementation, parameter-efficient adaptations (PEFT), knowledge distillation (KD) pipelines, and official submission artifacts for the **CS781 Large Language Models Capstone Benchmark** at IIT Kanpur.

The computational legal domain in India presents complex processing challenges: extreme document lengths (often exceeding 10,000 tokens), statutory cross-citations, archaic grammatical conventions, severe multi-label statutory imbalance, and strict procedural discourse conventions. This capstone project addresses these challenges through:
1. **Domain Pretraining from Scratch:** 120M legal tokens sampled across Central Acts, High Court, Supreme Court, and Tribunal judgments.
2. **Parameter-Efficient Fine-Tuning (PEFT):** Low-Rank Adaptation (LoRA), Rank-Stabilized LoRA (rsLoRA), Adaptive LoRA (AdaLoRA), and Low-Rank Multiplicative Adaptation (**LoRMA**, Bihany et al., 2025).
3. **Cross-Phase Representation Transfer:** Injecting Phase 3 Rhetorical Role representations into Phase 4 judgment prediction.
4. **Tailored Objective Functions:** Asymmetric Loss (ASL) for long-tailed multi-label statute identification and hard-negative contrastive InfoNCE for precedent retrieval.
5. **Knowledge Distillation:** Compressing multi-chunk teacher ensembles into efficient student backbones.

---

## Nomenclature & Method Legend

| Symbol / Term | Full Name | Formal Definition / Specification |
|:---|:---|:---|
| **M2** | Legal RoBERTa | Bidirectional Masked LM baseline with Byte-Level BPE tokenizer. |
| **M4** | Custom-Tokenizer MLM | Masked LM pretrained with domain-tailored 16,384 Byte-Level BPE tokenizer. |
| **M6** | Legal GPT-2 | Autoregressive Causal LM (~124M params, 12 layers, 768 hidden dimension, 12 attention heads). |
| **M7** | Legal LLaMA | Modern Autoregressive Causal LM (~111.4M base params, 14 layers, 12 heads, RMSNorm, SwiGLU, RoPE). |
| **LoRA** | Low-Rank Adaptation | Additive parameter-efficient adapter ($W = W_0 + \frac{\alpha}{r}BA$) applied to attention projections (Hu et al., 2022). |
| **rsLoRA** | Rank-Stabilized LoRA | LoRA with scaling factor $\gamma = \frac{\alpha}{\sqrt{r}}$ to stabilize gradient dynamics at larger ranks (Kalajdzievski, 2023). |
| **LoRMA** | Low-Rank Multiplicative Adaptation | Multiplicative weight matrix adaptation ($W = (I + \frac{\alpha}{r}BA)W_0$) developed at IIT Kanpur (Bihany, Patel, Modi, 2025). |
| **AdaLoRA** | Adaptive Low-Rank Adaptation | Dynamic budget allocation parameterized by singular value decomposition (SVD) pruning (Zhang et al., 2023). |
| **KD** | Knowledge Distillation | Teacher posterior matching using KL-divergence with temperature scaling $\tau$. |
| **ASL** | Asymmetric Loss | Dynamically down-weights easy negatives to counter multi-label class imbalance ($\gamma_+ = 0, \gamma_- = 4, m = 0.05$). |
| **RR Cues** | Rhetorical Role Augmentation | Concatenation of Phase 3 discourse role representations into sentence/document representations. |

---

## Official Dataset Sources & Splits

The benchmark evaluates models across fixed partitions specified in the course guidelines:

| Phase | Task Description | Corpus Origin | Train Split | Validation / Dev Split | Test Split | Task / Output Format |
|:---:|:---|:---|:---:|:---:|:---:|:---|
| **Phase 1** | LM Pretraining | Central Acts, High Courts, Supreme Court, Tribunals | $\approx$ 120M tokens | $\approx$ 6M tokens (5%) | 1,000 prompts | 512-word prompt $\rightarrow$ 128-word continuation |
| **Phase 2** | Legal NER | Indian Court Judgments (L-NER Benchmark) | 35 cases (Fold 1) | 35 cases (Fold 2) | 35 cases (Fold 3) | Raw text $\rightarrow$ 12 entity types with character offsets |
| **Phase 3** | Rhetorical Role Pred. | Commercial Law (CL) & Income Tax (IT) Judgments | 80 docs (16,845 sents) | 10 docs (2,142 sents) | 10 docs (2,197 sents) | Sentences $\rightarrow$ 7 rhetorical roles per sentence |
| **Phase 4** | Court Judgment Pred. | Indian Court Judgments (Binary CJPE) | 37,387 cases | 3,505 cases | 1,517 cases | Full judgment $\rightarrow$ Binary outcome ($0 = \text{Dismissed}, 1 = \text{Allowed}$) |
| **Phase 5** | Legal Statute Ident. | Indian Court Judgments (Statute Identification) | 42,750 cases | 10,181 cases | 13,019 cases | Full judgment $\rightarrow$ Multi-label candidate statute IDs list |
| **Phase 6** | Abstractive Summarization| Indian Supreme Court Judgments (IN-Abs) | 6,327 cases (90%) | 703 cases (10%) | 100 cases | Long judgment $\rightarrow$ Abstractive summary (250–400 words) |
| **Phase 7** | Prior Case Retrieval | IndianKanoon Precedents (Prior Case Retrieval) | 827 queries (4,320 cands)| 118 queries (1,023 cands)| 237 queries (1,727 cands)| Query text $\rightarrow$ Top-7 citation candidate case IDs |

---

## Phase-by-Phase Architecture & Submissions

### Phase 1: Legal Language Model Pre-training
- **Task:** Domain-specific pretraining from scratch on 120M tokens from Indian Central Acts, High Court and Supreme Court judgments, and Tribunals.
- **Architectures Evaluated:**
  - `M2`: Bidirectional Masked LM (Legal RoBERTa baseline).
  - `M4`: Domain-custom 16,384 Byte-Level BPE tokenizer with Masked LM objective.
  - `M6`: Causal LM (Legal GPT-2 architecture, 12 layers, 768 hidden dimension, 12 attention heads, ~124M parameters).
  - `M7`: Modern Causal LM (Legal LLaMA architecture, 14 layers, 12 attention heads, intermediate dimension 2048, RMSNorm, SwiGLU, RoPE, ~111.4M parameters).
- **Submissions:**
  - `Phase1_legal_LM_pretraining/M2/` — M2 Masked LM baseline.
  - `Phase1_legal_LM_pretraining/M4/` — M4 Custom BPE Masked LM.
  - `Phase1_legal_LM_pretraining/M6/` — M6 Legal GPT-2 Causal LM.
  - `Phase1_legal_LM_pretraining/M7/` — M7 Legal LLaMA Causal LM (**Best Model**).
- **Evaluation Paradigm Note:** Masked LMs (M2, M4) evaluate via token-level pseudo-perplexity over masked spans, whereas Causal LMs (M6, M7) evaluate via standard autoregressive language modeling perplexity on held-out continuation sequences.

---

### Phase 2: Legal Named Entity Recognition (L-NER)
- **Task:** Token-level classification identifying 12 legal entity types: *Court, Petitioner, Respondent, Judge, Lawyer, Date, Org, GPE, Statute, Provision, Case_Number, Witness*.
- **Submissions:**
  - `Phase2_legal_NER/M6P2_full_fine_tune/` — Full fine-tuning of Model 6 with linear classification head.
  - `Phase2_legal_NER/M6P2_kd/` — Knowledge distillation into Model 6 student architecture.
  - `Phase2_legal_NER/M7P2_full_fine_tune/` — Full fine-tuning of Model 7 with subword-to-character boundary realignment.
  - `Phase2_legal_NER/M7P2_kd/` — Distilled 7-layer Student from 14-layer Model 7 Teacher (**Best Model**).
- **Key Methodological Details:**
  - BIO token labeling scheme with subword alignment mapping character offsets directly back to raw document character positions.
  - Label smoothing ($\epsilon = 0.1$) to prevent overconfident calibration on sparse classes (*Witness*, *Provision*).

---

### Phase 3: Rhetorical Role Prediction (RRP)
- **Task:** Sentence-level discourse parsing classifying judgment sentences into 7 rhetorical roles: *Facts, Ruling by Lower Court, Argument, Statute, Precedent, Ratio of the decision, Ruling by Present Court*.
- **Submissions:**
  - `Phase3_Rhetorical_role_prediction/M6P3_rsLORA_fine_tune/` — Rank-Stabilized LoRA on Model 6 ($r=16, \alpha=32, \gamma = \alpha/\sqrt{r}$).
  - `Phase3_Rhetorical_role_prediction/M6P3_rsLORA_optimised/` — Context-window optimized rsLoRA on Model 6 (**Best Model**).
  - `Phase3_Rhetorical_role_prediction/M7P3_LORA_fine_tune/` — Standard additive LoRA on Model 7 attention projections (`q_proj`, `k_proj`, `v_proj`).
  - `Phase3_Rhetorical_role_prediction/M7P3_LORMA_fine_tune/` — Multiplicative LoRMA adapters on Model 7 ($r=16, \alpha=16$).
  - `Phase3_Rhetorical_role_prediction/M7M6_ensemble/` — Soft probability logit blending of Model 6 and Model 7 predictions.
  - `Phase3_Rhetorical_role_prediction/M7P3_kd/` — Distillation of consensus teacher distribution into Model 7.
- **Key Methodological Details:**
  - Local contextual windowing ($\pm 2$ neighboring sentences) captures discourse transitions (e.g., transition from *Argument* to *Ratio of the decision*).
  - Addressed corpus skew where *Facts* and *Ratio of the decision* account for $>65\%$ of all sentences.

---

### Phase 4: Court Judgment Prediction (CJP)
- **Task:** Binary classification predicting appeal/petition outcome ($0 = \text{Dismissed}, 1 = \text{Allowed}$) from complete judgment texts.
- **Submissions:**
  - `Phase4_Court_judgement_prediction/M6P4_LORMA_fine_tune/` — Model 6 with LoRMA multiplicative adapters (**Best Model**).
  - `Phase4_Court_judgement_prediction/M7_LORMA_cjp/` — Model 7 with LoRMA adaptation.
  - `Phase4_Court_judgement_prediction/M7_LORMA_RR_cjp/` — Model 7 LoRMA augmented with Phase 3 Rhetorical Role embeddings.
  - `Phase4_Court_judgement_prediction/M7P4_AdaLorA_fine_tune/` — Model 7 with AdaLoRA dynamic rank allocation.
  - `Phase4_Court_judgement_prediction/M7M6_kd_cjp/` — Cross-model distillation from Model 7 teacher to Model 6 student.
- **Key Methodological Details:**
  - **Stratified Head-Tail Chunking:** Concentrated 3 chunks on the head (facts, procedural history) and 5 chunks on the tail (judicial reasoning and final orders), designed to prioritize the final operative reasoning and decree paragraphs that carry the dispositive outcome in Indian appellate judgments.

---

### Phase 5: Legal Statute Identification (LSI)
- **Task:** Multi-label statutory retrieval identifying relevant legal statutes and sections from raw case facts.
- **Submissions:**
  - `Phase5_Legal_statute_identification/M6P5_LORMA_fine_tune/` — Baseline LoRMA on Model 6 with standard BCE.
  - `Phase5_Legal_statute_identification/M6P5_LORMA_fine_tune_ASL/` — Model 6 LoRMA trained with Asymmetric Loss (ASL).
  - `Phase5_Legal_statute_identification/M7_LORMA_LSI/` — Baseline LoRMA on Model 7.
  - `Phase5_Legal_statute_identification/M7_LORMA_chunk_logit_max/` — Multiple-instance learning with chunk-logit max pooling.
  - `Phase5_Legal_statute_identification/M7_LORMA_statute_cue/` — Context windowing centered around statutory cue terms (*Section, Act, Article*).
  - `Phase5_Legal_statute_identification/M7_AdaLorA_LSI/` — Dynamic SVD parameter allocation using AdaLoRA.
  - `Phase5_Legal_statute_identification/M7P5_LORMA_fine_tune_ASL/` — Model 7 LoRMA with Asymmetric Loss.
  - `Phase5_Legal_statute_identification/M7M6P5_kd/` — Knowledge distillation into Model 6 student.
  - `Phase5_Legal_statute_identification/M7M6P5_kd_LSI/` — Temperature-calibrated KD with dual-basis representation (**Best Model**).
- **Key Methodological Details:**
  - **Asymmetric Loss (ASL):** Eliminates gradient interference from the vast space of un-cited statutes using hard thresholding:
    $$\mathcal{L}_{\text{ASL}} = - y (1-p)^{\gamma_+} \log(p) - (1-y) (p_m)^{\gamma_-} \log(1-p_m), \quad p_m = \max(p - m, 0)$$
    with hyperparameter settings $\gamma_+ = 0, \gamma_- = 4, m = 0.05$.

---

### Phase 6: Legal Abstractive Summarization
- **Task:** Condensing multi-page Supreme Court judgments into cohesive 250–400 word executive case summaries.
- **Submissions:**
  - `Phase6_Abstractive_summarization/M6P6_LORMA_fine_tune/` — Model 6 with LoRMA adaptation.
  - `Phase6_Abstractive_summarization/M7P6_LORMA_fine_tune/` — Model 7 with LoRMA adaptation and 3-stage windowing.
  - `Phase6_Abstractive_summarization/M7P6_AdaLoRA_fine_tune/` — Model 7 with AdaLoRA dynamic rank adaptation.
  - `Phase6_Abstractive_summarization/M7M6P6_kd/` — Model 7 Teacher $\rightarrow$ Model 6 Student KD (**Best Model**).
  - `Phase6_Abstractive_summarization/M7M6P6_kd_assym_ratio_heavy_window/` — Sequence-level KD exploring Ext 3 Asymmetric Ratio-Heavy Windowing.
- **Key Methodological Details:**
  - **Ext 3 (Asymmetric Ratio-Heavy Window):** A tailored context budgeting strategy designed for Indian judicial decisions that allocates 512 tokens to Head (procedural context & facts), 512 tokens to Mid (arguments/issues), and an asymmetric 1,024 tokens to Tail (ratio, judicial holding, and final decree) to maximize attention on operative rulings.
  - Repetition penalty ($1.25$) and beam decoding ($B=4$) to prevent hallucination and degenerate looping on statutory formulas.

---

### Phase 7: Prior Case Retrieval (PCR)
- **Task:** Dense precedent retrieval ranking the top-7 legally relevant prior judgments for a query document from a candidate case pool.
- **Submissions:**
  - `Phase7_Prior_case_retrieval/M6P7_LORMA_fine_tune/` — Model 6 bi-encoder with LoRMA projections.
  - `Phase7_Prior_case_retrieval/M7P7_LORMA_fine_tune/` — Model 7 bi-encoder with LoRMA multiplicative adapters ($r=16, \alpha=16$).
  - `Phase7_Prior_case_retrieval/M7M6P7_kd/` — Dual-encoder student distilled from cross-encoder teacher scores.
  - `Phase7_Prior_case_retrieval/M7P7_AdaLoRA_fine_tune/` — Model 7 AdaLoRA with BM25 hard-negative mining and 4-way score fusion (**Best Model**).
- **Key Methodological Details:**
  - **BM25 Hard-Negative Mining:** In-batch negative sampling is augmented with top lexical BM25 false-positive cases to force the bi-encoder to learn semantic legal doctrine rather than superficial lexical overlap.
  - **Dual-Encoder Contrastive Loss:** InfoNCE loss with temperature $\tau = 0.05$:
    $$\mathcal{L}_{\text{InfoNCE}} = - \log \frac{\exp(\text{sim}(q, d^+) / \tau)}{\exp(\text{sim}(q, d^+) / \tau) + \sum_{j} \exp(\text{sim}(q, d_j^-) / \tau)}$$

---

## Official Codabench Leaderboard & Best Models

The table below reports the **official Codabench evaluation results**, competition leaderboard ranks, and designated best model submissions across all seven benchmark phases:

| Phase | Benchmark Task | Primary Metric (Value) | Leaderboard Rank | Valid Submissions | Best Model Submission Folder |
|:---:|:---|:---:|:---:|:---:|:---|
| **Phase 1** | Legal LM Pretraining | **0.8309** | 74 | 4 | `Phase1_legal_LM_pretraining/M7` |
| **Phase 2** | Legal NER | **0.3749** | 104 | 4 | `Phase2_legal_NER/M7P2_kd` |
| **Phase 3** | Rhetorical role prediction | **0.4229** | 113 | 5 | `Phase3_Rhetorical_role_prediction/M6P3_rsLORA_optimised` |
| **Phase 4** | Court judgment prediction | **0.7068** | 76 | 7 | `Phase4_Court_judgement_prediction/M6P4_LORMA_fine_tune` |
| **Phase 5** | Legal statute identification | **0.3841** | 56 | 9 | `Phase5_Legal_statute_identification/M7M6P5_kd_LSI` |
| **Phase 6** | Abstractive summarization | **0.8372** | 71 | 5 | `Phase6_Abstractive_summarization/M7M6P6_kd` |
| **Phase 7** | Prior Case Retrieval (PCR) | **0.43** | 53 | 4 | `Phase7_Prior_case_retrieval/M7P7_AdaLoRA_fine_tune` |

> **Total Valid Codabench Submissions Across All Phases:** **38**

---

## Repository Structure

```text
CS781-Indian-Legal-NLP-Benchmark/
├── Phase1_legal_LM_pretraining/
│   ├── M2/                         # Masked LM (Legal RoBERTa baseline)
│   ├── M4/                         # Masked LM (Custom 16K BPE Tokenizer)
│   ├── M6/                         # Causal LM (Legal GPT-2 architecture, ~124M)
│   └── M7/                         # Causal LM (Modern Legal LLaMA architecture, ~111.4M) [Best]
├── Phase2_legal_NER/
│   ├── M6P2_full_fine_tune/        # Full fine-tuning of Model 6
│   ├── M6P2_kd/                    # Distilled student model (M6)
│   ├── M7P2_full_fine_tune/        # Full fine-tuning of Model 7
│   └── M7P2_kd/                    # Distilled 7-layer student model (M7) [Best]
├── Phase3_Rhetorical_role_prediction/
│   ├── M6P3_rsLORA_fine_tune/      # Rank-Stabilized LoRA on Model 6
│   ├── M6P3_rsLORA_optimised/      # Context window-optimized rsLoRA on Model 6 [Best]
│   ├── M7M6_ensemble/              # Model 6 + Model 7 cross-architecture consensus ensemble
│   ├── M7P3_kd/                    # Distilled student model from ensemble teacher
│   ├── M7P3_LORA_fine_tune/        # Standard additive LoRA on Model 7
│   └── M7P3_LORMA_fine_tune/       # Multiplicative LoRMA adapters on Model 7
├── Phase4_Court_judgement_prediction/
│   ├── M6P4_LORMA_fine_tune/       # Model 6 with LoRMA fine-tuning [Best]
│   ├── M7M6_kd_cjp/                # Model 7 Teacher -> Model 6 Student KD
│   ├── M7P4_AdaLorA_fine_tune/     # SVD Adaptive LoRA on Model 7
│   ├── M7_LORMA_cjp/               # Baseline LoRMA on Model 7
│   └── M7_LORMA_RR_cjp/            # Model 7 LoRMA augmented with Phase 3 Rhetorical Role cues
├── Phase5_Legal_statute_identification/
│   ├── M6P5_LORMA_fine_tune/       # Baseline LoRMA on Model 6
│   ├── M6P5_LORMA_fine_tune_ASL/   # Model 6 LoRMA + Asymmetric Loss
│   ├── M7M6P5_kd/                  # Knowledge distillation student model
│   ├── M7M6P5_kd_LSI/              # Temperature-calibrated KD with dual-basis representation [Best]
│   ├── M7P5_LORMA_fine_tune_ASL/   # Model 7 LoRMA + Asymmetric Loss
│   ├── M7_AdaLorA_LSI/             # AdaLoRA adaptive parameter adapter on Model 7
│   ├── M7_LORMA_chunk_logit_max/   # Multiple-instance learning via chunk-logit max pooling
│   ├── M7_LORMA_LSI/               # Baseline LoRMA on Model 7
│   └── M7_LORMA_statute_cue/       # Citation marker windowed model
├── Phase6_Abstractive_summarization/
│   ├── M6P6_LORMA_fine_tune/       # Model 6 with LoRMA adaptation
│   ├── M7M6P6_kd/                  # Model 7 -> Model 6 KD [Best]
│   ├── M7M6P6_kd_assym_ratio_heavy_window/ # KD exploration with Ext 3 Asymmetric Windowing
│   ├── M7P6_AdaLoRA_fine_tune/     # Model 7 with AdaLoRA generative adapter
│   └── M7P6_LORMA_fine_tune/       # Model 7 with LoRMA adaptation
├── Phase7_Prior_case_retrieval/
│   ├── M6P7_LORMA_fine_tune/       # Dense bi-encoder with LoRMA projection on Model 6
│   ├── M7M6P7_kd/                  # Distilled dual-encoder student
│   ├── M7P7_AdaLoRA_fine_tune/     # Adaptive dense retriever + BM25 hard negatives [Best]
│   └── M7P7_LORMA_fine_tune/       # Multiplicative LoRMA InfoNCE bi-encoder
├── .gitignore                      # Git exclusions for checkpoints, caches, and temporary files
├── LICENSE                         # MIT License
├── README.md                       # Comprehensive documentation and reproducibility report
└── requirements.txt                # Pinned dependency specifications
```

---

## Submission Artifacts

Every submission subfolder across all seven phases is structured to contain:
1. **Interactive Jupyter Notebook (`.ipynb`):** Self-contained, executable notebook implementing data ingestion, preprocessing, tokenization, model loading, PEFT/distillation training, and evaluation.
2. **Official Codabench Submission Package (`.zip`):** Standalone archive containing the exact prediction outputs (`prediction.json` or `prediction.csv`) evaluated by the official Codabench competition harness.

---

## Quick-Start & Environment Setup

### 1. Environment Installation
```bash
# Clone the repository
git clone https://github.com/paramr214/CS781-Indian-Legal-NLP-Benchmark.git
cd CS781-Indian-Legal-NLP-Benchmark

# Create and activate a clean virtual environment
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install dependencies from requirements.txt
pip install -r requirements.txt
```

### 2. Executing an End-to-End Notebook
Launch Jupyter Lab or Notebook and run any phase pipeline:
```bash
jupyter lab
```
Example execution path:
`Phase3_Rhetorical_role_prediction/M7P3_LORMA_fine_tune/M7P3_LORMA_fine_tuning.ipynb`

---

## Academic References & Citation

If you use or build upon these implementations, please cite:

```bibtex
@misc{cs781_indian_legal_nlp_2026,
  title={Domain Adaptation and Parameter-Efficient Fine-Tuning for the Indian Legal NLP Benchmark},
  author={CS781 Project Team},
  year={2026},
  institution={Indian Institute of Technology Kanpur},
  howpublished={\url{https://github.com/paramr214/CS781-Indian-Legal-NLP-Benchmark}}
}
```

### Core Methodological References
- **LoRMA:** Bihany, H., Patel, S., & Modi, A. (2025). *LoRMA: Low-Rank Multiplicative Adaptation for LLMs*. arXiv:2506.07621.
- **LoRA:** Hu, E. J., Shen, Y., Wallis, P., et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models*. International Conference on Learning Representations (ICLR 2022).
- **rsLoRA:** Kalajdzievski, D. (2023). *A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA*. arXiv:2312.03732.
- **AdaLoRA:** Zhang, Q., Chen, M., Bukharin, A., et al. (2023). *AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning*. International Conference on Learning Representations (ICLR 2023).
- **Asymmetric Loss (ASL):** Ridnik, T., Ben-Baruch, E., Zamir, A., et al. (2021). *Asymmetric Loss For Multi-Label Classification*. IEEE International Conference on Computer Vision (ICCV 2021).

### Benchmark & Dataset References
- **LegalEval (SemEval-2023 Task 6):** Kalamkar, P., Agarwal, A., Karn, H., Gupta, S., Karn, S., & Raghavan, V. (2023). *SemEval-2023 Task 6: LegalEval - Understanding Legal Texts*. In Proceedings of the 17th International Workshop on Semantic Evaluation (SemEval 2023).
- **L-NER Corpus:** Prasad, D., Sharma, K., & Modi, A. (2022). *Legal Named Entity Recognition on Indian Court Judgments*.
- **Rhetorical Roles Corpus:** Kalamkar, P., Tiwari, A., Agarwal, A., Karn, S., Gupta, S., Bansal, R., & Raghavan, V. (2022). *Corpus for Rhetorical Role Labeling of Indian Court Judgments*.
- **ILDC Benchmark:** Malik, V., Sanjay, R., Nigam, S. K., Ghosh, K., Guha, S., Bhattacharya, A., & Modi, A. (2021). *ILDC for CJPE: Indian Legal Documents Corpus for Court Judgment Prediction and Explanation*. In Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics (ACL-IJCNLP 2021).
- **IL-TUR Benchmark:** Paul, S., Mandal, A., Goyal, P., & Ghosh, S. (2022). *IL-TUR: Indian Legal Text Understanding and Reasoning*.
- **InLegalBERT:** Paul, S., Mandal, A., Goyal, P., & Ghosh, S. (2023). *Pre-trained Language Models for the Indian Legal Domain*. In Proceedings of the International Conference on Artificial Intelligence and Law (ICAIL 2023).

---

## Authors & Acknowledgments

- **Authors:** CS781 Capstone Project Team, Indian Institute of Technology Kanpur
- **Course Instructor:** Prof. Ashutosh Modi & Teaching Staff, Department of CSE, IIT Kanpur
- **Course:** CS781: Large Language Models (Odd Sem 2026)
- **Acknowledgments:** We thank the course instructor Prof. Ashutosh Modi and the teaching assistants of CS781 at IIT Kanpur for designing the benchmark challenge, providing computational guidance, and managing the Codabench evaluation platform.

---

> **Report & Best Codes:** The zip file `CS781_CP_Param_Rathi_250886_report_code` contains the project report, along with the best-scoring codes for each part.

> **Note:** This repository is subject to change and may be updated or modified at any time for improvement.
