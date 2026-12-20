# 01 — Literature review and gap

**Status:** complete synthesis for initial registration. The detailed source-by-source notes, figures, and tables remain in the separately supplied AES_Literature_Review_01-08.pdf (and its DOCX). This document is the concise, repository-facing synthesis of that review, not a new systematic search or verification of every cited finding.

## Evidence base and connection to the experiment

| Study | Relevant contribution | Why our experiment is complementary |
|---|---|---|
| Crossley et al. (2023) | Expert-rated ELL writing; six analytic traits, five integer anchors, averaged human scores, reliability filtering. | Provides reference labels and authentic rubric. Model agreement with averaged scores is not equivalent to human-human agreement. |
| Misgna et al. (2025) | Survey of deep-learning AES and feedback; holistic vs analytic scoring, prompt dependence, interpretability, evaluation metrics. | Motivates trait-level agreement and explicit evidence. Secondary source, not direct proof of a rubric ablation gain. |
| Lee et al. (2024) | Multi-Trait Specialization structures zero-shot scoring with trait-oriented prompts and other components. | Bundled intervention and holistic evaluation do not isolate correctness of descriptor-to-trait mapping on ELLIPSE. |
| Yoshida (2025) | Closest direct study: detailed, simplified and absent rubric conditions on TOEFL11; mixed benefits of detail. | Motivates a directional but uncertain hypothesis. Our analytic labels and wrong-descriptor control distinguish information presence from alignment more directly. |
| Anghel et al. (2026) | Rubric sensitivity under changed criterion weights; evaluates adaptation and fidelity, not simply total score shifts. | Here weights are unchanged. We deliberately misassign entire criterion descriptor blocks to test association with human analytic agreement. |
| Harada et al. | Reflect-and-Revise adapts rubric wording using labeled training errors and evaluates optimized candidates. | Our study fixes expert descriptors and uses no supervised rubric optimization, training or test-guided prompt selection. |
| Johnson & Zhang (2024) | Responsible zero-shot scoring; agreement, severity, score dispersion, fairness and limitations. | Guides analysis of signed and absolute error, score compression, quote support, and use limitations; not a rubric ablation. |
| Huang et al. (2026) | Distinguishes representation, separability and causal specificity of rubric control in model activations. | Our black-box behavioral study measures agreement changes, not internal causal representations. No activation steering or reproduction of that experiment. |

## Gap addressed
Across these eight reviewed studies, rubric detail, trait-aware prompting, rubric sensitivity, refinement, responsible grading, and internal rubric representations are examined, but the review does not establish whether correctly aligned expert descriptors provide additional agreement with **individual human-rated analytic criteria on ELLIPSE** compared with both absent descriptors and deliberately mismatched descriptors under a controlled paired prompt design.

A full-versus-names comparison tests the usefulness of adding rubric information (including its length); a full-versus-shuffled comparison holds the descriptor inventory and score ordering substantially constant while manipulating its semantic assignment. The second contrast is a negative control, not a test of an actually usable scoring rubric. Results may be positive, null, negative or mixed. This is a bounded gap in the reviewed literature, not a claim that no prior study ever performed such a comparison.

## How the literature shapes design
- Human scores are a fallible expert reference, not exact proficiency truth. Keep the six scales separate and avoid substituting holistic scores.
- Fix wording, model configuration, score scale, output schema, input, and sampling across conditions within each model.
- Evaluate QWK and MAE with paired uncertainty and human agreement context; do not choose promising conditions after seeing held-out results.
- Examine score level and criterion-specific errors, mean signed error, dispersion, evidence authenticity and relevance.
- Limit conclusions to retained ELLIPSE essays, models, prompts, one shuffled assignment and tested compute configurations.

## References (as recorded in the supplied review)
1. Crossley, S. A., et al. (2023). Measuring second language proficiency using the English Language Learner Insight, Proficiency and Skills Evaluation (ELLIPSE) Corpus. *International Journal of Learner Corpus Research*, 9(2), 248–269. https://github.com/scrosseye/ELLIPSE-Corpus
2. Misgna, H., On, B.-W., Lee, I., & Choi, G. S. (2025). A survey on deep learning-based automated essay scoring and feedback generation. *Artificial Intelligence Review*, 58, 36. https://doi.org/10.1007/s10462-024-11017-5
3. Lee, S., Cai, Y., Meng, D., Wang, Z., & Wu, Y. (2024). Unleashing Large Language Models’ Proficiency in Zero-shot Essay Scoring. *Findings of EMNLP*, 181–198. https://aclanthology.org/2024.findings-emnlp.10/
4. Yoshida, L. (2025). Do We Need a Detailed Rubric for Automated Essay Scoring using Large Language Models? https://arxiv.org/abs/2505.01035v1
5. Anghel, C., et al. (2026). RubricAdapt-LLM: Measuring Criterion-Level Adaptation and Score Shifts Under Alternative Grading Rubrics. *Informatics*, 13, 149. https://doi.org/10.3390/informatics13090149
6. Harada, K., Yoshida, L., Kojima, T., Iwasawa, Y., & Matsuo, Y. Automated Refinement of Essay Scoring Rubrics for Language Models via Reflect-and-Revise. Supplied PDF; venue/date not established in the review. Verify bibliographic metadata before the report.
7. Johnson, M., & Zhang, M. (2024). Examining the responsible use of zero-shot AI approaches to scoring essays. *Scientific Reports*, 14, 30064. https://doi.org/10.1038/s41598-024-79208-2
8. Huang, C., Wang, P.-Y. A., & Hsieh, S.-K. (2026). Inside the Scorer: Mechanistic Evidence on Rubric Control in LLM-Based Automated Essay Scoring from 25 Base Models. https://arxiv.org/abs/2610.25724v1

The reference identities above were read from the existing review; verify publication metadata and any numerical claims against original papers before the final report.
