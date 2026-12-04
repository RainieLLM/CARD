# CARD

## Cluster-level Adaptation with Reward-guided Decoding for Personalized Text Generation

[![Paper](https://img.shields.io/badge/Paper-arXiv-b31b1b.svg)](https://arxiv.org/abs/2601.06352)
[![Venue](https://img.shields.io/badge/EMNLP%202026-Findings-4c72b0.svg)](https://arxiv.org/abs/2601.06352)
[![Code](https://img.shields.io/badge/Code-Legacy%20snapshot-blue.svg)](legacy/pllm2-full-dump/README.md)

**Yutong Song, Jiang Wu, Weijia Zhang, Chengze Shen, Shaofan Yuan, Weitao Lu, Jian Wang, Yu Wang, Nikil Dutt, and Amir M. Rahmani**

This is the official repository for **CARD**, a hierarchical framework for scalable personalized text generation. CARD first groups users by shared writing patterns and learns cluster-level LoRA adapters. It then captures individual preferences with lightweight user vectors learned from implicit preference pairs and applies them only during reward-guided decoding, keeping the base model frozen.

![CARD framework](framework.png)

*CARD progressively refines personalization through user clustering, group-level PEFT, implicit preference learning, and reward-guided decoding.*

## Highlights

- **Cluster-level adaptation:** shares LoRA adapters among users with similar stylistic patterns for better scalability and low-resource generalization.
- **Implicit preference learning:** contrasts user-authored responses with cluster-level generations without requiring manual preference annotations.
- **Lightweight user modeling:** learns compact user vectors instead of maintaining a separate fine-tuned model for every user.
- **Reward-guided decoding:** injects user-specific low-rank logit corrections at inference time while keeping the base model frozen.

Experiments on the LaMP and LongLaMP benchmarks show competitive or superior generation quality with substantially improved efficiency and deployment scalability.

## Case Study

![CARD case study](case-study.png)

*On LaMP-7 tweet paraphrasing, CARD preserves both the query semantics and distinctive user-history cues, including punctuation and informal phrasing.*

## Release Status

The [legacy implementation snapshot](legacy/pllm2-full-dump/README.md) now contains the training and inference scripts, source backups, documentation, and training logs from `hulehule/pllm2-full-dump`, with a checksum manifest. The snapshot preserves the original layout and behavior; its guide describes artifact paths, dependency limitations, and missing mappings.

Model weights, LoRA adapters, checkpoints, training state, and experiment data remain on [Hugging Face](https://huggingface.co/hulehule/pllm2-full-dump), where access is required. The camera-ready implementation and complete reproduction package are still being prepared.

## Citation

```bibtex
@inproceedings{song2026card,
  title     = {{CARD}: Cluster-level Adaptation with Reward-guided Decoding for Personalized Text Generation},
  author    = {Song, Yutong and Wu, Jiang and Zhang, Weijia and Shen, Chengze and Yuan, Shaofan and Lu, Weitao and Wang, Jian and Wang, Yu and Dutt, Nikil and Rahmani, Amir M.},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2026},
  year      = {2026}
}
```

