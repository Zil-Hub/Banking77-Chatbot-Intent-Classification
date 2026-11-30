# BANKING77 Reproducibility Snapshot

This is an attributed mirror of the BANKING77 dataset released by PolyAI and the authors of Casanueva et al. (2020), Efficient Intent Detection with Dual Sentence Encoders.

Original authors: Iñigo Casanueva, Tadas Temčinas, Daniela Gerz, Matthew Henderson and Ivan Vulić.
Paper: https://arxiv.org/abs/2003.04807
Source repository: https://github.com/PolyAI-LDN/task-specific-datasets
Pinned source commit: 9d081458ff52e53cf7e848f414e6e9344e4e6696
Source directory: banking_data
Data licence: Creative Commons Attribution 4.0 International (CC BY 4.0), included in LICENSE.txt.

The source has 10,003 training examples, 3,080 test examples and 77 labelled banking-query intents. CSV columns are text and category. The official test set must not be used to tune model parameters or decision thresholds.

Preparation changes: filenames receive a banking77_ prefix, line endings are normalised to LF, and a final newline is present. No query text, intent label, row order or official train/test allocation was intentionally changed. The source README is retained as UPSTREAM_README.md.

Snapshot prepared by A Haque (zaid) for reproducible offline evaluation. Original data ownership and credit remain with PolyAI and the cited authors. This mirror does not claim a new dataset, bank partnership, financial authorisation capability or production validation.
