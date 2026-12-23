# Deep learning workflow and architecture experiments

The actual assistant is a pretrained causal Llama-style **Transformer** with a LoRA adapter. It already contains neural-network layers, including attention, embeddings, normalization and MLPs. Replacing or mixing it with CNN/RNN layers would invalidate the pretrained architecture. This project instead implements two independent, small neural classifiers to learn from the same synthetic intent labels and report measurable comparison results.

| Model | Architecture | Task | Loss |
|---|---|---|---|
| Transformer + LoRA | Frozen SmolLM2, trainable low-rank attention projections | Generate assistant answers | Assistant-token next-token cross-entropy |
| CNN | Trainable token embedding, 1D convolutions of width 3 and 5, masked max pooling, linear layer | Classify behavioral intent | Weighted categorical cross-entropy |
| RNN | Trainable token embedding, GRU, final recurrent state, linear layer | Classify behavioral intent | Weighted categorical cross-entropy |

The CNN recognizes local token patterns and pools across time. The GRU consumes the input sequentially and maintains a recurrent state. Both start from random initialization and train with backpropagation/AdamW; their vocabulary is fitted to training prompts only. Padding is masked or packed. Validation macro-F1 chooses the checkpoint; the original test and additional golden set are held out. A majority-class comparison is included. The two intent baselines don't generate answers, are not trained into the Transformer, and must never be used as a production authorization or safety gate.

Run:
```bash
./run.sh baselines 15
./run.sh golden
```
The CNN and GRU results (parameters, training trajectory, validation accuracy, held-out accuracy and macro-F1, confusion matrix and majority baseline) are saved to `reports/baselines.json`. Model parameters and vocabulary are written in safetensors/JSON format. The golden generation results are stored in `reports/golden-evaluation.json`.

All model evaluations require actual completed runs. No numbers are fabricated. Because the available corpus is small, imbalanced, and synthetic, results are a demonstration of the deep-learning pipeline rather than conclusive evidence of generalization.
