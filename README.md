<div align="center">

# 🎓 Grievance Intent Classification

### *Fine-tuned DistilBERT Model for Student Grievance Classification*

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-4.30%2B-yellow.svg)](https://huggingface.co/transformers/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](http://makeapullrequest.com)

</div>

---

## 📖 Overview

This project implements a **fine-tuned DistilBERT model** for automatically classifying student grievances into **13 intent categories**. The model was trained on **1,526 real student grievance texts** from a university student portal.

### 🎯 Why This Matters

- **Automated Triage**: Automatically route grievances to the right department
- **Faster Response**: Reduce manual classification time
- **Scalable**: Handle thousands of grievances efficiently
- **Accurate**: 79%+ accuracy on real-world data

---

## 📊 Model Performance

| Metric | Validation | Test |
|--------|------------|------|
| **Accuracy** | **79.74%** | **77.78%** |
| **F1 Score** | **79.01%** | **78.04%** |
| **Macro F1** | — | **77.65%** |

<div align="center">

### Training Progress
