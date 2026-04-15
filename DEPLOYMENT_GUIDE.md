# GitHub Deployment Guide

**Repo Name**: `neural-causal-order`

## What's Included

- **README.md**: Comprehensive documentation
- **experiments/**: All Python experiment scripts
  - quantum_switch.py
  - causal_witness.py
  - causal_entropy.py
  - causal_entropy_eeg.py
  - causal_entropy_eeg_refined.py
  - compare_ce_transfer_entropy.py
  - motor_imagery_classification.py
  - improved_classification.py
  - multi_subject_classification.py
- **manuscript/**: Phase 0 manuscript draft
- **.gitignore**: Excludes large data files

## What's NOT Included (User Must Download Separately)

- **bcidataset/**: PhysioNet BCI Competition IV 2a dataset (566.9MB)
  - Download from: https://github.com/bregydoc/bcidatasetIV2a
  - Extract to: `bcidataset/bcidatasetIV2a-master/`

## Deployment Instructions

Since git is not installed on your system, follow these manual steps:

### Option 1: Use GitHub Web Interface

1. Go to https://github.com/new
2. Repository name: `neural-causal-order`
3. Description: `Quantum-inspired causal methods for neural data analysis`
4. Make it **Public**
5. Click "Create repository"
6. On the new repo page, click "uploading an existing file"
7. Drag and drop these folders:
   - `experiments/`
   - `manuscript/`
8. Drag and drop these files:
   - `README.md`
   - `.gitignore`
9. Click "Commit changes"

### Option 2: Install Git (Recommended for Future)

1. Download Git from: https://git-scm.com/download/win
2. Install with default settings
3. Restart terminal
4. Then run:

```bash
cd c:/Users/HomePC/Downloads/time/neural-causal-order
git init
git add .
git commit -m "Initial commit: Neural Causal Order research"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/neural-causal-order.git
git push -u origin main
```

## Files for User

- **Manuscript DOCX**: `c:/Users/HomePC/Downloads/time/manuscript/phase0_manuscript_draft.docx`
  - Ready for submission to Physical Review Letters / Nature Communications
