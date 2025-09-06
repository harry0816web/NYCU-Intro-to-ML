# MNIST Digit Classification - Data Leakage Prevention

## What is Data Leakage?

Data leakage occurs when information from the test set (or validation set) inadvertently influences the training process, leading to overly optimistic performance estimates. This is one of the most critical issues in machine learning that can make models appear to perform much better than they actually do in real-world scenarios.


## How We Avoided Data Leakage

### 1. Proper Dataset Splitting Strategy

Our `dataset_loader.py` implements a **proportion split**  that ensures:
- Each digit class (0-9) is proportionally represented in all splits
- No sample appears in multiple splits
- The split is done at the individual sample level, not at the folder level

```python
# 70% training, 15% validation, 15% test split per class
training_len = int(sample_len * 0.7)
validation_len = int(sample_len * 0.15)
test_len = sample_len - training_len - validation_len
```

### 2. Data Leakage Detection

The `check_data_leakage.py` script performs comprehensive checks to ensure:
- No sample appears in both training and validation sets
- No sample appears in both training and test sets  
- No sample appears in both validation and test sets

```python
# Cross-check all splits for duplicate samples
for line in train_list:
    if line in val_list or line in test_list:
        data_leakage.append(line)
```

### 3. Verification Results

Output result : **No data leakage** - The verification script confirms that all samples are properly isolated between splits.

