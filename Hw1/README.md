# MNIST Digit Classification - Data Leakage Prevention

## What is Data Leakage?

Data leakage occurs when information from the test set (or validation set) inadvertently influences the training process, leading to overly optimistic performance estimates. This is one of the most critical issues in machine learning that can make models appear to perform much better than they actually do in real-world scenarios.


## How We Avoided Data Leakage

### 1. Proper Dataset Splitting Strategy

Our `dataset_loader.py` implements a **randomized dataset split**  that ensures:
- Each digit class (0-9) is proportionally represented in all splits
- No sample appears in multiple splits
- The split is done at the individual sample level, not at the folder level

For each class, we first randomly shuffled them:
```python
images = [os.path.join(folder, f) for f in os.listdir(os.path.join(dataset_path, folder)) if f.endswith('.png')]
        random.shuffle(images)
```

Later on, we simply moved the images in the class into the training set, validation set, and testing set in order, which is equivalent to splitting the original dataset.
```python
# 70% training, 15% validation, 15% test split per class
training_len = int(sample_len * 0.7)
validation_len = int(sample_len * 0.15)
test_len = sample_len - training_len - validation_len
splits['train'].extend([(img, label_num) for img in images[:training_len]])
splits['val'].extend([(img, label_num) for img in images[training_len:training_len+validation_len]])
splits['test'].extend([(img, label_num) for img in images[training_len+validation_len:]])
```

This action is performed on all classes.

### 2. Data Leakage Detection

The `check_data_leakage.py` script performs comprehensive checks to ensure:
- No sample appears in both training and validation sets
- No sample appears in both training and test sets  
- No sample appears in both validation and test sets

To achieve faster performance, we used the data structure ``defaultdict(set)`` to accelerate membership checks and efficiently track which set the samples belong to.
We first go through all the images in the three splits and record the set they belong to. After the process, if we found that there are images that belong to more than one set, then data leakage would be detected. Thanks to ``defaultdict()``, the overall time complexity of this whole recording process is O(N), where N is the total number of samples, since each sample is processed exactly once using efficient hash-based lookups.

### 3. Verification Results

Output result : **No data leakage detected.** - The verification script confirms that all samples are properly isolated between splits.

