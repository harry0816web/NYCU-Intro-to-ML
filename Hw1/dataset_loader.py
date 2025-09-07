# A dataset spliter script, with leakage detection
import os
import random
from collections import defaultdict

dataset_path = 'MNIST'
splits = {'train': [], 'val': [], 'test': []}

def split(splits):
    total_sample_count = 0
    label_num = 0
    
    for folder in os.listdir(dataset_path):
        # get the total number of samples in this current folder
        sample_len = len(os.listdir(os.path.join(dataset_path, folder)))
        total_sample_count += sample_len
        
        # and obtain the expected count for the 3 sets
        training_len = int(sample_len * 0.7)
        validation_len = int(sample_len * 0.15)
        test_len = sample_len - training_len - validation_len # not used actually

        # split them randomly!
        images = [os.path.join(folder, f) for f in os.listdir(os.path.join(dataset_path, folder)) if f.endswith('.png')]
        random.shuffle(images)
        
        splits['train'].extend([(img, label_num) for img in images[:training_len]])
        splits['val'].extend([(img, label_num) for img in images[training_len:training_len+validation_len]])
        splits['test'].extend([(img, label_num) for img in images[training_len+validation_len:]])
        
        # increment
        label_num += 1

    # print number of samples in each split
    print(f"Training split: {len(splits['train'])}")
    print(f"Validation split: {len(splits['val'])}")
    print(f"Test split: {len(splits['test'])}")

def export():
    with open('train_list.txt', 'w') as f:
        for sample in splits['train']:
            f.write(f"{sample[0]} {sample[1]}\n")

    with open('val_list.txt', 'w') as f:
        for sample in splits['val']:
            f.write(f"{sample[0]} {sample[1]}\n")

    with open('test_list.txt', 'w') as f:
        for sample in splits['test']:
            f.write(f"{sample[0]} {sample[1]}\n")

def check_data_leakage(splits):
    all_samples = defaultdict(set)
    
    # for each set
    for settype, items in splits.items():
        # for each image in it
        for img_path, _ in items:
            # if this image is just seen for the first time
            if img_path not in all_samples:
                # record the set it belongs to
                all_samples[img_path] = {settype}
            else:
                # we've seen it before! it belongs to two sets (or more)
                all_samples[img_path].add(settype)

    leakage = [img for img, settypes in all_samples.items() if len(settypes) > 1]
    if leakage:
        print(f"Data leakage detected! {len(leakage)} samples appear in multiple splits.")
        for img in leakage:
            print(f"Leaked sample: {img} in splits {all_samples[img]}")
    else:
        print("No data leakage detected.")

def main():
    random.seed(114514)
    split(splits)
    export()
    check_data_leakage(splits)
    
if __name__ == "__main__":
    main()