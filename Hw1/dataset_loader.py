# read files in folder
import os

dataset_path = 'MNIST'
training_split = []
validation_split = []
test_split = []
total_samples = 0

label_num = 0
for folder in os.listdir(dataset_path):
    # get number of samples in folder
    sample_len = len(os.listdir(os.path.join(dataset_path, folder)))
    total_samples += sample_len
    training_len = int(sample_len * 0.7)
    validation_len = int(sample_len * 0.15)
    test_len = sample_len - training_len - validation_len

    sample_cnt = 0
    for file in os.listdir(os.path.join(dataset_path, folder)):
        sample_with_label = f'{folder}/{file} {label_num}'
        if sample_cnt < training_len:
            training_split.append(sample_with_label)
        elif sample_cnt < training_len + validation_len:
            validation_split.append(sample_with_label)
        else:
            test_split.append(sample_with_label)
        sample_cnt += 1
    label_num += 1

# print number of samples in each split
print(f'Total samples: {total_samples}')
print(f'Training split: {len(training_split)}')
print(f'Validation split: {len(validation_split)}')
print(f'Test split: {len(test_split)}')

with open('train_list.txt', 'w') as f:
    for sample in training_split:
        f.write(sample + '\n')

with open('val_list.txt', 'w') as f:
    for sample in validation_split:
        f.write(sample + '\n')

with open('test_list.txt', 'w') as f:
    for sample in test_split:
        f.write(sample + '\n')