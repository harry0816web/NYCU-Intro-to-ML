# how to search keyword in txt file in python

# search keyword in txt file
with open('train_list.txt', 'r') as f:
    train_list = f.readlines()

with open('val_list.txt', 'r') as f:
    val_list = f.readlines()

with open('test_list.txt', 'r') as f:
    test_list = f.readlines()

data_leakage = []

# check data leakage in train_list
for line in train_list:
    if line in val_list or line in test_list:
        data_leakage.append(line)

for line in val_list:
    if line in train_list or line in test_list:
        data_leakage.append(line)

for line in test_list:
    if line in train_list or line in val_list:
        data_leakage.append(line)

if len(data_leakage):
    print(f'Data leakage: {len(data_leakage)}')
    print(data_leakage)
else:
    print('No data leakage')