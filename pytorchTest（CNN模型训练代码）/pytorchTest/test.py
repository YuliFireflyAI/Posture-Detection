import os
import tqdm
import time

dataset = []
data_dir = "data\\train"
class_dirs = os.listdir(data_dir)
for class_dir in class_dirs:
    image_names = os.listdir(os.path.join(data_dir, class_dir))
    for image_name in image_names:
        dataset.append(
            [os.path.join(data_dir, class_dir, image_name),
             int(['back', 'front', 'head', 'left', 'normal', 'right'].index(class_dir))])

with tqdm.tqdm(dataset):
    for i in dataset:
        print(i[0], "------------", i[1])
        time.sleep(2)
print(dataset[0][0])
