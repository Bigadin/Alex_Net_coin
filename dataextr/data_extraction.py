import csv
import numpy as np


def get_classes(csv_file):
    arr = np.zeros(0)
    with open(csv_file ) as csvf:
        file = csv.reader(csvf)
        next(file)
        for l in file:
            arr = np.append(arr, l[1])
            
    
    return arr
            
