from cnn.infer import Inferer
from dataextr.dataLoader import DataLoader
from dataextr.data_extraction import get_classes
import torch
if __name__ == "__main__":
    datal = DataLoader('dataset/kaggle/test.csv','dataset/kaggle', get_classes('dataset/kaggle/train.csv'))
    datal.get_test_set()
    testLoader = torch.utils.data.DataLoader(datal.testset, batch_size = 64, shuffle = False, num_workers=0)

    datal.get_random_test(testLoader)
    infer = Inferer(testLoader,'dataset/kaggle/test.csv',datal.classes)
    infer.infer()

