from dataextr.dataLoader import DataLoader
from dataextr.data_extraction import get_classes

from cnn.net import Net
from cnn.train import Trainer
import torch
if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    datal = DataLoader('dataset/kaggle/train.csv','dataset/kaggle', get_classes('dataset/kaggle/train.csv'))
    datal.separate_train_val()
    datal.generate_loaders()

    net = Net().to(device)
    trainer = Trainer(net,datal.trainLoader,datal.valLoader,device,datal.classes)
    trainer.train()
    
