import torch
from visualisation.plotutils import plotLoss

if __name__ == "__main__":
    checkpoint = torch.load("modelNN.pth")
    print(checkpoint.keys())
    trainloss = checkpoint["listLoss"]
    valLoss = checkpoint["valloss"]
    epochs = checkpoint["nb_epoch"]
    plotLoss(epochs,trainloss,valLoss)