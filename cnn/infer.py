import torch
from cnn.net import Net
import pandas as pd
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class Inferer:
    def __init__(self,testLoader,csvTestFile,classIndex):
        self.testLoader = testLoader
        self.csvTestFile = csvTestFile
        self.classIndex = classIndex
        
    def infer(self):
        model = torch.load("modelNN.pth")
        net = Net().to(device)
        net.load_state_dict(model['model'])
        net.eval()
        
        #infer
        prediction = []
        with torch.no_grad():
            for image in self.testLoader:
                image = image.to(device)
                outputs = net(image)
                _,predicted = torch.max(outputs,1)
                prediction.extend(predicted.cpu().tolist())
        
        #write in csv
        csv = pd.read_csv(self.csvTestFile)
        classes = model['classes']
        csv['class']=[classes[p] for p in prediction]
        csv.to_csv(self.csvTestFile, index=False)
    