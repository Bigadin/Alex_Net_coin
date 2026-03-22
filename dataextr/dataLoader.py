import torch
import torchvision
from torchvision import transforms
import random
from torch.utils.data import random_split
from .data_extraction import get_classes
import matplotlib.pyplot as plt
from .Kaggledataset import KaggleData,KaggleTestData
class DataLoader:
    def __init__(self,data_csv,train_path,classes):
        self.path = train_path
        self.data_csv = data_csv
        self.trainLoader = None
        self.valLoader = None
        self.testLoader = None
        self.trainset = None
        self.valset = None
        self.testset = None
        self.classes = classes
        
    def separate_train_val(self):
        
        transform = transforms.Compose(
            [transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            transforms.Resize((227,227))
            ]
        )

        f_trainset = KaggleData(self.data_csv , self.path + '/train', transform=transform)

        total = len(f_trainset)
        val_size = int(0.2 * total)  # 20% pour validation
        train_size = total - val_size
        trainset, valset = random_split(f_trainset, [train_size, val_size])
        self.classes = f_trainset.classes
        self.trainset = trainset
        self.valset = valset
    
    def get_test_set(self):
        transform = transforms.Compose(
            [transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            transforms.Resize((227,227))
            ]

        )

        testset = KaggleTestData(self.data_csv , self.path + '/test', transform=transform)
        self.testset = testset
        

    def generate_loaders(self):
        self.get_test_set() #load le test set 
        trainloader = torch.utils.data.DataLoader(self.trainset, batch_size=64, shuffle=True, num_workers=0)
        valloader = torch.utils.data.DataLoader(self.valset,batch_size = 64, shuffle = True, num_workers= 0)
        testLoader = torch.utils.data.DataLoader(self.testset, batch_size = 64, shuffle = False, num_workers=0)
        self.trainLoader = trainloader
        self.valLoader = valloader
        self.testLoader = testLoader
        
        return {trainloader, valloader, testLoader}
    
    
    def get_random_train(self):
        dataiter = iter(self.trainLoader)
        images, labels = next(dataiter)

        # show images
        grid = torchvision.utils.make_grid(images).permute(1,2,0)
        grid = grid/2 +0.5
        plt.imshow(grid)
        plt.show()
        # print labels
        print(' '.join('%5s' % self.classes[labels[j]] for j in range(16)))
        
    
    def get_random_test(self,testload):
        dataiter = iter(testload)
        images = next(dataiter)

        # show images
        grid = torchvision.utils.make_grid(images).permute(1,2,0)
        grid = grid/2 +0.5
        plt.imshow(grid)
        plt.show()
        
        

        
        