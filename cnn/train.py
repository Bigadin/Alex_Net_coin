import torch.optim as optim
import torch.nn as nn
import torch
import time
class Trainer:
    def __init__(self,net, trainLoader, val_loader,device,classes):
        self.criterion = nn.CrossEntropyLoss() 
        self.optimizer = optim.SGD(net.parameters(), lr=0.01,momentum=0.9)
        self.nb_epoch = 21
        self.trainloader = trainLoader
        self.valloader = val_loader
        self.device = device
        self.net = net
        self.classes=classes
        
    def train(self):
        train_loss_list = [] # liste qui va contenir la valeur du loss a chaque epoch
        val_lost_list = []
        accuracy_list = []
        for epoch in range(self.nb_epoch):  # loop over the dataset multiple times
            t = time.time()
            running_loss = 0.0
            correct = 0.
            total = 0.
            nb_data = 0.
            for i, data in enumerate(self.trainloader, 0):
                # get the inputs; data is a list of [inputs, labels]
                inputs, labels = data
                inputs, labels = inputs.to(self.device), labels.to(self.device)

                # zero the parameter gradients
                self.optimizer.zero_grad()

                # forward + backward + optimize
                outputs = self.net(inputs)              # Forward
                loss = self.criterion(outputs, labels)
                loss.backward()                    # Backward
                self.optimizer.step()                   # optimize

                # print statistics
                running_loss += loss.item()

                nb_data += 1.
                
                #accuracy
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

            train_loss = running_loss / nb_data
            train_loss_list.append(train_loss)
            accuracy_list.append(correct / total)


            nb_val_data=0
            running_loss = 0.0
            self.net.eval()
            with torch.no_grad():
                for i, data in enumerate(self.valloader, 0):
                    images,labels = data
                    images, labels = images.to(self.device), labels.to(self.device)
                    outputs = self.net(images)
                    loss = self.criterion(outputs, labels)
                    running_loss += loss.item() 
                    nb_val_data+=1
            self.net.train()
            val_loss = running_loss / nb_val_data
            val_lost_list.append(val_loss)
            print(f"Epoch en {time.time()-t:.1f}s")

            
            print("Epoch ", epoch, "; train loss = ", train_loss, "; val loss = ",val_loss, "; accuracy = ", correct / total)

        torch.save({
                        'nb_epoch': self.nb_epoch,
                        'model' : self.net.state_dict(),
                        'listLoss': train_loss_list,
                        'valloss':val_lost_list,
                        'classes':self.classes,
                    }, "modelNN.pth")

        print('Finished Training and save the model as `modelNN.pth`')