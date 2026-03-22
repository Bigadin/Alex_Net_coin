import os
from PIL import Image
import pandas as pd

class KaggleData:
    def __init__(self,csv_file,image_dir, transform = None,test = False):
        self.df = pd.read_csv(csv_file)
        print(self.df.head())

        self.img_dir= image_dir
        self.transform = transform
        
        self.img_list = []
        self.label_list = []
        valid = []
        for idx in range(len(self.df)):
            img_base = os.path.join(self.img_dir, str(self.df.iloc[idx, 0]))
            for ext in ['.jpg', '.png', '.jpeg']:
                candidate = img_base + ext
                if os.path.exists(candidate):
                    try:
                        img = Image.open(candidate)
                        img.verify()
                        img = Image.open(candidate).convert('RGB')
                        if self.transform:
                            img = self.transform(img)
                        self.img_list.append(img)
                        valid.append(idx)
                        img_base = candidate
                    except Exception as e:
                        print(f"Image corrompue ignorée: {candidate} - {e}")
                    break
        self.df = self.df.iloc[valid].reset_index(drop=True)
        if (test == False) :    
            self.classes = sorted(self.df.iloc[:, 1].unique())
            self.class_index = {c : i for i,c  in enumerate(self.classes) }
            self.label_list = [self.class_index[self.df.iloc[i, 1]] for i in range(len(self.df))]
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self,idx):
            
        image = self.img_list[idx]
        label = self.label_list[idx]

        return image, label
            
            
class KaggleTestData:
    def __init__(self, csv_file, image_dir, transform=None):
        self.df = pd.read_csv(csv_file)
        self.img_dir = image_dir
        self.transform = transform
        
        self.img_list = []
        self.ids = []
        for idx in range(len(self.df)):
            img_base = os.path.join(self.img_dir, str(self.df.iloc[idx, 0]))
            for ext in ['.jpg', '.png', '.jpeg']:
                candidate = img_base + ext
                if os.path.exists(candidate):
                    try:
                        img = Image.open(candidate).convert('RGB')
                        if transform:
                            img = transform(img)
                        self.img_list.append(img)
                        self.ids.append(self.df.iloc[idx, 0])
                    except:
                        pass
                    break

    def __len__(self):
        return len(self.img_list)

    def __getitem__(self, idx):
        return self.img_list[idx]  # pas de label, juste l'image
