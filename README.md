# Classification de pieces de monnaie - CNN (AlexNet)

Projet de classification d'images de pieces de monnaie (315 classes) avec un CNN inspire d'AlexNet.

## Structure du projet

```
TPCNN/
├── cnn/
│   ├── net.py          # Architecture du reseau (AlexNet)
│   ├── train.py        # Boucle d'entrainement
│   └── infer.py        # Inference sur le jeu de test
├── dataextr/
│   ├── Kaggledataset.py   # Dataset custom (KaggleData, KaggleTestData)
│   ├── dataLoader.py      # Gestion des DataLoaders
│   └── data_extraction.py # Extraction des classes depuis le CSV
├── dataset/kaggle/
│   ├── train/          # Images d'entrainement
│   ├── test/           # Images de test
│   ├── train.csv       # Labels (Id, Class)
│   └── test.csv        # Ids a predire
├── rapport/            # Rapport LaTeX
├── main.py             # Entrainement
├── infer_test.py       # Inference et ecriture des predictions
└── visu.py             # Visualisation des courbes de loss
```

## Utilisation

### Entrainement
```bash
cd TPCNN
python main.py
```

### Inference
```bash
python infer_test.py
```

### Visualisation des courbes
```bash
python visu.py
```

## Resultats

| Optimiseur | LR    | Epochs | Dropout | Accuracy |
|------------|-------|--------|---------|----------|
| SGD        | 0.01  | 30     | Oui     | 73.48%   |
| SGD        | 0.01  | 30     | Non     | 68.02%   |
| Adam       | 0.001 | 60     | Oui     | 57.57%   |
| Adam       | 0.001 | 30     | Oui     | 51.17%   |
| SGD        | 0.001 | 120    | Oui     | 69.89%   |
