import torch.nn as nn
import torchvision.models as models

def get_model():

    # Load pretrained ResNet18
    model = models.resnet18(pretrained=True)

    # Change final layer for 2 classes
    model.fc = nn.Linear(model.fc.in_features, 2)

    return model
