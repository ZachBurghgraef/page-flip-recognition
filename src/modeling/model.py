import torch
import torch.nn as nn
import torch.nn.functional as F


# expecting image size of 512, 512
class FirstNet(nn.Module):
    def __init__(self):
        super(FirstNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        
        self.conv2 = nn.Conv2d(32, 64, 3, 1)

        self.dropout1 = nn.Dropout2d(0.25)
        self.dropout2 = nn.Dropout(0.5)

        self.adaptive_pool = nn.AdaptiveAvgPool2d((254, 254))

        self.fc1 = nn.Linear(64 * 254 * 254, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        # input of 32, 1, 512, 512
        x = F.relu(self.conv1(x)) # transform to size of 32, 32, 510, 510
        x = F.relu(self.conv2(x)) # transform to size of 32, 64, 508, 508

        x = self.adaptive_pool(x) # transform to size of 32, 64, 254, 254

        x = self.dropout1(x)
        x = torch.flatten(x, 1)

        x = self.fc1(x)
        x = F.relu(x)

        x = self.dropout2(x)
        x = self.fc2(x)

        output = torch.sigmoid(x)
        return output
    
if __name__ == '__main__':
    # Equates to one random 28x28 image
    my_nn = FirstNet()
    print(my_nn)