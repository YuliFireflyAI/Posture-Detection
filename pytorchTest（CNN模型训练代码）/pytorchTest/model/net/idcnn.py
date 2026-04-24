import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torch.nn.init as init
import torch


class IDCNN(nn.Module):
    def __init__(self, num_classes, dropout_rate=0):
        super(IDCNN, self).__init__()
        self.dropout_rate = dropout_rate
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 11, padding=0, stride=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            nn.Conv2d(64, 128, 3, padding=2, stride=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 128, 3, padding=1, stride=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        )
        # 自适应平均池化
        self.avgpool = nn.AdaptiveAvgPool2d((8, 8))

        self.classifier = nn.Sequential(
            nn.Linear(128 * 8 * 8, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes))

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

def IDCNN_multiclass(num_classes, pretrained=False, **kwargs):
    assert num_classes > 1
    model = IDCNN(6, **kwargs)

    model.classifier = nn.Sequential(
        nn.Linear(128 * 8 * 8, 1024),
        nn.ReLU(inplace=True),
        nn.Dropout(model.dropout_rate),
        nn.Linear(1024, 512),
        nn.ReLU(inplace=True),
        nn.Dropout(model.dropout_rate),
        nn.Linear(512, num_classes))
    # if pretrained:# Load state dicts!

    # pre_path = r''

    # model = model.cuda()
    # checkpoint = torch.load(pre_path)
    # model.load_state_dict({k.replace('model.', ''): v for k, v in checkpoint['state_dict'].items()}, strict=False)

    # print('使用预训练模型')

    return model
