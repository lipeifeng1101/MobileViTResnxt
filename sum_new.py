import torch
from torchvision.models import resnet18
from thop import profile
from pzx_gai import Resnext_gai
from torchvision.models import shufflenet_v2_x0_5

#model = resnet18()
net = Resnext_gai(num_classes=636)
input = torch.randn(1, 3, 128, 128)
flops, params = profile(net, inputs=(input, ))
params_= params / 1e6
flops_ = flops / 1e9
#flops = flops/1000000
print('flops:{}'.format(flops_))
print('params:{}'.format(params_))

print(16384/1000000)




