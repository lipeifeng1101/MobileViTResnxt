
import torch
from ptflops import get_model_complexity_info

from pzx_gai import Resnext_gai
from model import Resnext
import timm




with torch.cuda.device(0):
  device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
  net = Resnext_gai(num_classes=636).cuda()
  flops, params = get_model_complexity_info(net, (3, 128, 128), as_strings=True, print_per_layer_stat=True, verbose=True)
  print('Flops:  ', flops)
  print('Params: ', params)
