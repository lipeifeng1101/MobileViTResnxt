import torch
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2
import matplotlib.pyplot as plt

# 加载预训练模型
model = models.resnet18(pretrained=True)
model.eval()

# 定义一个函数来获取模型的特征图和梯度
def get_features_and_gradients(model, x, layer_name):
    features = []
    gradients = []

    def hook_function(module, grad_in, grad_out):
        features.append(grad_out[0])
        gradients.append(grad_in[0])

    # 注册hook
    hook = getattr(model, layer_name).register_full_backward_hook(hook_function)

    # 前向传播
    output = model(x)
    pred = torch.argmax(output).item()

    # 反向传播
    model.zero_grad()
    output[0, pred].backward()

    # 移除hook
    hook.remove()

    return features[0], gradients[0]

# 图像预处理
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 加载图像
img = Image.open('path_to_your_image.jpg')
x = transform(img).unsqueeze(0)

# 选择要可视化的层
layer_name = 'layer4'

# 获取特征图和梯度
features, gradients = get_features_and_gradients(model, x, layer_name)

# 使用全局平均池化获取权重
weights = F.adaptive_avg_pool2d(gradients, (1, 1))

# 获取类激活映射
cam = torch.mul(features, weights).sum(dim=1, keepdim=True)
cam = F.relu(cam)
cam = cam.squeeze().detach().numpy()
cam = cv2.resize(cam, (224, 224))

# 可视化热力图
heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
heatmap = np.float32(heatmap) / 255
img = np.float32(img) / 255
superimposed_img = heatmap * 0.4 + img
plt.imshow(superimposed_img)
plt.show()
