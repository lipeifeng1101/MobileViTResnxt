
# -*-coding:utf-8-*-

import numpy as np
import matplotlib.pyplot as plt
from itertools import cycle

import torch
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from sklearn.metrics import roc_curve, auc
from scipy import interp

import random

#0.0014559500817114843
#0.001572327044025702
#0.0015748031496062992
#0.0015735641227380543

def ten_to_np(logits):
    a = torch.softmax(logits, dim=1)
    '''outmap_min, _ = torch.min(logits, dim=1, keepdim=True)
    outmap_max, _ = torch.max(logits, dim=1, keepdim=True)
    #a = (logits - outmap_min) / (outmap_max - outmap_min)
    a = (logits - outmap_min) / (outmap_max - outmap_min)'''
    a = a.numpy()
    return a



def randomcolor():
    colorArr = ['1','2','3','4','5','6','7','8','9','A','B','C','D','E','F']
    color = ""
    for i in range(6):
        color += colorArr[random.randint(0,14)]
    return "#"+color


y_score_t = torch.load('1_636_4_2_tensor.pt').cpu()
y_score_t = ten_to_np(y_score_t)
y_label_t = torch.load('1_636_4_2_tensor_liable.pt').cpu().numpy()
y_label_tt = np.zeros((636*2,636))
for i in range(0,len(y_label_t)):
    y_label_tt[i][y_label_t[i]] = 1




y_score_t_1 = torch.load('1_312_3_3_tensor.pt').cpu()
y_score_t_1 = ten_to_np(y_score_t_1)
y_label_t_1 = torch.load('1_312_3_3_tensor_liable.pt').cpu().numpy()
y_label_tt_1 = np.zeros((312*3,312))
for i in range(0,len(y_label_t_1)):
    y_label_tt_1[i][y_label_t_1[i]] = 1


n_classes = 636

# 计算每一类的ROC
fpr = dict()
tpr = dict()
roc_auc = dict()
for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve(y_label_tt[:, i], y_score_t[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

n_classes_1 =312

fpr_1 = dict()
tpr_1 = dict()
roc_auc_1 = dict()
for i in range(n_classes_1):
    fpr_1[i], tpr_1[i], _1 = roc_curve(y_label_tt_1[:, i], y_score_t_1[:, i])
    roc_auc_1[i] = auc(fpr_1[i], tpr_1[i])




# micro（方法二）
fpr["micro"], tpr["micro"], a_ = roc_curve(y_label_tt.ravel(), y_score_t.ravel())
roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
fpr_m = fpr["micro"]


fpr_1["micro_1"], tpr_1["micro_1"], b_ = roc_curve(y_label_tt_1.ravel(), y_score_t_1.ravel())
roc_auc_1["micro_1"] = auc(fpr_1["micro_1"], tpr_1["micro_1"])
fpr_m_1 = fpr_1["micro_1"]




# macro（方法一）
# First aggregate all false positive rates
all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
# Then interpolate all ROC curves at this points
mean_tpr = np.zeros_like(all_fpr)
for i in range(n_classes):
    mean_tpr += interp(all_fpr, fpr[i], tpr[i])
# Finally average it and compute AUC
mean_tpr /= n_classes
fpr["macro"] = all_fpr
tpr["macro"] = mean_tpr
roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

eer_index_m = np.argmin(np.abs(fpr["micro"] - (1 - tpr["micro"])))
print(fpr_m[eer_index_m])
eer_1_1 = brentq(lambda x : 1. - x - interp1d(fpr["micro"], tpr["micro"])(x), 0., 1.)
print(eer_1_1)







eer_index = np.argmin(np.abs(fpr["macro"] - (1 - tpr["macro"])))
print(all_fpr[eer_index])
eer_1 = brentq(lambda x : 1. - x - interp1d(fpr["macro"], tpr["macro"])(x), 0., 1.)
print(eer_1)

#print(fpr["macro"])
#print(fpr["micro"])

# Plot all ROC curves
lw =2
plt.figure()
plt.plot(fpr["micro"], tpr["micro"],
         label='SDUMLA'
               ''.format(roc_auc["micro"]),
         color='deeppink', linestyle='solid', linewidth=1)

plt.plot(fpr_1["micro_1"], tpr_1["micro_1"],
         label='HKPU'
               ''.format(roc_auc_1["micro_1"]),
         color='navy', linestyle='solid', linewidth=1)

colors = cycle(['aqua', 'darkorange', 'cornflowerblue'])
'''for i, color in zip(range(n_classes), colors):
    plt.plot(fpr[i], tpr[i], color=randomcolor(), lw=lw,
             label='ROC curve of class {0} (area = {1:0.2f})'
                   ''.format(i, roc_auc[i]))'''
'''for i, color in zip(range(n_classes), colors):
    plt.plot(fpr[i], tpr[i], color=randomcolor(), lw=lw,
             label='ROC curve of class {0} (area = {1:0.2f})'
                   ''.format(i, roc_auc[i]))'''

plt.plot([0, 1], [0, 1], 'k--', lw=lw)
'''plt.xlim([0, 0.6])
plt.ylim([0.995, 1])'''

plt.xlim([0, 0.05])
plt.ylim([0.95, 1.0])

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
#plt.title('multi-calss ROC')
plt.legend(loc="lower right")
plt.show()
plt.savefig('savefig_example.jpg')

###################bing#######################
'''import numpy as np
import torch
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt
# 假设我们有一个312行，312列的张量
tensor = torch.load('tensor.pt').cpu()
outmap_min, _ = torch.min(tensor, dim=1, keepdim=True)
outmap_max, _ = torch.max(tensor, dim=1, keepdim=True)
a = (tensor - outmap_min) / (outmap_max - outmap_min)
# 我们选择第一个类别作为正类别
pos_label = 0
# 我们把第一列的值作为y_score
y_score = a[:, pos_label]
# 我们随机生成一些真实标签
#y_true = torch.load('tensor_liable.pt').numpy()
y_true = np.zeros(1908)
y_true[0] = 1
y_true[1] = 1
y_true[2] = 1
# 我们调用roc_curve函数
fpr, tpr, thresholds = roc_curve(y_true, y_score)
# 我们计算AUC
auc = roc_auc_score(y_true, y_score)
# 我们画出ROC曲线
plt.plot(fpr, tpr, label=f'ROC curve (AUC = {auc:.2f})')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend()
plt.show()
'''


'''

macro:宏平均（Macro-averaging）
把每个类别都当成二分类，分别计算出各个类别 对应的precision，recall, f1 , 然后求所有类别的precision，recall,f1的平均值，得到最终的precision recall f1. 这里假设所有分类都是一样的重要，所以 整体结果受小类别（数量比较少的target）的影响比较大。

micro:微平均（Micro-averaging）
把各个类别当成二分类，统计各自的混淆矩阵，然后统计加和 比例 得到一个最终的 混淆矩阵，再计算precision，recall，f1.

'''