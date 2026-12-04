import sys
import json
import os
import torch
import numpy
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
from torchvision import transforms, datasets

#from model import mobile_vit_xx_small as create_model
from model import Resnext


#33 + 0.9967948717948718
#33   0.992521

#33 3 0.9871 gai 0.9690

#42 0.9967
#42 0.9983
#636 42 + 0.9952830188679245     -0.9929
from pzx_gai import Resnext_gai


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    img_size = 128
    data_transform = {
                 "val": transforms.Compose([transforms.Grayscale(num_output_channels=3),
                                   transforms.Resize(int(img_size)),
                                   transforms.CenterCrop(img_size),
                                   transforms.ToTensor(),
                                   transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])}

    #image_path = 'E:/deeplearning/deep-learning-for-image-processing-master/data/'
    image_path = './636chuli42/'


    validate_dataset = datasets.ImageFolder(root=os.path.join(image_path, "val"),
                                            transform=data_transform["val"])

    batch_size = 6
    nw = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 8])  # number of workers
    val_num = len(validate_dataset)
    validate_loader = torch.utils.data.DataLoader(validate_dataset,
                                                  batch_size=batch_size, shuffle=False,
                                                  num_workers=nw)

    # read class_indict
    json_path = './class_indices.json'
    assert os.path.exists(json_path), "file: '{}' does not exist.".format(json_path)

    with open(json_path, "r") as f:
        class_indict = json.load(f)

    # create model
    model = Resnext_gai(num_classes=636).to(device)

    # load model weights
    weights_path = "./weights/best_model.pth"
    assert os.path.exists(weights_path), "file: '{}' does not exist.".format(weights_path)
    model.load_state_dict(torch.load(weights_path))

    model.eval()

    acc = 0.0  # accumulate accurate number / epoch
    pre_out = []
    pre_out_lable = []
    with torch.no_grad():
        val_bar = tqdm(validate_loader, file=sys.stdout)
        preds = []
        preds_01 = []
        for val_data in val_bar:
            val_images, val_labels = val_data
            outputs= model(val_images.to(device))  # eval model only have last output layer

            pre_out.append(outputs)
            pre_out_lable.append(val_labels)



            predict = torch.softmax(outputs, dim=0)
            predict_cla = torch.argmax(predict, dim=1)
            predict_print = predict.cpu().numpy()
            predict_print_1 = outputs.cpu().numpy()


            predict_print_01 = numpy.sum(predict_print)
            predict_print_temp = predict_print / predict_print_01
            preds_01.append(predict_print_temp)


            preds.append(predict_print_1)
            #print(predict_print)
            predict_y = torch.max(outputs, dim=1)[1]
            acc += torch.eq(predict_y, val_labels.to(device)).sum().item()

        #print(preds.__sizeof__())
        predictions = numpy.concatenate(preds, axis=0)
        predictions_01 = numpy.concatenate(preds_01, axis=0)

        numpy.save('./temp', predictions)
        numpy.save('./temp01', predictions_01)

    loss_E = torch.cat(pre_out,dim=0)
    loss_E_lable = torch.cat(pre_out_lable,dim=0)
    torch.save(loss_E, 'tensor.pt')
    torch.save(loss_E_lable, 'tensor_liable.pt')
    #loss_EER_tem = EER_loss.eer_loss(loss_E,loss_E_lable).to(device)

    val_accurate = acc / val_num
    print(val_accurate)
    #print("sum_loss_eer:" + str(sum_loss_eer))
    #print("sum_loss_eer:" + str(loss_EER_tem))

if __name__ == '__main__':
    main()
