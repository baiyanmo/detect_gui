import argparse
import os
import time

import cv2
import numpy as np
import torch
import torch.nn as nn

try:
    from .plateNet import myNet_ocr
    from .alphabets import plate_chr
    from .LPRNet import build_lprnet
except ImportError:
    from plateNet import myNet_ocr
    from alphabets import plate_chr
    from LPRNet import build_lprnet

mode1_path=r"saved_model/best.pth"

image_path=r"images/tmp6FC6.png"

def cv_imread(path):   #读取中文路径的图片
    img=cv2.imdecode(np.fromfile(path,dtype=np.uint8),-1)
    return img

def allFilePath(rootPath,allFIleList):
    fileList = os.listdir(rootPath)
    for temp in fileList:
        if os.path.isfile(os.path.join(rootPath,temp)):
            allFIleList.append(os.path.join(rootPath,temp))
        else:
            allFilePath(os.path.join(rootPath,temp),allFIleList)
            
mean_value,std_value=(0.588,0.193)
def decodePlate(preds):
    pre=0
    newPreds=[]
    for i in range(len(preds)):
        if preds[i]!=0 and preds[i]!=pre:
            newPreds.append(preds[i])
        pre=preds[i]
    return newPreds

def image_processing(img,device,img_size):
    img_h,img_w= img_size
    img = cv2.resize(img, (img_w,img_h))
    # img = np.reshape(img, (48, 168, 3))

    # normalize
    img = img.astype(np.float32)
    img = (img / 255. - mean_value) / std_value
    img = img.transpose([2, 0, 1])
    img = torch.from_numpy(img)

    img = img.to(device)
    img = img.view(1, *img.size())
    return img

def get_plate_result(img,device,model,img_size):
    # img = cv2.imread(image_path)
    input = image_processing(img,device,img_size)
    preds = model(input)
    preds =preds.argmax(dim=2)
    # print(preds)
    preds=preds.view(-1).detach().cpu().numpy()
    newPreds=decodePlate(preds)
    plate=""
    for i in newPreds:
        plate+=plate_chr[int(i)]
    return plate

def init_model(device,model_path):
    check_point = torch.load(model_path,map_location=device)
    model_state=check_point['state_dict']
    cfg = check_point['cfg']
    model = myNet_ocr(num_classes=len(plate_chr),export=True,cfg=cfg)        #export  True 用来推理
    # model =build_lprnet(num_classes=len(plate_chr),export=True)
    model.load_state_dict(model_state)
    model.to(device)
    model.eval()
    return model


def detect_crop_images(crop_paths, model_path=mode1_path, img_h=48, img_w=168, device=None):
    """
    对传入的裁剪图片列表或目录进行车牌识别，返回识别到的车牌字符串列表。

    参数:
      crop_paths: 列表或字符串。如果是字符串且为目录，则会递归收集该目录下的图片。
      model_path: 模型文件路径。
      img_h, img_w: 输入尺寸。
      device: torch.device，若为 None 则使用 CPU。
    返回:
      list of (image_path, plate_str)
    """
    if device is None:
        device = torch.device("cpu")

    # 规范化输入为文件列表
    files = []
    if isinstance(crop_paths, (str,)):
        root = crop_paths
        if os.path.isdir(root):
            all_files = []
            allFilePath(root, all_files)
            files = [p for p in all_files if os.path.splitext(p)[1].lower() in ('.jpg', '.jpeg', '.png', '.bmp')]
        elif os.path.isfile(root):
            files = [root]
        else:
            return []
    elif isinstance(crop_paths, (list, tuple)):
        files = list(crop_paths)
    else:
        return []

    model = init_model(device, model_path)
    img_size = (img_h, img_w)
    results = []

    for fp in files:
        try:
            img = cv_imread(fp)
            if img is None:
                continue
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            if img.shape[-1] != 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            plate = get_plate_result(img, device, model, img_size)
            results.append((fp, plate))
        except Exception:
            continue

    return results
    
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default='saved_model/best.pth', help='model.pt path(s)')  
    # parser.add_argument('--image_path', type=str, default='images/tmp6FC6.png', help='source') 
    parser.add_argument('--image_path', type=str, default='crops_data/train', help='source') 
    # parser.add_argument('--image_path', type=str, default='/mnt/Gu/trainData/plate/new_git_train/val_verify', help='source') 
    parser.add_argument('--img_h', type=int, default=48, help='height') 
    parser.add_argument('--img_w',type=int,default=168,help='width')
    parser.add_argument('--LPRNet',action='store_true',help='use LPRNet')  #True代表使用LPRNet ,False代表用plateNet
    parser.add_argument('--acc',type=bool,default='True',help=' get accuracy')  #标记好的图片，计算准确率
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device =torch.device("cpu")
    opt = parser.parse_args()
    if not os.path.exists(opt.image_path):
        raise FileNotFoundError(f"Image path not found: {opt.image_path}")
    img_size = (opt.img_h,opt.img_w)
    model = init_model(device,opt.model_path)
    if os.path.isfile(opt.image_path):   #判断是单张图片还是目录
        right=0
        begin = time.time()
        img = cv_imread(opt.image_path)
        if img.shape[-1]!=3:
            img = cv2.cvtColor(img,cv2.COLOR_BGRA2BGR)
        plate=get_plate_result(img, device,model,img_size)
        print(plate)
    elif opt.acc:
        file_list=[]
        right=0
        allFilePath(opt.image_path,file_list)
        for pic_ in file_list:
            # try:
                pic_name = os.path.basename(pic_)
                img = cv_imread(pic_)
                if img.shape[-1]!=3:
                    img = cv2.cvtColor(img,cv2.COLOR_BGRA2BGR)
                plate=get_plate_result(img,device,model,img_size)
                plate_ori = os.path.basename(pic_).split('_')[0]
        # print(plate,"---",plate_ori)
                if(plate==plate_ori):

                    right+=1
                else:
                    print(plate_ori,"rec as ---> ",plate,pic_)
                    # print(plate,pic_name)
            # except:
            #         print("error")
        print("sum:%d ,right:%d , accuracy: %f"%(len(file_list),right,right/len(file_list)))
    else:
            file_list=[]
            allFilePath(opt.image_path,file_list)
            for pic_ in file_list:
                try:
                    pic_name = os.path.basename(pic_)
                    img = cv_imread(pic_)
                    if img.shape[-1]!=3:
                        img = cv2.cvtColor(img,cv2.COLOR_BGRA2BGR)
                    plate=get_plate_result(img,device,model)
                    print(plate,pic_name)
                except:
                    print("error")

                

