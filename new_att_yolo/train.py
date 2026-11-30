# train.py
import os
import sys
import matplotlib.pyplot as plt

#sys.path.insert(0, r'C:\Users\ying\'han\'zhen\Desktop\ultralytics-main')

from ultralytics import YOLO
if __name__ == '__main__':

    model = YOLO(r"new_att_yolo/yolo26_att_best.yaml")
    model.train(
        data=r"D:\Project\ultralytics-main\ultralytics\cfg\datasets\fish.yaml",
        batch=4,
        epochs=200,
        imgsz=640,
        workers=4,
        device=0,
        amp=False,
        hsv_h=0.014,
        hsv_s = 0.645,
        hsv_v = 0.4,
        fliplr = 0.5,
        scale = 0.6,
        translate = 0.1,
        mosaic = 1.0,
        weight_decay=0.0005,
        dropout=0.1,
        optimizer='MuSGD',
        pretrained="yolo26n.pt",
    )
# model = YOLO("runs/detect/train5/weights/best.pt")
#
# # 打印模型详细信息，这会在终端输出模型的层结构、参数量、GFLOPs等
# model.info()