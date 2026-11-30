from ultralytics1 import YOLO

if __name__ == '__main__':
    # 加载模型
    model = YOLO(r"D:\Project\ultralytics-main\runs\detect\train14\weights\best.pt")

    # 对单张图片进行预测
    results = model(source=r"D:\Project\ultralytics-main\data\images\test\DSC_8724.jpg", save=True, conf=0.25)

    # 打印检测结果
    for r in results:
        boxes = r.boxes
        if boxes is not None:
            print(f"检测到 {len(boxes)} 个目标")
            print(boxes.data)