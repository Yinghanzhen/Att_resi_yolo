from ultralytics import YOLO
import os
train_dir = r"D:\Project\ultralytics-main\runs\detect\train14/"

# 训练开始时间：args.yaml 的创建时间
start_time = os.path.getctime(os.path.join(train_dir, "args.yaml"))

# 训练结束时间：results.csv 的最后修改时间（最后一次写入）
end_time = os.path.getmtime(os.path.join(train_dir, "results.csv"))

duration_seconds = end_time - start_time
hours = duration_seconds // 3600
minutes = (duration_seconds % 3600) // 60

print(f"总训练时长: {int(hours)}小时 {int(minutes)}分钟")
print(f"（约 {duration_seconds/3600:.2f} 小时）")