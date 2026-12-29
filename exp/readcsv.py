import pandas as pd
# 读取训练结果
df = pd.read_csv(r"D:\Project\ultralytics-main\new_att_yolo\runs\detect\train\results.csv")
# 1. Box Loss
print(f"\n【Box Loss - 边界框损失】")
print(f"  最小值: {df['train_yolo/box_loss'].min():.4f} (Epoch {df['train_yolo/box_loss'].idxmin()})")
print(f"  最终值: {df['train_yolo/box_loss'].iloc[-1]:.4f}")

# 2. Class Loss
print(f"\n【Class Loss - 分类损失】")
print(f"  最小值: {df['train_yolo/cls_loss'].min():.4f} (Epoch {df['train_yolo/cls_loss'].idxmin()})")
print(f"  最终值: {df['train_yolo/cls_loss'].iloc[-1]:.4f}")

# 3. DFL Loss (如果存在)
if 'train_yolo/dfl_loss' in df.columns:
    print(f"\n【DFL Loss - 分布焦点损失】")
    print(f"  最小值: {df['train_yolo/dfl_loss'].min():.4f} (Epoch {df['train_yolo/dfl_loss'].idxmin()})")
    print(f"  最终值: {df['train_yolo/dfl_loss'].iloc[-1]:.4f}")

# 4. mAP50
print(f"\n【mAP50 - 平均精度(IoU=0.5)】")
print(f"  最大值: {df['metrics/mAP50(B)'].max():.4f} (Epoch {df['metrics/mAP50(B)'].idxmax()})")
print(f"  最终值: {df['metrics/mAP50(B)'].iloc[-1]:.4f}")

# 5. mAP50-95
if 'metrics/mAP50-95(B)' in df.columns:
    print(f"\n【mAP50-95 - 平均精度(IoU=0.5-0.95)】")
    print(f"  最大值: {df['metrics/mAP50-95(B)'].max():.4f} (Epoch {df['metrics/mAP50-95(B)'].idxmax()})")
    print(f"  最终值: {df['metrics/mAP50-95(B)'].iloc[-1]:.4f}")

# 6. Precision (精确率)
if 'metrics/precision(B)' in df.columns:
    print(f"\n【Precision - 精确率】")
    print(f"  最大值: {df['metrics/precision(B)'].max():.4f} (Epoch {df['metrics/precision(B)'].idxmax()})")
    print(f"  最终值: {df['metrics/precision(B)'].iloc[-1]:.4f}")

# 7. Recall (召回率)
if 'metrics/recall(B)' in df.columns:
    print(f"\n【Recall - 召回率】")
    print(f"  最大值: {df['metrics/recall(B)'].max():.4f} (Epoch {df['metrics/recall(B)'].idxmax()})")
    print(f"  最终值: {df['metrics/recall(B)'].iloc[-1]:.4f}")

# 8. 验证集损失 (如果有)
if 'val/box_loss' in df.columns:
    print(f"\n【验证集 Box Loss】")
    print(f"  最小值: {df['val/box_loss'].min():.4f} (Epoch {df['val/box_loss'].idxmin()})")
    print(f"  最终值: {df['val/box_loss'].iloc[-1]:.4f}")

if 'val/cls_loss' in df.columns:
    print(f"\n【验证集 Class Loss】")
    print(f"  最小值: {df['val/cls_loss'].min():.4f} (Epoch {df['val/cls_loss'].idxmin()})")
    print(f"  最终值: {df['val/cls_loss'].iloc[-1]:.4f}")