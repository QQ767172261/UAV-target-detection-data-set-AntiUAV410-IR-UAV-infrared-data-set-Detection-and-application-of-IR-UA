无人机目标检测数据集 反无人机红外数据集Anti-UAV410 IR无人机红外数据集的检测及应用 通过训练的红外检测数据集的权重建立深度学习无人机检测系统
@[toc]

![](https://i-blog.csdnimg.cn/direct/76e75f2ed0cd465fb6d9de3784720ca8.png)
使用YOLOv8训练一个基于无人机目标检测的数据集，包括反无人机红外数据集（Anti-UAV410 IR），从环境配置、数据准备、模型训练、推理实现等方面进行详细说明。以下是完整的步骤指南。

### 一、环境配置

#### 1. 安装CUDA驱动
确保计算机上安装了与你的NVIDIA GPU兼容的CUDA版本。你可以从[NVIDIA官网](https://developer.nvidia.com/cuda-downloads)下载并安装适合你操作系统的CUDA Toolkit。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/60cf6fd90c784ed5b913cb98c4e1ba7b.png)

#### 2. 安装Anaconda
访问[Anaconda官网](https://www.anaconda.com/products/distribution)，根据你的操作系统下载并安装Anaconda。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5c03d1b89f494c9dae6dcc227003a43c.png)
***数据集描述：***
yolo无人机目标检测数据集
反无人机红外数据集Anti-UAV410 IR
yolo格式 yolo 可直接训练的格式

训练集213995张 测试集94711张
#### 3. 创建Python虚拟环境
打开终端或命令提示符，创建一个新的Anaconda环境：

```bash
conda create -n drone_detection python=3.9
conda activate drone_detection
```

#### 4. 安装必要的依赖项
在激活的环境中安装必要的库：

```bash
pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu118
pip install ultralytics opencv-python matplotlib numpy
```

### 二、数据准备

假设你的数据集已经按照以下结构组织，并且每个图像都有一个对应的YOLO格式的标签文件（`.txt`）：

```
drone_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

创建一个描述数据集路径和类别的`.yaml`文件（例如`data.yaml`）：

```yaml
train: ./drone_dataset/images/train
val: ./drone_dataset/images/val
test: ./drone_dataset/images/test

nc: 1  # 假设只有一类目标：无人机
names: ['drone']  # 类别名称
```

### 三、使用YOLOv8进行训练、推理

#### 训练代码

首先，下载官方预训练模型（YOLOv8s）：

```bash
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8s.pt
```

然后，开始训练：

```python
from ultralytics import YOLO

# 加载预训练模型
model = YOLO('yolov8s.pt')

# 开始训练
results = model.train(data='path/to/data.yaml', epochs=100, imgsz=640)
```

或者直接通过命令行执行：

```bash
yolo train data=path/to/data.yaml model=yolov8s.pt epochs=100 imgsz=640 batch=16 device=0
```

#### 推理代码

加载训练好的模型进行预测：

```python
from ultralytics import YOLO
import cv2

# 加载训练好的模型
model = YOLO('runs/detect/train/weights/best.pt')

def detect_drone(image_path, model):
    # 使用模型进行预测
    results = model.predict(source=image_path, conf=0.25)  # 可调整置信度阈值
    
    # 获取原始图像并绘制检测框
    for result in results:
        annotated_img = result.plot()  # 自动绘制边界框和标签
        annotated_img = cv2.cvtColor(annotated_img, cv2.COLOR_RGB2BGR)  # 转换颜色空间
        return annotated_img

# 示例调用并显示图像
result_image = detect_drone('test_images/drone.jpg', model)
cv2.imshow('Drone Detection Result', result_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
```

#### 评估代码

在验证集上评估模型性能：

```python
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('runs/detect/train/weights/best.pt')

# 在验证集上评估模型性能
metrics = model.val(data='path/to/data.yaml')

print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)
print("Precision:", metrics.box.precision)
print("Recall:", metrics.box.recall)
```

你已经训练好了 YOLOv8 的无人机检测模型权重（如 `best.pt`），现在你希望 **根据这些权重构建一个完整的无人机目标检测系统**，包括：

- 实时检测（摄像头、视频、RTSP流）
- 图像/视频批量检测
- 检测结果可视化（画框、标签、置信度）
- 检测结果保存（图像、视频、JSON）
- 可能的部署方案（Web、API、边缘设备等）

---

## ✅ 一、项目结构建议

```
drone_detection_system/
├── weights/
│   └── best.pt         # 你训练好的YOLOv8权重文件
├── detect.py           # 主检测脚本
├── utils/
│   └── plotting.py     # 可视化辅助函数
├── input/
│   └── test.mp4        # 输入视频/图像
├── output/
│   └── result.mp4      # 输出结果
├── config/
│   └── data.yaml       # 数据集配置文件
└── requirements.txt    # 依赖库
```

---

## 🧰 二、环境依赖

```bash
pip install ultralytics opencv-python numpy matplotlib
```

---

## 🚀 三、核心功能实现

### 1. 加载模型（detect.py）

```python
from ultralytics import YOLO

# 加载本地训练好的模型
model = YOLO('weights/best.pt')
```

---

### 2. 图像检测函数

```python
import cv2

def detect_image(image_path, model, save_path=None):
    results = model(image_path)
    for r in results:
        im_array = r.plot()  # 绘制边界框和标签
        im = cv2.cvtColor(im_array, cv2.COLOR_RGB2BGR)  # 转为BGR用于OpenCV显示
        if save_path:
            cv2.imwrite(save_path, im)
        cv2.imshow("Detection", im)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
```

---

### 3. 视频检测函数（支持摄像头、视频文件、RTSP）

```python
def detect_video(video_source, model, save_path=None):
    cap = cv2.VideoCapture(video_source)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(save_path, fourcc, fps, (w, h)) if save_path else None

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)
        for r in results:
            annotated_frame = r.plot()
            annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR)

            if out:
                out.write(annotated_frame)
            cv2.imshow('Drone Detection', annotated_frame)
            if cv2.waitKey(1) == 27:  # 按 ESC 退出
                break

    cap.release()
    if out:
        out.release()
    cv2.destroyAllWindows()
```

---

### 4. 使用示例

```python
if __name__ == '__main__':
    model = YOLO('weights/best.pt')

    # 图像检测
    detect_image('input/test.jpg', model, 'output/result.jpg')

    # 视频检测
    detect_video('input/test.mp4', model, 'output/result.mp4')

    # 实时摄像头检测
    detect_video(0, model, None)  # 0 表示默认摄像头

    # RTSP 流检测
    detect_video('rtsp://admin:password@192.168.1.64:554', model, None)
```

---

## 📦 四、结果输出与保存

你可以将检测结果保存为：

- 图像文件（如 `result.jpg`）
- 视频文件（如 `result.mp4`）
- JSON 格式（用于后续分析或系统集成）

### 保存检测结果为 JSON（示例）

```python
import json

def save_detection_json(results, filename):
    detection_list = []
    for r in results:
        for box in r.boxes:
            cls = int(box.cls)
            conf = float(box.conf)
            xyxy = box.xyxy.tolist()
            detection_list.append({
                "class_id": cls,
                "class_name": model.names[cls],
                "confidence": conf,
                "bbox": xyxy
            })
    with open(filename, 'w') as f:
        json.dump(detection_list, f, indent=4)
```

---


---

## 📦 六、部署方案建议

### 1. 本地桌面系统（Windows / Linux）

- 使用 PyQt / Tkinter 构建 GUI 界面
- 支持图像、视频、摄像头、RTSP 检测
- 支持结果保存与导出

### 2. Web 系统（Flask + YOLO）

- 使用 Flask 构建 Web 接口
- 前端上传图像/视频，后端返回检测结果
- 可用于远程无人机监控平台

### 3. 边缘设备部署（Jetson Nano / Xavier NX）

- 使用 TensorRT 加速推理
- 部署 `.engine` 模型文件
- 支持低功耗实时检测

### 4. Docker 容器化部署

```dockerfile
FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

CMD ["python", "detect.py"]
```

构建并运行：

```bash
docker build -t drone-detection .
docker run -it --rm --gpus all drone-detection
```

---

## ✅ 七、总结

| 功能 | 实现方式 |
|------|----------|
| 模型加载 | `YOLO('weights/best.pt')` |
| 图像检测 | `model.predict()` + OpenCV 绘图 |
| 视频检测 | `cv2.VideoCapture` + 循环推理 |
| 结果保存 | 图像、视频、JSON 格式 |
| 部署方式 | 本地、Web、Docker、嵌入式设备 |

---

## 📝 附：完整 detect.py 示例

```python
from ultralytics import YOLO
import cv2
import json

model = YOLO('weights/best.pt')

def detect_image(image_path, save_path=None):
    results = model(image_path)
    for r in results:
        im_array = r.plot()
        im = cv2.cvtColor(im_array, cv2.COLOR_RGB2BGR)
        if save_path:
            cv2.imwrite(save_path, im)
        cv2.imshow("Detection", im)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

def detect_video(video_source, save_path=None):
    cap = cv2.VideoCapture(video_source)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(save_path, fourcc, fps, (w, h)) if save_path else None

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)
        for r in results:
            annotated_frame = r.plot()
            annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR)
            if out:
                out.write(annotated_frame)
            cv2.imshow('Drone Detection', annotated_frame)
            if cv2.waitKey(1) == 27:
                break

    cap.release()
    if out:
        out.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    # detect_image('input/test.jpg', 'output/result.jpg')
    detect_video('input/test.mp4', 'output/result.mp4')
```

---


