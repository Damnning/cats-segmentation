import os
from pathlib import Path

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

from ultralytics import YOLO
from src.data.processing import DataProcessor
import psutil


def train():
    dataset_path = Path(__file__).parent.parent.parent / 'data'
    os.chdir(dataset_path)
    model_path = dataset_path.parent / 'models/yolo11n-seg.pt'
    processor = DataProcessor(dataset_path)
    processor.add_background_augmentations(dataset_path/'backgrounds', 10)

    ram = psutil.virtual_memory()
    print(f"Свободно RAM: {ram.available / 1024**3:.1f} GB из {ram.total / 1024**3:.1f} GB")
    print(f"Занято: {ram.percent}%")

    model = YOLO(model_path)
    # model.to('cuda')

    model.train(
        data=dataset_path/'data.yaml',
        epochs=300,
        imgsz=800,
        batch=16,
        verbose=True,
        device='cpu',

        augment=True,
        hsv_h=0.5,
        hsv_s=0.8,
        hsv_v=0.5,
        degrees=45,
        translate=0.5,
        scale=0.7,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.5,
        copy_paste=0.4,
        flipud=0.5,
        multi_scale=True,
        close_mosaic=20,

        lr0=0.001,
        patience=50,

        freeze=11
    )

def main():
    train()

if __name__ == "__main__":
    main()
