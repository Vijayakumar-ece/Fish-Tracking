import os
import torch
import torch.serialization
import functools


os.environ['TORCH_USE_WEIGHTS_ONLY_LOAD'] = '0'
original_load = torch.load

def patched_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return original_load(*args, **kwargs)

torch.load = patched_load
torch.serialization.load = patched_load

from ultralytics import YOLO

def train_fish():
    print("Model load aagudhu, konjam porunga...")
    model = YOLO('yolov8n.pt') 

    print("Training aarambikkudhu! Accuracy-ah improve panna parameters add panniruken.")
    
    
    model.train(
        data='data.yaml',
        epochs=150,
        imgsz=640,
        batch=8,
        mosaic=1.0,      
        degrees=15.0,     
        flipud=0.5,      
        fliplr=0.5,      
        scale=0.5,       
        patience=30,     
        lr0=0.001,       
        device='cpu'
    )

if __name__ == '__main__':
    train_fish()