from ultralytics import YOLO

if __name__ == '__main__':
    # YOLOv8 modelini yüklüyoruz
    model = YOLO("yolov8n.pt")

    # Eğitimi tam dosya yoluyla başlatıyoruz
    model.train(
        data=r"C:\Users\OZAN\Desktop\kralice_ari_ai\dataset\data.yaml", 
        epochs=60,
        imgsz=640,
        batch=8,
        workers=0,                               
        name="queen_bee_model"
    )