# input: 1 folder ảnh -> output: folder ảnh các vùng text được cắt ra.
# thực hiện dự đoán với 1 ảnh, lặp qua từng ảnh trong folder.
# đọc doc để nhớ lại cách chạy inference với 1 ảnh.

from ultralytics import YOLO
import torch
from PIL import Image
import numpy as np
import cv2
import os
import glob
from tqdm import tqdm

# CUSTOM BEFORE RUN
input_dir_path = "dataset/imgs_card_cropped/cccd"
output_dir_path = "./dataset/textregions"
type_card = "cccd"

# Load a pretrained YOLO11n model
if type_card == "cc":
    model_path = "/home/tuanndq/ocr_cccd/yolo/runs/detect/train_cc_add_mrz/weights/best.pt"
elif type_card == "cccd":
    model_path = "/home/tuanndq/ocr_cccd/yolo/runs/detect/train_cccd_add_mrz/weights/best.pt"
model = YOLO(model=model_path)

def predict_one_image(model: YOLO, source):
    result = model.predict(
        source=source,
        save = False,
        project = output_dir_path,
        name = None
    )
    return result # List

def predict_batch_image(model: YOLO, path_img_dir: str):
    lst_img_path = glob.glob(path_img_dir+"/*.jpg")[:10] # List
    result = model.predict(
        source=lst_img_path,
        save = True,
        project = output_dir_path,
        name = None,
        batch = 5
    )
    return result

def crop_textregion_folder_img(model: YOLO, path_img_dir: str, output_dir: str):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    lst_img_path = glob.glob(path_img_dir+"/*.jpg")
    for i, path in tqdm(enumerate(lst_img_path)):
        img_array = cv2.imread(filename=path)
        res = predict_one_image(model=model,source=img_array) # List
        for re in res: # one loop
            xyxys = re.boxes.xyxy.cpu().numpy()
            for j, box in enumerate(xyxys):
                x_min, y_min, x_max, y_max = map(int, box)
                # Ensure coordinates are within bounds
                x_min = max(0, x_min)
                y_min = max(0, y_min)
                x_max = min(img_array.shape[1], x_max)
                y_max = min(img_array.shape[0], y_max)
                
                # Skip invalid regions
                if x_min >= x_max or y_min >= y_max:
                    continue
                    
                text_region = img_array[y_min:y_max, x_min:x_max]
                # Tạo tên file đầu ra
                output_filename = f"{type_card}_{i}_text_region_{j}.jpg"
                output_path = os.path.join(output_dir, output_filename)
                cv2.imwrite(output_path, text_region)


if __name__ == "__main__":
    # res = predict_one_image(model, img_path="/home/tuanndq/ocr_cccd/yolo/data/imgtest/309_1_VTM_20241128141016_872.jpg")
    # for re in res:
    #     print(re.boxes)

    # res = predict_batch_image(model, path_img_dir=input_dir_path)
    # for re in res:
    #     print("#####")
    #     print(re.boxes)
    crop_textregion_folder_img(
        model,
        path_img_dir=input_dir_path,
        output_dir=output_dir_path
    )