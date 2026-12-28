# USE VinternVL
import base64
from openai import OpenAI
from pprint import pprint
import time
from dotenv import load_dotenv
import os
import glob
from tqdm import tqdm
import random
import re
from PIL import Image, ImageOps
import io

env_file = find_dotenv()
load_dotenv(env_file)

# Initialize the OpenAI client
client = OpenAI(api_key='hehedegicungdc', base_url='http://localhost:8008/v1')

# Get the model name
model_name = client.models.list().data[0].id
print(model_name)


def save_bw_image(img_path: str):
    # Load image
    img = Image.open(img_path)

    # Convert to grayscale
    img = ImageOps.grayscale(img)

    # Apply threshold
    threshold = 128
    bw_img = img.point(lambda x: 255 if x > threshold else 0, '1')

    # Tạo tên file mới
    base, ext = os.path.splitext(img_path)
    output_path = base + "_bw.png"

    # Lưu
    bw_img.save(output_path)

    print(f"Đã lưu ảnh trắng/đen: {output_path}")
    return output_path

def preprocess_image_to_bw(img_path: str):
    # Load image
    img = Image.open(img_path)

    # Convert to grayscale
    img = ImageOps.grayscale(img)

    # Apply threshold (chuyển thành trắng/đen)
    threshold = 128
    img = img.point(lambda x: 255 if x > threshold else 0, '1')

    img.save()

    # Save to bytes buffer
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    processed_bytes = buffer.getvalue()

    # Encode to base64
    encoded = base64.b64encode(processed_bytes).decode("utf-8")
    return encoded


def extract_text_img(client: OpenAI, img_path: str):
    # Read and encode the image to base64 
    with open(img_path, "rb") as image_file: 
        encoded_image = base64.b64encode(image_file.read()).decode('utf-8') 
        data_url = f"data:image/png;base64,{encoded_image}"

    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                'role': 'user',
                'content': [
                    {'type': 'text',
                     'text': "trích xuất văn bản trong ảnh, chỉ trả về văn bản được trích xuất"},
                    {'type': 'image_url', 'image_url': {'url': data_url}}
                ],
            }
        ],
        temperature=0.05,
        top_p=0.8,
        max_completion_tokens=50
    )

    return response.choices[0].message.content

def extract_text_img_dir_and_save(client: OpenAI, img_dir: str, output_txt_path: str, batch_size: int = 100):
    """
    Quét toàn bộ ảnh trong thư mục, trích xuất text, và ghi ra file theo batch.
    Mỗi dòng trong file: <image_path>\t<text>
    https://chatgpt.com/c/6912a6be-fab8-8328-af2f-c690fa092eb2

    """

    lst_img_path = glob.glob(img_dir + "/*.jpg")
    lines = []  # buffer lưu tạm các dòng

    with open(output_txt_path, "w", encoding="utf-8", newline="\n") as f:
        for i, img_path in enumerate(tqdm(lst_img_path, desc="Extracting text")):
            text = extract_text_img(client=client, img_path=img_path)

            # Làm sạch text
            if text is None:
                text = ""
            # Làm sạch toàn bộ ký tự lạ, bao gồm \t, \r, \n, \x00, v.v.
            text = re.sub(r'[\x00-\x1F\x7F]', ' ', text)  # xóa ký tự control ASCII
            text = re.sub(r'[\t\r\n\x0b\x0c]+', ' ', text).strip()

            # Nếu chứa "<" hoặc "VNM" hoặc "V N M" thì loại bỏ hết khoảng trắng
            if "<" in text or "VNM" in text or "V N M" in text:
                text = text.replace(" ", "")

            # Nếu toàn bộ text là số (vd: "1 2 3 4") thì cũng bỏ khoảng trắng
            parts = text.split(' ')
            if all(char.isdigit() for char in parts if char):  # bỏ khoảng trắng rỗng
                text = text.replace(" ", "")

            # Làm sạch đường dẫn ảnh
            img_path = img_path.strip()

            # Thêm vào buffer
            lines.append(f"{img_path}\t{text}\n")

            # Ghi ra file mỗi batch_size dòng
            if (i + 1) % batch_size == 0:
                f.writelines(lines)
                lines.clear()

        # Ghi phần còn lại chưa đủ batch
        if lines:
            f.writelines(lines)

def split_txt(input_path: str, train_path: str, test_path: str, split_ratio: float = 0.8):
    with open(input_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    random.shuffle(lines)

    split_idx = int(len(lines) * split_ratio)
    train_lines = lines[:split_idx]
    test_lines = lines[split_idx:]

    with open(train_path, "w", encoding="utf-8") as f_train:
        f_train.writelines(train_lines)

    with open(test_path, "w", encoding="utf-8") as f_test:
        f_test.writelines(test_lines)



if __name__ == "__main__":
    # test_gemini()
    
    # save_bw_image(img_path="dataset/cc_0_text_region_0.jpg")

    img_dir = "dataset/textregions"
    output_txt_path="dataset/dataset_vietocr.txt"
    # extract_text_img_dir_and_save(client=client, img_dir=img_dir, output_txt_path=output_txt_path)

    split_txt(
        input_path=output_txt_path,
        train_path="dataset/train.txt",
        test_path="dataset/test.txt",
        split_ratio= 0.9
    )









# USE GEMINI
# from google import genai
# from google.genai import types
# from dotenv import load_dotenv
# from dotenv import find_dotenv
# import os
# import glob
# from tqdm import tqdm
# import random

# env_file = find_dotenv()
# load_dotenv(env_file)

# client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


# def test_gemini():
#     with open('dataset/textregion_filtered/cc_0_text_region_0.jpg', 'rb') as f:
#         image_bytes = f.read()

#     response = client.models.generate_content(
#     model='gemini-2.5-flash',
#     contents=[
#         types.Part.from_bytes(
#         data=image_bytes,
#         mime_type='image/jpeg',
#         ),
#         'trích xuất văn bản trong ảnh, chỉ trả về văn bản được trích xuất'
#     ]
#     )

#     print(response.text)

# def extract_text_img(client: genai.Client, img_path: str):
#     with open(img_path, 'rb') as f:
#         image_bytes = f.read()

#     response = client.models.generate_content(
#     model='gemini-2.5-flash',
#     contents=[
#         types.Part.from_bytes(
#         data=image_bytes,
#         mime_type='image/jpeg',
#         ),
#         'trích xuất văn bản trong ảnh, chỉ trả về văn bản được trích xuất'
#     ]
#     )

#     return response.text
# def extract_text_img_dir_and_save(client: genai.Client, img_dir: str, output_txt_path: str):
#     # https://chatgpt.com/c/6912a6be-fab8-8328-af2f-c690fa092eb2

#     lst_img_path = glob.glob(img_dir + "/*.jpg")

#     with open(output_txt_path, "w", encoding="utf-8") as f:
#         for img_path in tqdm(lst_img_path):
#             text = extract_text_img(client=client, img_path=img_path)

#             # Loại bỏ ký tự tab để tránh làm hỏng định dạng
#             if text is None:
#                 text = ""
#             text = text.replace("\t", " ").replace("\n", " ")

#             line = f"{img_path}\t{text}\n"
#             f.write(line)

# def split_txt(input_path: str, train_path: str, test_path: str, split_ratio: float = 0.8):
#     with open(input_path, "r", encoding="utf-8") as f:
#         lines = f.readlines()

#     random.shuffle(lines)

#     split_idx = int(len(lines) * split_ratio)
#     train_lines = lines[:split_idx]
#     test_lines = lines[split_idx:]

#     with open(train_path, "w", encoding="utf-8") as f_train:
#         f_train.writelines(train_lines)

#     with open(test_path, "w", encoding="utf-8") as f_test:
#         f_test.writelines(test_lines)



# if __name__ == "__main__":
#     # test_gemini()

#     img_dir = "/home/tuanndq/ocr_cccd/finetuning_vietocr/dataset/textregion_filtered"
#     output_txt_path="dataset/dataset_vietocr.txt"
#     extract_text_img_dir_and_save(client=client, img_dir=img_dir, output_txt_path=output_txt_path)
#     split_txt(
#         input_path=output_txt_path,
#         train_path="dataset/dataset_vietocr/train.txt",
#         test_path="dataset/dataset_vietocr/test.txt",
#         split_ratio= 0.9
#     )

