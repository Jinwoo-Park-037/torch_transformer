from google.colab import drive  
# google.colab는 colab notebook 외에는 못 씀... 
# gdown으로 바꾸기!!
import os

drive.mount('/content/drive')

# 구글 드라이브 url
drive_path = '/content/drive/My Drive/Academics/대학원 준비/AI 공부/논문 코드/transformer'

# 폴더가 없으면 생성하기
os.makedirs("./transformer", exist_ok=True)

files = ['Layers.ipynb', 'Models.ipynb', 'Modules.ipynb', 'Sublayers.ipynb', 'Train_simplified.ipynb']

for file in files:
    file_path = os.path.join(drive_path, file)
    save_path = os.path.join('./transformer', file)

    if os.path.exists(file_path):
        # 코드 파일 (utf-8)이니 r이랑 w를 사용
        with open(file_path, 'r') as f_src:
            data = f_src.read()

        with open(save_path, 'w') as f_dst:
            f_dst.write(data)
    
    print('저장 완료:', os.path.abspath(save_path))
