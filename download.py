import gdown
import os

# 구글 드라이브 url (폴더)
drive_path = 'https://drive.google.com/drive/folders/1cmnSInYgwVIpgHYe24mduqgBpisw4PJ_?usp=sharing'

# 폴더째로 다운하기
gdown.download_folder(url=drive_path, output="transformer", quiet=False)
    
print('finished downloading transformer module')
