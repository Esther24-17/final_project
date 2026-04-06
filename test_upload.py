import requests
from io import BytesIO
from PIL import Image

# Create a small valid JPEG in memory
img = Image.new('RGB', (224, 224), color = 'red')
img_byte_arr = BytesIO()
img.save(img_byte_arr, format='JPEG')
img_byte_arr.seek(0)

res = requests.post('http://127.0.0.1:5000/', files={'file': ('test.jpg', img_byte_arr, 'image/jpeg')})
print("STATUS:", res.status_code)
