from fastapi import FastAPI, UploadFile, File
import onnxruntime as ort
import numpy as np
from PIL import Image
import io

app = FastAPI()

# تحميل الموديل مرة واحدة عند التشغيل
model_path = "PSRS_Model.onnx"
session = ort.InferenceSession(model_path)

# تعريف التصنيفات
labels = ["Irrelevant", "Cleanliness", "Lighting_Issues", "Roads_Damage", "Water_Sewage"]

def preprocess(image_bytes):
    # فتح الصورة وتحويلها إلى RGB
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    img = img.resize((224, 224))
    
    # تحويل الصورة إلى مصفوفة وتغيير النوع إلى float32 بشكل صريح
    img_data = np.array(img).astype(np.float32)
    
    # Normalization (القسمة على 255 ثم استخدام المعايير القياسية)
    img_data = (img_data / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    
    # ترتيب الأبعاد ليصبح (Channels, Height, Width)
    img_data = np.transpose(img_data, (2, 0, 1))
    
    # إضافة بعد إضافي ليصبح (Batch, Channels, Height, Width)
    return np.expand_dims(img_data, axis=0).astype(np.float32)

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # قراءة محتوى الملف
    contents = await file.read()
    input_data = preprocess(contents)
    
    # الحصول على اسم المدخل المطلوب من الموديل
    input_name = session.get_inputs()[0].name
    
    # الاستنتاج (Inference)
    # نمرر input_data كما هي لأنها الآن float32
    result = session.run(None, {input_name: input_data})
    
    # حساب Softmax
    logits = result[0][0]
    exp_logits = np.exp(logits - np.max(logits)) # طرح القيمة العظمى للثبات العددي
    probs = exp_logits / np.sum(exp_logits)
    
    idx = np.argmax(probs)
    
    return {
        "label": labels[idx],
        "confidence": float(probs[idx])
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)