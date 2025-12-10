import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Judul Aplikasi
st.title("Cassava Leaf Disease Detection 🌿")
st.write("Unggah gambar daun singkong untuk mendeteksi penyakit.")

# 1. Load Model (Dicache agar tidak load berulang kali)
@st.cache_resource
def load_model():
    model_path = "cassava_model.tflite"
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    return interpreter

interpreter = load_model()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Label Kelas (Sesuaikan urutan dengan training Anda)
CLASS_NAMES = {
    0: "Cassava Bacterial Blight (CBB)",
    1: "Cassava Brown Streak Disease (CBSD)",
    2: "Cassava Green Mottle (CGM)",
    3: "Cassava Mosaic Disease (CMD)",
    4: "Healthy"
}

# 2. Fungsi Preprocessing Gambar
def preprocess_image(image, input_shape):
    # Resize gambar sesuai input model (biasanya 224x224)
    target_size = (input_shape[1], input_shape[2])
    img = image.resize(target_size)
    
    # Ubah ke array numpy
    img_array = np.array(img, dtype=np.float32)
    
    # Normalisasi (biasanya 0-1 atau -1 ke 1, sesuaikan dengan training)
    # Di sini kita asumsikan rescale 1./255
    img_array = img_array / 255.0
    
    # Tambah dimensi batch (1, 224, 224, 3)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# 3. Widget Upload Gambar
uploaded_file = st.file_uploader("Pilih gambar...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Tampilkan gambar yang diupload
    image = Image.open(uploaded_file)
    st.image(image, caption='Gambar yang diunggah', use_column_width=True)
    
    if st.button('Prediksi'):
        with st.spinner('Sedang memproses...'):
            try:
                # Siapkan input
                input_shape = input_details[0]['shape']
                processed_img = preprocess_image(image, input_shape)
                
                # Masukkan data ke model
                interpreter.set_tensor(input_details[0]['index'], processed_img)
                interpreter.invoke()
                
                # Ambil hasil
                output_data = interpreter.get_tensor(output_details[0]['index'])
                
                # Ambil probabilitas tertinggi
                prediction = np.argmax(output_data)
                confidence = np.max(output_data) * 100  # Jika outputnya softmax/probability
                
                # Tampilkan Hasil
                st.success(f"Hasil Prediksi: **{CLASS_NAMES.get(prediction, 'Unknown')}**")
                st.info(f"Confidence: {confidence:.2f}%")
                
                # (Opsional) Tampilkan raw output untuk debugging
                with st.expander("Lihat Detail Probabilitas"):
                    st.write(output_data)
                    
            except Exception as e:
                st.error(f"Terjadi kesalahan: {e}")