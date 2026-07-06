import streamlit as st
from sentence_transformers import SentenceTransformer, util
import torch

# 1. Loading Model (AI ส่วนที่ประมวลผล Indexing และ Query)
@st.cache_resource
def load_model():
    return SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

model = load_model()

# 2. Mockup Documents (เปรียบเสมือนฐานข้อมูล Document ในภาพ)
documents = [
    "การออกกำลังกายช่วยให้สุขภาพแข็งแรงและอายุยืน",
    "วิธีการทำต้มยำกุ้งให้อร่อยต้องใช้เครื่องเทศสด",
    "AI และ Machine Learning กำลังเปลี่ยนโลกการทำงาน",
    "การลงทุนในหุ้นมีความเสี่ยง ผู้ลงทุนควรศึกษาข้อมูล",
    "แมวเป็นสัตว์เลี้ยงที่รักอิสระและต้องการการเอาใจใส่"
]

st.title("AI Information Retrieval System")
st.write("ฟีเจอร์: การค้นหาและจัดลำดับความสำคัญ (Search & Rank)")

# --- ตามภาพประกอบ ---
# ส่วนที่ 1: User Input (ใส่คิวรี่)
query = st.text_input("ป้อนคำค้นหาที่ต้องการ (Query):", placeholder="เช่น อยากสุขภาพดีทำอย่างไร?")

if query:
    # ส่วนที่ 2: Query Processing & Indexing Model
    # แปลงคำถามและเอกสารให้เป็น Vector (ตัวเลขที่ AI เข้าใจความหมาย)
    query_embedding = model.encode(query, convert_to_tensor=True)
    doc_embeddings = model.encode(documents, convert_to_tensor=True)

    # ส่วนที่ 3: Search, Match, Rank
    # ใช้ Cosine Similarity คำนวณความใกล้เคียงของเนื้อหา
    cosine_scores = util.cos_sim(query_embedding, doc_embeddings)[0]
    
    # จัดลำดับ (Ranking)
    results = []
    for i in range(len(documents)):
        results.append({'doc': documents[i], 'score': cosine_scores[i].item()})
    
    # เรียงจากมากไปน้อย
    sorted_results = sorted(results, key=lambda x: x['score'], reverse=True)

    # ส่วนที่ 4: แสดงผลให้ User (ส่งผลลัพธ์การค้นหา)
    st.subheader("ผลลัพธ์ที่ตรงกัน (Ranked Results):")
    for res in sorted_results:
        score_pct = f"{res['score']*100:.2f}%"
        st.info(f"**ความตรงกัน: {score_pct}** \n\n {res['doc']}")
