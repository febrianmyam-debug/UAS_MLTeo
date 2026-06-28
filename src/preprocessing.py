import os
import re
import zipfile
import jieba
import pandas as pd
from src.config import *

def extract_dataset():
    if not EXTRACT_PATH.exists():
        print(LINE)
        print("📦 Mengekstrak dataset...")
        with zipfile.ZipFile(ZIP_FILE, "r") as zip_ref:
            zip_ref.extractall(EXTRACT_PATH)
        print("✅ Dataset berhasil diekstrak!")
    else:
        print(LINE)
        print("✅ Dataset sudah tersedia.")

def clean_text(text):
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"[a-zA-Z0-9]", "", text)
    return text

STOP_WORDS = {
    '的','了','在','是','我','有','和','就','不','人','都','一','上','也',
    '了','说','要','去','你','会','着','没有','看','好','自己','这','那',
    '里','还','但','对','以','可以','之','与','及','或','等','中','为',
    '从','因为','所以','如果','虽然','但是','然而','以及','通过','进行',
    '相关','方面','同时','之间','存在','显示','表示','指出','发现','需要',
    '将','对于','具有','重要','意义','正在','根据','研究','应对','措施',
    '最新','数据','表明','领域','工作','取得','一定','成效','认为','协同',
    '未来','重点','本次','报告','关注','提出','具体','方案','随着','不断',
    '面临','新的','挑战','机遇','政策','调整','将对','产生','深远','影响',
    '为了','提升','水平','有关','部门','出台','关于','新'
}

def tokenize(text):
    words = jieba.lcut(text, cut_all=False)
    words = [ w for w in words if w.strip() != "" and w not in STOP_WORDS ]
    return " ".join(words)

def load_dataset():

    extract_dataset()

    texts = []
    labels = []

    print(LINE)
    print("📂 Membaca Dataset...")

    for folder in SELECTED_CLASSES:

        folder_path = BASE_PATH / folder

        if not folder_path.exists():
            print(f"Folder tidak ditemukan : {folder_path}")
            continue

        print(f"Loading {LABEL_MAP[folder]}...")

        files = sorted(folder_path.glob("*.txt"))[:1000]

        for file in files:

            try:

                # Baca file dengan beberapa kemungkinan encoding
                try:
                    with open(file, "r", encoding="gb18030") as f:
                        text = f.read()

                except UnicodeDecodeError:

                    try:
                        with open(file, "r", encoding="gbk") as f:
                            text = f.read()

                    except UnicodeDecodeError:

                        with open(file, "r", encoding="utf-8", errors="ignore") as f:
                            text = f.read()

                # Preprocessing
                text = clean_text(text)
                text = tokenize(text)

                if text.strip() == "":
                    continue

                texts.append(text)
                labels.append(LABEL_MAP[folder])

            except Exception as e:
                print(e)
                continue

    df = pd.DataFrame({

        "text": texts,
        "label": labels

    })

    print(LINE)
    print("Jumlah Data :", len(df))
    print(df["label"].value_counts())

    return df

