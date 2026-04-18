# !pip install -q underthesea
from underthesea import word_tokenize
def tokenize(segment_text, format="text"):
    return word_tokenize(segment_text,
                        format).strip().lower()

# print(tokenize('Phạm Tuấn Anh là sinh viên của Đại học Công nghệ, Đại học Quốc gia Hà Nội.'))