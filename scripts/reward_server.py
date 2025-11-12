import torch
import torch.nn as nn
from transformers import BertTokenizer, BertModel
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
import warnings

warnings.filterwarnings('ignore')

# ----------------------------
# 模型定义
# ----------------------------
class BERTRegressor(nn.Module):
    def __init__(self, model_name='bert-base-uncased', dropout_rate=0.1):
        super(BERTRegressor, self).__init__()
        self.bert = BertModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout_rate)
        self.regressor = nn.Linear(self.bert.config.hidden_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.pooler_output
        output = self.dropout(pooled_output)
        output = self.regressor(output)
        output = self.sigmoid(output)
        return output


# ----------------------------
# 请求体
# ----------------------------
class InputData(BaseModel):
    argument: str
    topic: str


# ----------------------------
# 初始化 App 和设备
# ----------------------------
app = FastAPI(title="Argument Quality Scoring API")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# 模型和 tokenizer 路径（请根据你的实际路径调整）
BASE_MODEL_PATH = '/home/UserLangYan/huangxiaoyong/debate_agenticrl/reward_model/base_model/google-bert/bert-large-uncased'
WA_MODEL_PATH = '/home/UserLangYan/huangxiaoyong/debate_agenticrl/reward_model/output/bert_wa_model.pth'
MACEP_MODEL_PATH = '/home/UserLangYan/huangxiaoyong/debate_agenticrl/reward_model/output/bert_mace-p_model.pth'

# 全局加载 tokenizer 和模型（只加载一次）
tokenizer = BertTokenizer.from_pretrained(BASE_MODEL_PATH)

wa_model = BERTRegressor(model_name=BASE_MODEL_PATH)
wa_model.load_state_dict(torch.load(WA_MODEL_PATH, map_location=device))
wa_model.to(device)
wa_model.eval()

macep_model = BERTRegressor(model_name=BASE_MODEL_PATH)
macep_model.load_state_dict(torch.load(MACEP_MODEL_PATH, map_location=device))
macep_model.to(device)
macep_model.eval()

print("✅ WA and MACE-P models loaded.")


# ----------------------------
# 推理函数
# ----------------------------
def predict_score(model, text: str) -> float:
    encoding = tokenizer(
        text,
        truncation=True,
        padding='max_length',
        max_length=512,
        return_tensors='pt'
    )
    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)

    with torch.no_grad():
        score = model(input_ids, attention_mask).item()
    return float(score)


# ----------------------------
# API 路由
# ----------------------------
@app.post("/score")
async def score_argument(data: InputData):
    try:
        input_text = f"{data.argument} [SEP] {data.topic}"
        wa = predict_score(wa_model, input_text)
        macep = predict_score(macep_model, input_text)
        return {
            "WA": round(wa, 4),
            "MACE-P": round(macep, 4)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health():
    return {"status": "ok"}


# ----------------------------
# 主程序入口：用 uvicorn.run 启动
# ----------------------------
if __name__ == "__main__":
    uvicorn.run(
        "reward_server:app",  # 注意：这里写的是 "当前文件名:app"
        host="0.0.0.0",
        port=8101,
        workers=1,            # 重要：workers=1 避免模型重复加载
        reload=False          # 生产环境建议关闭 reload
    )