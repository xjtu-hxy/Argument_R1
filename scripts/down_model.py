#验证 ModelScope token
from modelscope.hub.api import HubApi
api = HubApi()
api.login('ms-f6596ebb-c0c8-4ee7-afde-96e6cee4a994')

#模型下载
from modelscope import snapshot_download
model_dir = snapshot_download('huangxiaoyong/Argument_pinggu', cache_dir="Argument_R1/reawad_model")

model_dir = snapshot_download('google-bert/bert-large-uncased', cache_dir='Argument_R1/reawad_model')