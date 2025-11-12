# 构建环境
需要构建两个环境，一个是训练环境，一个是检索环境，两个环境依赖是冲突的

## 训练环境

conda create --name al python=3.12
conda init
conda activate al

pip install agentlightning==0.2.1

pip install openai

pip install agentlightning[apo]

pip install torch==2.8.0 torchvision==0.23.0 --index-url https://mirrors.huaweicloud.com/repository/pypi/simple

pip install flash-attn --no-build-isolation

或者安装whl文件夹中的

pip install whl/flash_attn-2.8.3+cu12torch2.8cxx11abiFALSE-cp311-cp311-linux_x86_64.whl

pip install vllm==0.10.2 --index-url https://mirrors.huaweicloud.com/repository/pypi/simple

pip install verl==0.5.0 --index-url https://mirrors.huaweicloud.com/repository/pypi/simple

pip install "langgraph<1.0" "langchain[openai]<1.0" "langchain-community" "langchain-text-splitters<1.0" "sqlparse" "nltk" --index-url https://mirrors.huaweicloud.com/repository/pypi/simple

pip install modelscope

## 检索环境
conda create -n retriever python=3.10

conda activate retriever

conda install pytorch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 pytorch-cuda=12.1 -c pytorch -c nvidia

pip install transformers datasets pyserini

conda install -c pytorch -c nvidia faiss-gpu=1.8.0

pip install uvicorn fastapi

pip install modelscope

# 运行检索模型
这个时候需要从huggingface_hub下载模型

如果网络不好，可以先设置镜像，在终端中输入

export HF_ENDPOINT=https://hf-mirror.com

然后下载维基18快照和检索服务：

在终端中输入
save_path=Argument_R1/retriever_model

然后运行python Argument_R1/scripts/download.py --save_path $save_path

cat $save_path/part_* > $save_path/e5_Flat.index

gzip -d $save_path/wiki-18.jsonl.gz

conda activate retriever

启动服务，启动前看一看脚本中的路径是否有问题

bash Argument_R1/scripts/retrieval_launch.sh

# 运行评分环境

新开终端，conda activate retriever

下载奖励模型：

python Argument_R1/scripts/down_model.py

然后修改Argument_R1/scripts/reward_server.py中第48-50行的模型路径

启动python Argument_R1/scripts/reward_server.py

# 下载base模型

新开终端，conda activate al

python Argument_R1/base_model/down_model.py

# 训练

新开终端，conda activate al

先设置tensorboard
在终端中输入：
export TENSORBOARD_DIR="Argument_R1/log"

pip install tensorboard

修改Argument_R1/argument_r1/train_arg_agent.py代码中的日志设置
trainer.logger=['console', 'tensorboard']

修改Argument_R1/argument_r1/train_arg_agent.py中第40、41行的数据集路径

以及第81行的模型路径，然后运行，即可训练

python Argument_R1/argument_r1/train_arg_agent.py qwen

或者离线运行：

nohup python -u Argument_R1/argument_r1/train_arg_agent.py qwen > Argument_R1/train.log 2>&1 &
