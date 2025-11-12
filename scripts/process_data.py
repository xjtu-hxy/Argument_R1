import re
import os
import datasets
from datasets import Dataset
from verl.utils.hdfs_io import copy, makedirs
import argparse
import tarfile
import os.path
import json
import re
from bz2 import BZ2File
from io import BytesIO
import numpy as np

def load_data(fname):
    with open(fname, 'rb') as f:
        tar = tarfile.open(fileobj=f, mode="r")

        train_fname = "op_task/train_op_data.jsonlist.bz2"
        test_fname = "op_task/heldout_op_data.jsonlist.bz2"

        train_bzlist = tar.extractfile(train_fname)

        # Deserialize the JSON list
        original_posts_train = [
            json.loads(line.decode('utf-8'))
            for line in BZ2File(train_bzlist)
        ]

        test_bzlist = tar.extractfile(test_fname)

        original_posts_test = [
            json.loads(line.decode('utf-8'))
            for line in BZ2File(test_bzlist)
        ]
    return original_posts_train, original_posts_test

def make_prefix(dp, template_type):
    title = dp['title']

    # NOTE: also need to change reward_score/countdown.py
    if template_type == 'base':
        """This works for any base model"""
        prefix = f"""You are a debate expert, and every time you receive a debate topic, you need to write a supporting argument. You must first reason in<think>and</think>.
After reasoning, you need to list 2-3 supporting premises in<premises>and</premises>, separated by semicolons.
Afterwards, you must call the evidence search tool to retrieve supporting arguments, which will be presented in the form of<evidences>and</evidences>.
You can think multiple times to generate a premise and conduct a search. If you think everything is well prepared, you can organize and plan the argument structure in <think>and</think>, and then provide arguments directly between<argument>and</argument>tags without additional explanation.
For example,<argument>argues</argument>. A debate article with a complete structure and clear logic.

debate topic: {title}\n"""
    else:
        raise NotImplementedError
    return prefix

def make_prefix_raw(dp, template_type):
    title = dp['title']

    # NOTE: also need to change reward_score/countdown.py
    if template_type == 'base':
        """This works for any base model"""
        prefix = f"""You are a debate expert, and every time you receive a debate topic, you need to write a supporting argument. You must first reason in<think>and</think>.
After reasoning, you need to list 2-3 supporting premises in<premises>and</premises>, separated by semicolons.
Afterwards, you must call the evidence search tool to retrieve supporting arguments, which will be presented in the form of<evidences>and</evidences>.
You can think multiple times to generate a premise and conduct a search. If you think everything is well prepared, you can organize and plan the argument structure in <think>and</think>, and then provide arguments directly between<argument>and</argument>tags without additional explanation.
For example,<argument>argues</argument>. A debate article with a complete structure and clear logic.
Here is an example:
<think>
In order to argue that 'cultural exchange promotes social progress', I need to propose the following premises: 1 Cultural exchange brings new ideas and technologies; 2. Cultural exchange promotes understanding and cooperation; 3. Cultural exchange promotes social innovation.
</think>
<premises>
Cultural exchange brings new ideas and technologies; Cultural exchange promotes understanding and cooperation; Cultural exchange promotes social innovation
</premises>
<evidences>
premise: Cultural exchange brings new ideas and technologies
evidence: [Example argument] Culture can be influenced by contact between different societies, which may lead to social and cultural evolution, or may even hinder this evolution. War or competition for resources can impact technological development and social dynamics, and cultural concepts may be transferred from one society to another through diffusion or assimilation. In diffusion, the form of something shifts from one culture to another, but its meaning may be different. For example, hamburgers are fast food in the United States and have become a symbol of foreign culture in China. Stimulus diffusion (concept sharing) refers to an element in one culture causing progress or invention in another culture. On the other hand, direct borrowing refers to the diffusion of technology or tangible materials from one culture to another. Innovation diffusion theory is a research-based model that describes why individuals and a culture accept new concepts, things, and products, as well as the timing of acceptance.
premise: Cultural exchange promotes understanding and cooperation
evidence: [Example argument] Xu Xian, with the courtesy name Hanwen and the nickname Xiaoyi, is called Xu Xuan in Feng Menglong's "Warning to the World" and "Bai Niangzi Yongzhen Leifeng Pagoda". The male protagonist in the Chinese legend "The Legend of the White Snake", Xu Xian, once helped a white snake for some reason. Later, in order to repay Xu Xian, White Snake transformed into a beautiful woman named Bai Niangzi and married him, triggering a series of stories.
premise: Cultural exchange promotes social innovation
evidence: [Example argument] Based on the provided evidence, Bai Niangzi is referred to as' Bai Niangzi ',' Bai Suzhen ',' Bai Zhenniang ', etc. in different versions, indicating her high popularity and influence in folk culture. And the most commonly used term is still 'Bai Niangzi', which further proves that the term 'Bai Niangzi' is more widespread and common. Therefore, it can be inferred that the image of White Lady is deeply ingrained in people's hearts and can be accepted and loved across boundaries, which is consistent with the premise that the emotions between humans and demons transcend secular prejudices.
</evidences>
<think>
Now that I have sufficient evidence to support my premise, I will organize the structure of my argument. I will first introduce the importance of cultural exchange, then elaborate on each premise separately, and finally summarize the argument.
</think>
<argument>
Cultural exchange plays a crucial role in promoting social progress. Firstly, cultural exchange has brought new ideas and technologies, promoting social development and innovation. For example, contact between different cultures often leads to technological advancements and an increase in social dynamics. Secondly, cultural exchange promotes understanding and cooperation, enhancing connections and harmony between different groups. Finally, cultural exchange promotes social innovation, enabling society to continuously adapt and progress. In summary, cultural exchange not only enriches social diversity, but also provides impetus for sustained social progress.
</argument>
debate topic: {title}\n"""
    else:
        raise NotImplementedError
    return prefix


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local_dir', default='/home/UserLangYan/huangxiaoyong/Argument_R1/data')
    parser.add_argument('--hdfs_dir', default=None)
    parser.add_argument('--template_type', type=str, default='base')

    args = parser.parse_args()

    data_source = 'CMV'

    data_dir = '/home/UserLangYan/huangxiaoyong/Debate-R1/raw_data/cmv.tar.bz2'

    train_data, test_data = load_data(data_dir)

    train_dataset = Dataset.from_list(train_data)
    test_dataset = Dataset.from_list(test_data)

    # add a row to each data item that represents a unique id
    def make_map_fn(split):

        def process_fn(example, idx):
            example['title'] = example['title'].strip()
            example['title'] = example['title'].replace("CMV:", "")
            # title = make_prefix(example, template_type=args.template_type)
            title = example['title']
            solution = {
                "target": example['selftext'],
                "title": example['title']
            }

            data = {
                "topic": str(title),
                "solution": solution
            }
            return data

        return process_fn

    train_dataset = train_dataset.map(function=make_map_fn('train'), with_indices=True)
    test_dataset = test_dataset.map(function=make_map_fn('test'), with_indices=True)

    local_dir = args.local_dir
    hdfs_dir = args.hdfs_dir

    train_dataset.to_parquet(os.path.join(local_dir, 'train.parquet'))
    test_dataset.to_parquet(os.path.join(local_dir, 'test.parquet'))